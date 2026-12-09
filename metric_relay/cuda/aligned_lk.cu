#include "aligned_lk.hpp"

#include <cuda_runtime.h>
#include <opencv2/core/cuda_types.hpp>
#include <utility>

namespace {
constexpr int window = 21;
constexpr int half_window = window / 2;
constexpr int area = window * window;
constexpr int threads = 128;
constexpr int max_iterations = 18;
constexpr int weight_bits = 14;
constexpr float lk_scale = 1.f / (1 << 20);
constexpr float min_eigenvalue = 1e-4f;
constexpr double epsilon_squared = 0.02 * 0.02;

using Image = cv::cuda::PtrStepSz<unsigned char>;
using Gradient = cv::cuda::PtrStepSz<short2>;

void check_launch() {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
        CV_Error(cv::Error::GpuApiCallError, cudaGetErrorString(error));
}

__device__ int reflect101(int index, int length) {
    if (static_cast<unsigned>(index) < static_cast<unsigned>(length))
        return index;
    if (length == 1)
        return 0;
    int period = 2 * (length - 1);
    int wrapped = index % period;
    if (wrapped < 0)
        wrapped += period;
    return wrapped < length ? wrapped : period - wrapped;
}

__global__ void pad_image(Image input, Image output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < output.cols && y < output.rows)
        output(y, x) = input(reflect101(y - window, input.rows),
                             reflect101(x - window, input.cols));
}

__global__ void downsample(Image input, Image output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= output.cols || y >= output.rows)
        return;
    const int src_x = 2 * reflect101(x - window, output.cols - 2 * window) + window;
    const int src_y = 2 * reflect101(y - window, output.rows - 2 * window) + window;
    int horizontal[5];
    #pragma unroll
    for (int row = 0; row < 5; ++row) {
        const auto* p = input.ptr(src_y + row - 2) + src_x;
        horizontal[row] = p[-2] + 4 * p[-1] + 6 * p[0] + 4 * p[1] + p[2];
    }
    const int sum = horizontal[0] + 4 * horizontal[1] + 6 * horizontal[2]
                  + 4 * horizontal[3] + horizontal[4];
    output(y, x) = (sum + 128) >> 8;
}

__global__ void scharr(Image image, Gradient output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= image.cols || y >= image.rows)
        return;
    if (x < window || y < window || x >= image.cols - window || y >= image.rows - window) {
        output(y, x) = make_short2(0, 0);
        return;
    }
    const auto* above = image.ptr(y - 1) + x;
    const auto* center = image.ptr(y) + x;
    const auto* below = image.ptr(y + 1) + x;
    const int dx = 3 * (above[1] - above[-1]) + 10 * (center[1] - center[-1])
                 + 3 * (below[1] - below[-1]);
    const int dy = 3 * (below[-1] - above[-1]) + 10 * (below[0] - above[0])
                 + 3 * (below[1] - above[1]);
    output(y, x) = make_short2(dx, dy);
}

struct Weights {
    int x, y, w00, w01, w10, w11;
};

__device__ Weights weights(float2 top_left) {
    const int x = __float2int_rd(top_left.x);
    const int y = __float2int_rd(top_left.y);
    const float a = top_left.x - x;
    const float b = top_left.y - y;
    constexpr int unit = 1 << weight_bits;
    const int w00 = __float2int_rn((1.f - a) * (1.f - b) * unit);
    const int w01 = __float2int_rn(a * (1.f - b) * unit);
    const int w10 = __float2int_rn((1.f - a) * b * unit);
    return {x, y, w00, w01, w10, unit - w00 - w01 - w10};
}

__device__ bool valid_window(const Weights& w, Image image) {
    return w.x >= -window && w.y >= -window
        && w.x < image.cols - 2 * window && w.y < image.rows - 2 * window;
}

template<int bits>
__device__ int interpolate(int a, int b, int c, int d, const Weights& w) {
    return (a*w.w00 + b*w.w01 + c*w.w10 + d*w.w11 + (1 << (bits - 1))) >> bits;
}

__device__ short sample_image(Image image, int x, int y, const Weights& w) {
    const auto* row = image.ptr(y + w.y + window) + x + w.x + window;
    const auto* below = row + image.step;
    return interpolate<weight_bits - 5>(row[0], row[1], below[0], below[1], w);
}

__device__ short2 sample_gradient(Gradient gradients, int x, int y, const Weights& w) {
    const auto* row = gradients.ptr(y + w.y + window) + x + w.x + window;
    const auto* below = gradients.ptr(y + w.y + window + 1) + x + w.x + window;
    const short2 a = row[0], b = row[1], c = below[0], d = below[1];
    return make_short2(interpolate<weight_bits>(a.x, b.x, c.x, d.x, w),
                       interpolate<weight_bits>(a.y, b.y, c.y, d.y, w));
}

__device__ float3 sum_block(float3 value, float3* partial) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int stride = 16; stride > 0; stride >>= 1) {
        value.x += __shfl_down_sync(0xffffffff, value.x, stride);
        value.y += __shfl_down_sync(0xffffffff, value.y, stride);
        value.z += __shfl_down_sync(0xffffffff, value.z, stride);
    }
    if (lane == 0)
        partial[warp] = value;
    __syncthreads();
    if (threadIdx.x == 0) {
        value = partial[0];
        for (int i = 1; i < threads / 32; ++i) {
            value.x += partial[i].x;
            value.y += partial[i].y;
            value.z += partial[i].z;
        }
    }
    __syncthreads();
    return value;
}

__global__ void track_level(Image previous, Image current, Gradient gradients,
                            const float2* points, float2* next, unsigned char* status,
                            float* error, int level, bool top_level) {
    const int point = blockIdx.x;
    const int thread = threadIdx.x;
    const float scale = 1.f / (1 << level);
    const float2 source = make_float2(points[point].x * scale, points[point].y * scale);
    __shared__ short patch[area];
    __shared__ short2 deriv[area];
    __shared__ float3 partial[threads / 32];
    __shared__ Weights target;
    __shared__ float2 position, last_delta;
    __shared__ float a11, a12, a22, inverse_det;
    __shared__ bool iterate;

    if (thread == 0) {
        const float2 start = top_level ? source : make_float2(2.f * next[point].x, 2.f * next[point].y);
        next[point] = start;
        position = make_float2(start.x - half_window, start.y - half_window);
        if (top_level) {
            status[point] = 1;
            error[point] = 0.f;
        }
    }
    const Weights origin = weights(make_float2(source.x - half_window, source.y - half_window));
    if (!valid_window(origin, previous)) {
        if (thread == 0 && level == 0)
            status[point] = 0;
        return;
    }

    float3 covariance = make_float3(0.f, 0.f, 0.f);
    for (int i = thread; i < area; i += threads) {
        const int x = i % window, y = i / window;
        patch[i] = sample_image(previous, x, y, origin);
        const short2 g = sample_gradient(gradients, x, y, origin);
        deriv[i] = g;
        covariance.x += g.x * g.x;
        covariance.y += g.x * g.y;
        covariance.z += g.y * g.y;
    }
    covariance = sum_block(covariance, partial);
    if (thread == 0) {
        a11 = covariance.x * lk_scale;
        a12 = covariance.y * lk_scale;
        a22 = covariance.z * lk_scale;
        const float d = a11 - a22;
        const float eig = (a22 + a11 - sqrtf(d*d + 4.f*a12*a12)) / (2 * area);
        const float det = a11*a22 - a12*a12;
        iterate = eig >= min_eigenvalue && det >= 0x1p-23f;
        if (!iterate && level == 0)
            status[point] = 0;
        if (iterate)
            inverse_det = 1.f / det;
    }
    __syncthreads();
    const bool solvable = iterate;
    __syncthreads();
    if (!solvable)
        return;

    for (int i = 0; i < max_iterations; ++i) {
        if (thread == 0) {
            target = weights(position);
            iterate = valid_window(target, current);
            if (!iterate && level == 0)
                status[point] = 0;
        }
        __syncthreads();
        const bool in_bounds = iterate;
        __syncthreads();
        if (!in_bounds)
            return;

        float3 residual = make_float3(0.f, 0.f, 0.f);
        for (int p = thread; p < area; p += threads) {
            const int diff = sample_image(current, p % window, p / window, target) - patch[p];
            residual.x += diff * deriv[p].x;
            residual.y += diff * deriv[p].y;
        }
        residual = sum_block(residual, partial);
        if (thread == 0) {
            const float b1 = residual.x * lk_scale, b2 = residual.y * lk_scale;
            const float2 delta = make_float2((a12*b2 - a22*b1)*inverse_det,
                                             (a12*b1 - a11*b2)*inverse_det);
            position.x += delta.x;
            position.y += delta.y;
            float2 output = make_float2(position.x + half_window, position.y + half_window);
            if (static_cast<double>(delta.x)*delta.x + static_cast<double>(delta.y)*delta.y <= epsilon_squared)
                iterate = false;
            else if (i > 0 && fabsf(delta.x + last_delta.x) < 0.01
                           && fabsf(delta.y + last_delta.y) < 0.01) {
                output.x -= delta.x * 0.5f;
                output.y -= delta.y * 0.5f;
                iterate = false;
            }
            next[point] = output;
            last_delta = delta;
        }
        __syncthreads();
        const bool continue_loop = iterate;
        __syncthreads();
        if (!continue_loop)
            break;
    }
    if (level != 0)
        return;

    if (thread == 0) {
        target = weights(make_float2(next[point].x - half_window, next[point].y - half_window));
        iterate = valid_window(target, current);
        if (!iterate)
            status[point] = 0;
    }
    __syncthreads();
    if (!iterate)
        return;
    float3 absolute = make_float3(0.f, 0.f, 0.f);
    for (int i = thread; i < area; i += threads)
        absolute.x += abs(sample_image(current, i % window, i / window, target) - patch[i]);
    absolute = sum_block(absolute, partial);
    if (thread == 0)
        error[point] = absolute.x / (32 * area);
}

dim3 blocks_for(const cv::cuda::GpuMat& image) {
    return dim3((image.cols + 31) / 32, (image.rows + 7) / 8);
}
}

void AlignedSparseLK::advance(const cv::cuda::GpuMat& image) {
    std::swap(previous_, current_);
    current_.image = image;
    current_.count = 0;
    current_.derivatives_ready = false;
}

void AlignedSparseLK::build_pyramid(Frame& frame) {
    if (frame.count)
        return;
    int width = frame.image.cols, height = frame.image.rows;
    const dim3 block(32, 8);
    for (int level = 0; level < levels; ++level) {
        auto& image = frame.pyramid[level];
        image.create(height + 2 * window, width + 2 * window, CV_8UC1);
        if (level == 0)
            pad_image<<<blocks_for(image), block>>>(frame.image, image);
        else
            downsample<<<blocks_for(image), block>>>(frame.pyramid[level - 1], image);
        check_launch();
        ++frame.count;
        width = (width + 1) / 2;
        height = (height + 1) / 2;
        if (width <= window || height <= window)
            break;
    }
}

void AlignedSparseLK::build_gradients(Frame& frame) {
    if (frame.derivatives_ready)
        return;
    for (int level = 0; level < frame.count; ++level) {
        const auto& image = frame.pyramid[level];
        auto& gradient = frame.gradients[level];
        gradient.create(image.rows, image.cols, CV_16SC2);
        scharr<<<blocks_for(image), dim3(32, 8)>>>(image, gradient);
        check_launch();
    }
    frame.derivatives_ready = true;
}

void AlignedSparseLK::calc(const cv::cuda::GpuMat& points, cv::cuda::GpuMat& next,
                           cv::cuda::GpuMat& status, cv::cuda::GpuMat& error) {
    build_pyramid(previous_);
    build_pyramid(current_);
    build_gradients(previous_);
    next.create(1, points.cols, CV_32FC2);
    status.create(1, points.cols, CV_8UC1);
    error.create(1, points.cols, CV_32FC1);
    for (int level = previous_.count - 1; level >= 0; --level) {
        track_level<<<points.cols, threads>>>(previous_.pyramid[level], current_.pyramid[level],
            previous_.gradients[level], points.ptr<float2>(), next.ptr<float2>(),
            status.ptr<unsigned char>(), error.ptr<float>(), level, level == previous_.count - 1);
        check_launch();
    }
}
