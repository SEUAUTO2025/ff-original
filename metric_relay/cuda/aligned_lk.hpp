#pragma once

#include <opencv2/core/cuda.hpp>
#include <array>

// Sparse LK for the relay's CV_8UC1 frames, with OpenCV CPU sampling and validity rules.
class AlignedSparseLK {
public:
    void advance(const cv::cuda::GpuMat& image);
    void calc(const cv::cuda::GpuMat& points, cv::cuda::GpuMat& next,
              cv::cuda::GpuMat& status, cv::cuda::GpuMat& error);

private:
    static constexpr int levels = 4;
    struct Frame {
        cv::cuda::GpuMat image;
        std::array<cv::cuda::GpuMat, levels> pyramid;
        std::array<cv::cuda::GpuMat, levels> gradients;
        int count = 0;
        bool derivatives_ready = false;
    };
    static void build_pyramid(Frame& frame);
    static void build_gradients(Frame& frame);
    Frame previous_;
    Frame current_;
};
