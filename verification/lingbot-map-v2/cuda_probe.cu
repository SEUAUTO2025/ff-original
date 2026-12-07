#include <cuda_runtime.h>
#include <cstdio>
__global__ void probe(float* values) { values[threadIdx.x] = threadIdx.x * 2.0f; }
int main() {
    float *device = nullptr, host[32];
    cudaError_t status = cudaMalloc(&device, sizeof(host));
    if (status != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(status)); return 1; }
    probe<<<1, 32>>>(device);
    status = cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost);
    cudaFree(device);
    if (status != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(status)); return 2; }
    for (int i = 0; i < 32; ++i) if (host[i] != i * 2.0f) return 3;
    std::puts("CUDA 12.8 sm_120 kernel passed");
    return 0;
}
