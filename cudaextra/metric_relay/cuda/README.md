# OpenCV CUDA tracking

The A8 config selects `policy.tracking_backend: "cuda_aligned"` by default,
using CUDA corner detection and the CPU-aligned sparse LK kernel. Select
`"cpu"` for CPU corners and CPU LK, or `"cuda"` for the previous OpenCV CUDA LK
path. All three backends use CPU AP3P-RANSAC/LM.

The CUDA frontend keeps two grayscale images on the GPU, uploads the current
image once per frame, and downloads only sparse corners, LK coordinates, status,
and errors. It uses 300 corners (from `max_corners`), quality 0.01, minimum distance
7, block size 5, a 21x21 LK window, maxLevel 3, 18 iterations, and no initial flow.
The Python filtering and all PnP acceptance thresholds remain unchanged.

CUDA sparse LK uses the bundled OpenCV 5.1.0 source patch to match the CPU
termination rules: stop when the squared displacement is at most 0.02 squared;
otherwise, if consecutive displacements nearly cancel (each summed component
has magnitude below 0.01), move back half the last displacement and stop.
The epsilon check runs before the oscillation check, as in CPU LK. Each pyramid
level still permits at most 18 iterations. Both sparse CUDA kernel paths are
patched; dense optical flow is untouched.

For `"cuda"`, the patch aligns termination and keeps the original CUDA sampling
and validity checks. The separate `"cuda_aligned"` kernel follows
[OpenCV CPU LK](https://github.com/opencv/opencv/blob/5.1.0/modules/video/src/lkpyramid.cpp)
for the relay's 8-bit grayscale input: reflected image padding, zero-padded
Scharr gradients, 14-bit bilinear weights, the minimum eigenvalue test,
window bounds and the final photometric error. The GPU keeps the latest two
image pyramids for reuse. Floating point sums use a fixed GPU reduction order.

## Build

Use matching OpenCV and opencv_contrib **5.1.0** source trees. Build in a separate
directory with CUDA 12.8 or a compatible newer toolkit. On the tested Blackwell
server, `CUDA_ARCH_BIN=12.0`. Replace the source, install and Python paths below
for another machine. This does not replace the installed Python `cv2` package.

```sh
export PATH=/usr/local/cuda-12.8/bin:$PATH
# Apply once to pristine opencv_contrib 5.1.0, before building.
patch -d /path/to/opencv_contrib -p1 < /path/to/repo/metric_relay/cuda/opencv-5.1.0-lk-convergence.patch
cmake -S /path/to/opencv -B /path/to/opencv-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/path/to/opencv-cuda \
  -DOPENCV_EXTRA_MODULES_PATH=/path/to/opencv_contrib/modules \
  -DWITH_CUDA=ON -DCUDA_ARCH_BIN=12.0 -DCUDA_ARCH_PTX= \
  -DBUILD_LIST=core,imgproc,cudev,cudaarithm,cudafilters,cudawarping,cudafeatures2d,cudaimgproc,cudaoptflow,optflow,ximgproc,imgcodecs,stereo,geometry,features,video,flann \
  -DBUILD_SHARED_LIBS=ON -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DWITH_IPP=OFF \
  -DWITH_CUDNN=OFF -DWITH_CUBLAS=OFF -DWITH_OPENCL=OFF \
  -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF
cmake --build /path/to/opencv-build -j 12
cmake --install /path/to/opencv-build

# From the repository root; PyTorch supplies the pybind11 headers.
cmake -S metric_relay/cuda -B /path/to/relay-cuda-build \
  -DOpenCV_DIR=/path/to/opencv-cuda/lib/cmake/opencv5 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DPython3_EXECUTABLE=/path/to/environment/bin/python
cmake --build /path/to/relay-cuda-build -j 4
```

The resulting `metric_relay/_opencv_cuda*.so` is specific to the Python/platform
and remains an untracked build artifact. Keep the OpenCV install directory in
place: the extension links to its libraries using its build RPATH.

Run the usual `python -m metric_relay.run` command with
`configs/a8.json`. A8, native resolution, serial model
inference, compilation and positional caches are preserved.

On the tested server, Conda ships an older libstdc++ than the OpenCV build needs.
Use the system runtime for this process (also used for the CPU comparison):

```sh
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
cd /path/to/ff-original-quant
/root/autodl-tmp/ff-original-env/bin/python -m metric_relay.run \
  --config configs/a8.json --model depthpro2_l \
  --sequences 01 02 --output /path/to/new-run --run-key unique-run
```

The server's OpenCV install is `/root/autodl-tmp/ff-opencv-cuda/install`, and
its extension build directory is `/root/autodl-tmp/ff-opencv-cuda/extension`.

OpenCV CUDA allocations are outside the PyTorch allocator. For memory comparisons,
report device-level memory alongside PyTorch allocated/reserved statistics.


After applying this patch to an existing OpenCV build, rebuild the
`opencv_cudaoptflow` target and reinstall it; rebuilding only the Python
extension does not update the LK kernel:

```sh
cmake --build /root/autodl-tmp/ff-opencv-cuda/build2 --target opencv_cudaoptflow -j 12
cmake --install /root/autodl-tmp/ff-opencv-cuda/build2
```
