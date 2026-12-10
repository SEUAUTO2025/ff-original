# DP2 + VGGT-μ 流式深度与位姿工程说明

这个分支逐帧输出相机位姿和深度。**需要建立新锚点时才调用模型，其他帧用光流跟踪和几何计算接力。** DP2 负责给新锚点测深度，VGGT-μ 负责估计相邻两帧之间的运动。GPU 负责神经网络、稠密深度处理和光流，CPU 负责用少量匹配点求解 PnP。

本文对应 [`dp2-vggtmu-optimise` 的实现提交 `2d07959`](https://github.com/SEUAUTO2025/ff-original/commit/2d0795967ec1fca5f6a2fc5a75a9ca41c16bcd19)。

## 每一帧怎么处理

**锚帧**是最近一次重新预测深度的帧。系统从锚帧挑出最多 300 个角点，用深度和相机内参把角点变成三维点。接下来，每帧只更新这些点在图像上的二维位置，保留它们在锚帧相机坐标系里的三维位置。

```mermaid
flowchart TD
    A["当前帧 RGB 和相机内参"] --> B{"首帧？"}
    B -->|是| C["DP2 预测深度<br/>以首帧相机为世界坐标原点"]
    B -->|否| D["LK 跟踪上一帧的角点"]
    D --> E{"锚龄到上限或跟踪点留存低于 50%？"}
    E -->|是| F["DP2 预测新深度<br/>VGGT-μ 估计当前帧到上一帧的位姿"]
    E -->|否| G["PnP 求当前位姿<br/>将锚帧深度重投影到当前帧"]
    G -->|求解失败或覆盖率不足| F
    G -->|成功| H["输出当前帧位姿和深度"]
    C --> I["重新选角点并建立锚点"]
    F --> I
    I --> H
```

- **普通帧。** LK（Lucas–Kanade 光流）给出角点从上一帧到当前帧的二维位置。PnP 用锚帧的三维点、当前帧的二维位置和相机内参求相对位姿，再换算到世界坐标系。GPU 把锚帧深度投到当前帧，同一像素保留最近表面，投不到的区域标记为无效。
- **刷新帧。** DP2 读取当前帧，预测新的度量深度。VGGT-μ 读取上一帧和当前帧，用预测的度量尺度恢复双帧外参平移。将得到的「当前相机 → 上一帧相机」变换接到上一帧的全局位姿上，再用当前帧重建锚点。首帧以单位位姿建锚，只调用 DP2。
- **刷新规则。** A4/A8 把锚龄上限设为 4/8 帧。跟踪点相对建锚时的留存低于 50%，或者 PnP 求解未通过，也会提前刷新。接力逻辑支持深度覆盖率门槛，两份默认配置均设为 `0.0`。两模型默认串行执行（`parallel_refresh: false`）。 [逐帧处理](metric_relay/tracker.py) · [A4 配置](configs/lk_refresh_vggtmu_kitti.json) · [A8 配置](configs/lk_refresh_vggtmu_kitti_a8.json)

## 用了哪些模块

| 模块 | 输入、输出与职责 |
| --- | --- |
| 数据读取 | 返回 RGB 和标定内参 `K`。KITTI 跟踪使用原图像坐标，真值用于推理后的轨迹评测。 [`data.py`](metric_relay/data.py) |
| Depth Pro 2-L（DP2） | 由当前帧 RGB 和标定焦距生成以米为单位的深度。内部按官方流程补齐到 32 的倍数，并将输出裁回原尺寸。入口也提供 MoGe-2、MoGe-3 和 DA3Metric-Large 深度适配器。 [`models.py`](metric_relay/models.py) |
| VGGT-μ | 使用 `vggtmu==1.1.1`。两帧 RGB 经过官方长边 256、patch 16 的预处理，内参同步变换后作为焦距条件。用官方 `predict` 生成双帧外参和尺度，返回当前相机到上一帧相机的相对变换。 [`pose_fallback.py`](metric_relay/pose_fallback.py) |
| OpenCV CUDA 角点与稀疏 LK | 在锚帧检测角点，在相邻帧间跟踪，输出二维坐标、状态和误差。Python 再根据误差和图像边界筛选匹配。 [Python 接口](metric_relay/cuda_tracking.py) · [C++ 绑定](metric_relay/cuda/opencv_cuda.cpp) |
| CPU PnP 与 GPU 深度重投影 | CPU OpenCV 用 AP3P-RANSAC 和 LM 求位姿，检查内点数、比例及分布。GPU 用该位姿将锚帧三维点投回当前图像，生成深度和有效掩码。 [`geometry.py`](metric_relay/geometry.py) |
| 运行和评测 | 记录逐帧刷新原因、模型调用次数与预测位姿。序列结束后做 Sim(3) 对齐，报告 ATE 和相邻帧平移、旋转 RPE 的 RMSE。 [`run.py`](metric_relay/run.py) · [`metrics.py`](metric_relay/metrics.py) |

## 速度是怎么提上去的

1. **减少模型调用。** 深度和位姿模型只负责建锚或刷新。锚点有足够的有效匹配时，使用 LK、PnP 和深度重投影延续上一锚帧的信息。A4/A8 体现的是刷新频率与几何接力长度的取舍，测速时应同时记录实际刷新次数。 [刷新逻辑](metric_relay/tracker.py)
2. **减少整张深度图的 CPU/GPU 搬运。** DP2 的稠密深度和有效掩码留在 GPU。同尺寸的锚帧复用像素网格，由 GPU 完成稠密反投影。CPU 只接收稀疏角点位置对应的深度和有效性，用来构造 PnP 所需的三维点。 [GPU 锚点实现](https://github.com/SEUAUTO2025/ff-original/commit/298c1cb)
3. **编译重复运行的模型模块。** 用 `torch.compile(mode="reduce-overhead")` 编译 DP2 的编码器块，以及 VGGT-μ 的编码器块、帧内块和全局块，降低推理执行开销。两模型沿用各自的原生预处理、权重与求解流程。编译可能改变浮点舍入，轨迹指标应随版本一起复核。 [编译实现](metric_relay/optimisation.py)
4. **缓存随空间尺寸重复计算的 RoPE。** DP2 缓存编码器的空间 RoPE，VGGT-μ 缓存编码器和主干的空间 RoPE。缓存命中依赖输入几何和频率缓冲区状态。相关尺寸、设备或类型变化时重新计算，训练或启用梯度时调用原实现。 [位置编码缓存](metric_relay/optimisation.py)
5. **把角点和光流计算放到 GPU。** 每帧上传一次灰度图，GPU 保留最近两帧的金字塔。建锚时下载稀疏角点，接力时下载跟踪坐标、状态和误差。默认的 `cuda_aligned` LK 按 CPU 版的梯度、采样、有效性判定和提前停止规则实现。GPU 角点检测和浮点归约仍可能产生不同的跟踪结果。 [CUDA 后端说明及编译方法](metric_relay/cuda/README.md)

## 已有测速

三组对照均在 RTX PRO 6000 Blackwell 上运行。使用 KITTI 00、DP2-L + VGGT-μ、A4 串行、1241×376，预热 64 帧后统计 1,000 帧的吞吐量。三行是各自的独立对照。

| 这组对照改动了什么 | 对照 | 应用优化 |
| --- | ---: | ---: |
| 稠密深度与锚点留在 GPU | 38.9 FPS | 59.8 FPS |
| 在 GPU 锚点版本上开启模型编译和 RoPE 缓存 | 59.6 FPS | 81.0 FPS |
| 将 CPU 角点与 LK 切换为 `cuda_aligned` | 78.5 FPS | 107.2 FPS |

这三组 A4 对照各测到 269 次深度刷新和 269 次位姿模型调用。测速记录在评测服务器的 `ff-lk-pose-fallback-runs` 下，分别为 `native-gpu-anchor-benchmark`、`compile-cache-benchmark` 和 `cuda-lk-aligned-20261209` 的 `results.json`。这些数字表示预热后单序列片段的吞吐量。全序列轨迹质量使用 ATE 和 RPE 单独衡量。

## 运行与对照入口

在已安装模型依赖并编译 CUDA 跟踪扩展的环境中，从仓库根目录运行。配置里的数据和权重路径需要指向本机对应文件。使用 `--sequences` 指定序列，为每次运行提供独立的输出目录。

```bash
python -m metric_relay.run \
  --config configs/lk_refresh_vggtmu_kitti.json \
  --model depthpro2_l --sequences 01 02 \
  --output /path/to/new-run --run-key dp2-vggtmu-a4
```

- **比较跟踪后端。** `policy.tracking_backend` 可设为 `cpu`、`cuda` 或默认的 `cuda_aligned`。两种 CUDA 路径都使用 GPU 角点，区别在 LK kernel。 [后端和构建说明](metric_relay/cuda/README.md)
- **比较编译和缓存。** 将 `models.depthpro2_l.optimisation` 和 `pose_fallback.optimisation` 中的 `compile`、`cache_positions` 都关闭，即可运行保留 GPU 锚点、使用 eager 模型的对照。 [配置示例](configs/lk_refresh_vggtmu_kitti.json)
