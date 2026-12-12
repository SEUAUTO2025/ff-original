# VGGT-μ + DP2 · E4

基于 dp2-vggtmu-optimise 的 dcd706e，独立保留本次测试使用的运行模块。DP2 从归一化图像和实时焦距到深度及有效掩码整体捕获。VGGT-μ 分别捕获条件编码、图像编码和投影、12 步循环、相对位姿头、尺度头。保留 Camera Head、求解器、CPU PnP 和原始 FP32 权重及混合精度。仅支持串行双帧推理，沿用原框架但不启用量化。

## 运行

从仓库根目录进入 `cudaextra`。使用 Linux、Python 3.12、PyTorch 2.8.0+cu128 和 torchvision 0.23.0+cu128，依赖见 [requirements.metric.txt](requirements.metric.txt)。按 [CUDA LK 说明](metric_relay/cuda/README.md) 在本目录构建跟踪扩展。请将 configs/a4.json 和 configs/a8.json 中的数据、checkpoint、python_paths 改为本机路径。Depth Pro 2 的源码版本和权重链接见配置。权重、KITTI 数据与编译产物需另备。

```bash
cd cudaextra
size=l    # l / b / s
age=8     # 4 / 8
cfg="configs/a$age.json"
out=$(mktemp -d)
echo "$out"
python e4_entry.py accuracy --size "$size" --config "$cfg" --output "$out/e4"
python prefetch.py --size "$size" --config "$cfg" --output "$out/base"
for profile in base e4; do
  python benchmark_e4.py --profile "$profile" --size "$size" --config "$cfg" --output "$out/perf-$profile"
done
```

全量精度使用 KITTI 00–10，每条序列进行 Sim(3) 对齐，统计 ATE、相邻帧平移及旋转 RPE。检查 E4 输出的 graphs.json 确认各段重放次数。精度入口支持追加 `--sequences 00 --max-frames 100` 快速检查。

## 测速和记录

独占 GPU，KITTI 00 预热 64 帧，计时 1000 帧。results.json 最后一轮 prepared 与旧工程计时方式一致，提前准备图像和条件。前三轮 online 计入预处理。均排除读盘与 PNG 解码。显存单位 MiB，device 是 NVML 整卡采样峰值。图重放时 allocated 减少不能直接推断整卡占用降低。

RTX PRO 6000 Blackwell 实测，DP2-L A8 原版 → E4，prepared 为 154.93 → 175.14 FPS，online 中位数为 124.37 → 154.19 FPS。

- [首批性能](results/performance.csv) 和 [B、S A4 换序复测](results/reverse_performance.csv) 分开列出。prepared 前缀表示预处理外置。
- [全量均值](results/accuracy.csv) 和 [逐序列对比](results/paired.csv) 包含六组。原版 A8 精度使用同配置存档复算。所有速度与显存均为本轮采集。
