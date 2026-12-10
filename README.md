# DP2-L + VGGT-μ + RePoseD

The A4 and A8 KITTI configs set `policy.refresh_pose` to `reposed_age`.
An anchor-age refresh with at least the configured LK retention ratio tries
calibrated RePoseD using the old anchor and the new DP2-L depth. Rejected
RePoseD estimates and other refreshes use VGGT-μ on adjacent frames.
Relay frames use the existing AP3P and fused CUDA depth reprojection.

Install the tested PoseLib revision in the inference environment. Building
it requires CMake, a C++17 compiler, and Eigen 3 headers.

```sh
python -m pip install 'git+https://github.com/PoseLib/PoseLib.git@6a636b1d84273d5e3ba97676463476569611572a'
```

Run DP2-L with the KITTI entry point. A4 uses
`configs/lk_refresh_vggtmu_kitti.json` and A8 uses
`configs/lk_refresh_vggtmu_kitti_a8.json`. Set `policy.refresh_pose` to
`vggt_mu` for the original refresh strategy. Per-sequence metrics record
`reposed_attempts`, `reposed_calls`, and VGGT-μ `pose_model_calls`.

```sh
/root/autodl-tmp/ff-original-env/bin/python -m metric_relay.run --config configs/lk_refresh_vggtmu_kitti.json --model depthpro2_l --sequences 01 02 --output /path/to/new-run --run-key unique-run
```

## Inherited inference optimisations

A4/A8 default to CUDA corner detection and the CPU-aligned CUDA sparse LK kernel. PnP continues to use CPU OpenCV. Set `policy.tracking_backend` to `cpu` for CPU tracking or `cuda` for the previous OpenCV CUDA LK path. See [CUDA tracking](metric_relay/cuda/README.md) for build instructions and backend differences.

Native resolution, GPU anchor construction, serial A4/A8. DP2 encoder blocks and VGGT-mu encoder/shared trunk blocks use torch.compile(mode="reduce-overhead"). Spatial RoPE caches preserve native outputs and invalidate on geometry, device, dtype or frequency-buffer version changes; training/grad-enabled calls bypass caches. DP2 depth decoder has no separate positional embedding to cache. The relay solver is AP3P. VGGT-μ runs 12 loop steps on fallback. The weights and precision match the optimise baseline. Compilation can change floating-point rounding and downstream trajectories; it is not bitwise-equivalent inference. Set models.depthpro2_l.optimisation and pose_fallback.optimisation compile/cache_positions to false for the GPU-anchor baseline.

# Native-resolution DP2 + VGGT-mu with GPU anchor construction

Serial A4. DP2 dense depth remains on GPU; only sparse LK depth samples transfer to CPU. Cache homogeneous pixel grid on GPU and build dense anchor points on GPU, preserving invalid-depth masking. No input resize.

## Original VGGT-μ refresh strategy

`dp2-vggtmu-optimise` 的基线策略（`policy.refresh_pose=vggt_mu`）：每次重新预测深度，同时使用 VGGT-μ 预测当前帧相对上一帧的位姿。旧版“反向 PnP 失败才调用 VGGT-μ”保留在提交 `feaca3c`。四个深度模型保留各自原生预处理，使用数据集内参；A4、累计保留率 50%、最多 300 个角点。

- 首帧：预测深度，以单位矩阵设定世界坐标原点，初始化选点；没有前一帧，不调用双帧位姿模型。
- 非刷新帧：上一帧到当前帧做 LK，保留固定锚点三维点，用正向 PnP 定位当前帧并重投影深度。
- 锚龄到 4、累计保留率低于 50%、PnP 失败或深度覆盖率不足：预测当前帧新深度，并直接调用 VGGT-μ；不再尝试刷新帧的反向 PnP。
- VGGT-μ 只输入上一帧和当前帧原始 RGB，数据集内参经其原生裁剪/缩放转换后作为焦距条件。将官方预测 scale 乘到外参平移，求 `T_previous_from_current = E_previous @ inverse(E_current)`，全局 C2W 为 `P_current = P_previous @ T_previous_from_current`。不使用真值或未来帧。
- 每次刷新后使用当前帧新深度重新选最多 300 个角点建立锚点，不保留新旧匹配并集；后续帧继续 LK + PnP。
- 非刷新帧 PnP 门槛不变：至少 24 个内点、25% 内点比例、4×3 网格至少 4 格。模型异常会终止实验并记录失败。

VGGT-μ 使用 `vggtmu==1.1.1`，官方 256 长边/16 patch 预处理、双帧 `predict` 与默认 pose averaging。其输入几何与深度模型独立。

A8 使用 `configs/lk_refresh_vggtmu_kitti_a8.json`，默认测试 KITTI 00–10。锚龄为 8，其他设置与 A4 相同。并行启动时为各实验指定独立的 `--output` 和 `--run-key`。

配置位于上述 JSON；其他支持的深度模型为 `moge2_vitl`、`moge3_vitl`、`da3metric_large`。依赖目录 `/root/autodl-tmp/ff-pose-fallback-deps`，VGGT-μ 权重 `/root/autodl-tmp/ff-original-weights/vggtmu.pt`。

逐帧日志记录 `pose_source`、`pose_model_calls` 和 `refresh_*` 原因。完整序列采用 Sim(3) 对齐，报告 ATE、平移/旋转 RPE RMSE。以下为历史版本说明。

---

# depth-a4-pnp+

本分支保留非刷新帧的固定锚点三维点 PnP；刷新帧用上一帧输出深度正向 PnP 定位，随后预测当前新深度并建立新锚点供后续帧使用。配置 `configs/depth_a4_pnp_plus_kitti.json`：A4、50%、KITTI 01/02、首次跟踪失败立即停止。详见 [运行说明](METRIC_DEPTH_A4.md)。

以下说明和已有结果为原始基线历史，不代表本分支测试结果。

---

# ff-original：单目度量深度 + A4 LK/PnP

每隔 4 帧（或匹配不足时）调用单目度量深度模型，用新深度和跨帧 LK 匹配估计锚点位姿；其他帧运行 LK/PnP 接力与深度重投影。支持 Depth Pro 2-L、MoGe-2 ViT-L、MoGe-3 ViT-L、DA3Metric-Large，分别使用官方原生预处理和数据集标定内参。

- [运行方法、模型配置与评测协议](METRIC_DEPTH_A4.md)
- [KITTI 00–10 评测结果与失败记录](results/kitti_a4_20261207/README.md)
- 新入口：`python -m metric_relay.run --config configs/metric_depth_a4_kitti.json --model <model> --output <new-directory> --run-key <new-id>`
- `original` 分支保存源服务器原始源码快照；`metric-depth-a4` 分支包含本实验。

## 原始 LingBot-Map-v2 源码说明

以下为迁移时保留的原始说明，所列 LingBot 权重和历史结果不属于新的单目深度实验依赖。

这份代码与单独传输的《LingBot-Map-v2 加速实验总结》配套。模型使用本机实际运行的工作树，其中包含发布版本 ad8112c 之后的本地选帧改动。每份文件的 SHA-256 见 SHA256SUMS。

| 要找的实现 | 入口 |
|---|---|
| 原版在线推理与本地四分之一选帧 | [模型](baseline/lingbot-map-v2/lingbot_map2/aggregator/stream.py) · [选帧函数](baseline/lingbot-map-v2/lingbot_map2/utils/load_fn.py) |
| A8 与原版的完整 KITTI 09 对照 | [full_kitti09.py](experiments/a8_native_compare/full_kitti09.py) |
| A8 二维跟踪接力与六片段消融 | [跟踪器](experiments/relay_round1/live.py) · [六片段运行器](experiments/combined_round1/run_combined.py) |
| 固定 Key4 基准 | [ling.py](evaluation/key4_full_20261204/ling.py) |
| 全帧删层、密集校准、关键帧恢复 | [删层](evaluation/lingbot2_pruning_kitti/variant.py) · [校准](evaluation/lingbot2_pruning_kitti/calibrate_state.py) · [关键帧恢复](experiments/lingbot_key_restore/runtime.py) |
| B18/B20 长序列与短序列策略 | [运行器](experiments/lingbot_native_key_pruned/runner.py) · [长短路由评分](experiments/lingbot_native_key_pruned/length_score.py) · [短片](experiments/lingbot_native_key_pruned/short_static.py) |
| 只读刷新、历史选帧、新表面 | [刷新回放](outputs/adaptive_refresh_restart/causal_pilot/check.py) · [历史干预](experiments/lingbot_history_effect/age_probe.py) · [可见性实验](experiments/surface_budget/visibility_intervention.py) |
| 在线持久关键帧草稿 | [预算与触发策略](experiments/a8_online_keyframes/policy.py) · [光流与几何信号](experiments/a8_online_keyframes/signals.py) · [预算测试](experiments/a8_online_keyframes/test_policy.py) |

## 查看和测试

在本目录可直接用 Python 测试选帧预算。该测试只使用标准库。

```sh
python3 -m unittest discover -s experiments/a8_online_keyframes -p test_policy.py -v
```

完整 KITTI 09 的 A8 采用 Uniform320。在线选帧目录是后来讨论时留下的独立草稿，暂时没有接入该评测。

## 复现实验所需输入

原版权重位于 weight/lingbot-map-v2-base-streaming/model_weights.pt。包内提供模型配置、权重校验值和原机环境版本。GPU 推理还需要相应的 CUDA、PyTorch、FlashInfer、OpenCV 等运行依赖，KITTI 等图像、真值及清单。删层与校准需要拟合出的参数，可通过对应校准脚本生成。部分脚本和历史清单引用原机绝对路径 /root/autodl-tmp，迁移时应与实际数据、环境和输出位置对齐。

全序列 A8 运行器还会读取六片段实验生成的 outputs/write_value_round1/combined/kitti-09/r0/a8_relay.npz 及原版评测生成的 evaluation/lingbot2_vs_abot_20261130/results/kitti/09/lingbot2/poses_raw.npy 做一致性核验。数值归档、模型权重、拟合参数和视频数据需单独准备。GPU 测试与环境安装不会在解压时自动启动。
