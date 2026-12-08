# LoMa-B + A4 forward PnP

本分支 `depth-a4-pnp-loma-b` 使用 [davnords/LoMa](https://github.com/davnords/LoMa) 的 LoMa-B（lomatch 1.2.0），替换帧间光流。保留固定锚点三维点、刷新时上一帧深度正向 PnP、新旧轨迹并集、A4、50% 保留率和最多补充 300 个 Shi–Tomasi 点。PnP 要求至少 24 个内点、25% 内点比例、4×3 网格中至少 4 格。

已有轨迹和新增点均在其精确像素位置提取 DeDoDe-G 描述子，LoMa-B 与当前帧 DaD 默认 2048 个候选点匹配，使用原生 0.1 置信度阈值和双向一致匹配；不通过最近邻替换轨迹编号。相比原生两端 DaD 的演示，此处源端保留本实验的选点/轨迹策略。检测器按原生最长边 1024、8 倍数缩放，描述器按原生 784×784 输入；匹配坐标回到深度模型处理后的图像坐标系。四个深度模型的输入尺寸和内参处理保持不变。

安装匹配依赖 `pip install lomatch==1.2.0`，首次构造会下载 DaD、DINOv2-L/14 和 LoMa-B 官方权重。服务器隔离安装于 `/root/autodl-tmp/ff-loma-deps`，权重位于原项目的 weights/torch。

```sh
PYTHONPATH=/root/autodl-tmp/ff-loma-deps TORCH_HOME=/root/autodl-tmp/ff-original-weights/torch /root/autodl-tmp/ff-original-env/bin/python -m metric_relay.run --config configs/depth_a4_pnp_loma_b_kitti.json --model depthpro2_l --output /path/to/new-run --run-key unique-run
```

配置默认 KITTI 01、02，序列首次跟踪失败立即退出；四模型批量运行器须在非零返回码后停止。三指标保持 Sim(3) 对齐口径。以下为历史分支说明和结果。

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
