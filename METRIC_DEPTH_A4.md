# depth-a4-pnp+：刷新帧正向 PnP

当前 BERLOF 对照仅将 PnP 内点空间覆盖门槛从 4×3 网格中的至少 4 格降为至少 3 格。其余设置保持不变：至少24内点且比例至少25%、300点新旧并集、A4、50%累计保留率、1像素前后向检查、关闭历史位姿初值。KITTI 01/02 顺序测试，首次失败即停。

本轮使用 BERLOF（OpenCV 稀疏 RLOF 的 ST_BILINEAR 求解器与鲁棒 M-estimator），保留300候选点新旧并集、A4、50%累计保留率和PnP至少24内点且比例至少25%的条件。配置 flow_method=berlof、motion_guided_lk=false。

从 ff-original/metric-depth-a4 的 b4ca2e3 派生，非刷新帧仍使用固定锚点三维点。刷新帧改用上一帧输出深度正向定位，再刷新当前深度供后续帧使用。反投影仍用于建立三维点，删除的是反向 PnP。

本次测试使用 A4、50% 累计 LK 保留率、原生分辨率和原有 Sim(3) 评分：
```bash
cd /root/autodl-tmp/ff-depth-a4-pnp-plus
/root/autodl-tmp/ff-original-env/bin/python -u -m metric_relay.run \
 --config configs/depth_a4_pnp_plus_kitti.json --model depthpro2_l \
 --output /root/autodl-tmp/ff-depth-a4-pnp-plus-runs/first-stop/depthpro2_l \
 --run-key depth-a4-pnp-plus-depthpro2_l-20261208-001
```
配置启用 `stop_on_tracking_failure`：01/02 中任何序列跟踪失败即退出，不继续下一条。批次按 Depth Pro 2、MoGe-2、MoGe-3、DA3Metric 顺序串行运行，任一失败后不启动后续模型。历史 results 仅为旧实现基线。

---

# 单目度量深度 + LK/PnP 接力

本分支在 `original` 源码快照基础上新增 `metric_relay`，复用原接力方案的金字塔 LK、AP3P RANSAC、LM 精修和固定三维地标思路。原 LingBot 实现保留在原目录，新的运行入口不导入 LingBot，不需要其权重或 KV cache。

## 运行

所有实验参数、模型路径及数据路径集中在 `configs/metric_depth_a4_kitti.json`。

80% 保留率对照使用 `configs/metric_depth_a4_kitti_r80.json`，与上述 50% 配置仅有
`policy.min_track_ratio` 从 `0.5` 改为 `0.8` 的差异。锚龄仍为 A4，模型、图像预处理、
PnP 门槛和评分方式均保持一致。将下方命令的配置改为该文件，输出目录改为
`/root/autodl-tmp/ff-original-runs/r80-20261207/depthpro2_l`，并使用新的
`metric-a4-r80-depthpro2_l-20261207-001` run-key；其余模型按同样方式替换名称。
50% 的旧结果保留在原目录。提高阈值是否改善完整轨迹，需要以实测结果判断。

```bash
cd /root/autodl-tmp/ff-original
/root/autodl-tmp/ff-original-env/bin/python -u -m metric_relay.run \
  --config configs/metric_depth_a4_kitti.json \
  --model depthpro2_l \
  --output /root/autodl-tmp/ff-original-runs/depthpro2_l \
  --run-key metric-a4-depthpro2_l-20261207-001
```

`--model` 可选 `depthpro2_l`、`moge2_vitl`、`moge3_vitl`、`da3metric_large`。新运行使用新的输出目录和 `run-key`，避免混入旧结果。短测可加 `--sequences 04 --max-frames 24`，必须另选输出目录；完整评测不加帧数限制。

## 每帧计算

1. 第一帧预测度量深度，位姿设为单位矩阵。使用数据集内参将角点反投影成三维点，建立锚点。
2. 普通帧通过上一帧灰度图及二维点做 LK；二维位置逐帧更新，三维地标仍固定在真实深度锚点坐标系中。PnP 求出锚点到当前帧的变换 `T_cur_anchor`，输出 `pose_cur = pose_anchor @ inverse(T_cur_anchor)`。
3. 锚龄达到 4、存活点数与锚点初始有效点数之比低于配置的 `min_track_ratio`（原对照 50%，r80 对照 80%），或 PnP 失败时，预测**当前帧**深度。无未来帧、无真值位姿输入。当前帧随后成为供下一帧使用的新锚点。这个累计 LK 保留率门槛独立于 PnP 内点比例和空间分布检查。
4. 刷新帧先用**上一帧输出深度**做正向 PnP：重新检测上一帧角点并 LK 到当前帧，在上一帧深度图采样、用上一帧 K 反投影；以当前帧二维匹配为观测求 `T_cur_prev`，得到 `pose_cur = pose_prev @ inverse(T_cur_prev)`。定位成功后才调用模型预测当前新深度、更新当前锚点三维点供后续帧使用。新深度不参与当前帧的定位，已删除反向 PnP。
5. 接力帧深度由原锚点深度、相对变换和当前内参进行四邻域投影，碰撞保留近表面。未覆盖位置保持深度 0 且 `valid=false`，不当成真实深度。默认不以覆盖率触发刷新；可通过 `min_coverage` 启用该条件。

如果上一帧深度无法提供可靠的正向 PnP，该序列明确记录 `TrackingLost`，保存已产生轨迹后继续尝试其他序列。不会填入静止位姿，不会把失败序列的前缀成绩当成全序列成绩。深度估计本身不能解决完全丢失对应点后的定位。

## 模型、分辨率与内参

| 模型 | 版本 | 原生处理 | 度量尺度 |
|---|---|---|---|
| Depth Pro 2-L | 334M，官方 `depthpro2-l` | 原图；官方内部补边到 32 倍数，patch16；输出去补边 | 调用 `infer`，提供数据集 `fx`，关闭不需要的焦距估计网络 |
| MoGe-2 ViT-L | `Ruicheng/moge-2-vitl`，326M | 官方 `resolution_level=9` 自适应 patch14 网格；深度恢复到原图尺寸 | 给定由数据集 `fx` 换算的水平 FOV，使用官方 metric depth |
| MoGe-3 ViT-L | `Ruicheng/moge-3-vitl`，370M | 官方分辨率策略，3 次稀疏细化；输出为原图尺寸 | 同上 |
| DA3Metric-Large | `depth-anything/DA3METRIC-LARGE` | 官方 `upper_bound_resize`，长边 504，宽高对齐 patch14 | 规范化深度乘处理后 `mean(fx, fy)/300`，沿用官方换算 |

各模型均独立处理当前锚点图像；Depth Pro 2 不使用视频缓存或未来帧。模型的完整参数量在加载后记录到 `summary.json`。预处理采用官方代码，版本固定在配置中的 `upstream_revision`。MoGe 的内部预测内参不用于 LK/PnP；三维点始终使用数据集的完整内参重新反投影。

MoGe 的官方推理接口只接收水平 FOV，不接收完整的主点和非等距焦距；本实现按官方接口传入由 `fx` 换算的 FOV。后续反投影、重投影和 PnP 均使用数据集的完整 K。

KITTI 使用 `image_2` 和 `calib.txt` 的 `P2[:,:3]`。内参默认按序列读取一次复用；若提供 `sequences/XX/intrinsics.npy`，支持 `[3,3]` 或逐帧 `[N,3,3]`。内参必须对应原始图像；DA3 官方预处理会同步变换它。流内图像应保持相同的处理后尺寸。

KITTI 位姿真值定义在 rectified camera 0；评分前通过 `P2` 的标定平移将其转换为 camera 2 位姿。这只是固定传感器坐标变换，不将真值传入推理。

## 评测与结果

7Scenes 和 VBR 使用 `configs/metric_depth_a4_7scenes_r80.json`、`configs/metric_depth_a4_vbr_r80.json`，均为 A4、累计保留率 80%。保持同一 `python -m metric_relay.run` 入口，只替换 `--config`、输出目录和运行标识。模型原生预处理、LK/PnP 和评分公式与 KITTI 相同。

7Scenes 沿用原仓库七场景 `seq-01` 子集（6,500 帧），不是官方重定位 TestSplit。输入 `<root>/<scene>/seq-01/*.color.png`，评分读取对应 `.pose.txt`；RGB 内参沿用原协议 `fx=fy=525, cx=320, cy=240`。真值深度不参与模型推理。

VBR 使用七条 `*_processed_aligned` 序列，输入各序列 `rgb/*.png` 和 `intrinsics.txt`，评分使用 `camera_pose.txt` 的 `index tx ty tz qx qy qz qw`。位姿已按排序后的 RGB 顺序重新编号为 0..N-1；图片名仍可能保留不同起点或步长，因此按排序后的行序对应，不能把图片名直接当作位姿行号。标定在序列内复用。图像使用原始分辨率交给各模型适配器。

两个数据集各四模型，在原“传统方法” Session 追加八条独立记录，保留 KITTI 记录。

KITTI 00–10，全帧、stride 1。三个指标沿用原仓库 `evaluation/lingbot2_vs_abot_20261130/score.py` 的公式：

- 每条序列拟合一次 Sim(3)，计算平移 ATE RMSE（米）。
- 同一对齐后的相邻帧位姿，计算平移 RPE RMSE（米）。
- 相邻帧旋转 RPE RMSE（度）。

所有选定序列都成功后，才给出序列等权宏平均；失败项明确保留。Sim(3) 会校正轨迹尺度，不能据此证明未经校正的绝对尺度准确。

每个模型输出 `summary.json`、`state.json`、`run_config.json`，以及每序列的 `poses_raw.npy`、`poses_aligned.npy`、`poses_gt.npy`、`metrics.json`、`frames.jsonl`、`routing.npz`。完整深度由跟踪器每帧生成；默认不落盘大体积深度，如需保存，设 `save_depth=true`。

状态文件由运行器和心跳线程原子更新，含 `run_key`、递增序号、进程启动标识与进度；`python -m metric_relay.state <state.json>` 只读查询，心跳过期或进程身份不符返回 unknown。异常/跟踪失败与采集失败分开处理。

## 环境与官方依赖

部署使用独立 venv，复用服务器已有 PyTorch 2.8.0+cu128，仅在新环境中安装其他依赖。官方代码在仓库外的 `/root/autodl-tmp/ff-original-deps`，权重在 `/root/autodl-tmp/ff-original-weights`；它们不随本仓库提交。

核心推理包固定在 `requirements.metric.txt`。已有匹配 CUDA 的 PyTorch / torchvision 环境可按以下方式建立独立环境：

```bash
python -m venv --system-site-packages /root/autodl-tmp/ff-original-env
/root/autodl-tmp/ff-original-env/bin/pip install -r requirements.metric.txt
```

按配置中的 revision 准备三个官方仓库，设置各模型 `python_paths`；MoGe 的三个额外包从下列固定提交安装（本次使用对应源码目录的 `pip install --no-deps -e <path>`）。权重文件名和绝对路径见配置。移动到其他服务器时修改这些路径及 `dataset_root`。

官方源码：

- https://github.com/apple-aiml-research/ml-depth-pro-2
- https://github.com/microsoft/MoGe
- https://github.com/ByteDance-Seed/Depth-Anything-3

对应官方权重（下载后保存为配置中指定的文件名）：

- [Depth Pro 2-L](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-l-tegstu7fim.pt) → `depthpro2-l.pt`
- [MoGe-2 ViT-L](https://huggingface.co/Ruicheng/moge-2-vitl) 的 `model.pt` → `moge2-vitl.pt`
- [MoGe-3 ViT-L](https://huggingface.co/Ruicheng/moge-3-vitl) 的 `model.pt` → `moge3-vitl.pt`
- [DA3Metric-Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE) 的 `model.safetensors` → `da3metric-large.safetensors`

MoGe 的额外依赖使用其官方固定版本：`utils3d-moge@62f09d58509485564e24d5d9f6aac9ee9ebc0c37`、`pipeline@1c511390d90226c00c101f34b84df26a0f8789b4`、`FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf`。本入口只需要推理，不加载 DA3 的网页、3DGS、视频导出等额外模块。各上游代码和权重遵循其自身许可证。

## 科研看板

分组“传统方法”，Session `traditional-metric-depth-a4-kitti-20261207`，四个模型分别登记。每个实验展示三个指标的逐序列静态 SVG、可悬停/缩放/平移的独立 HTML，以及原始数值表；未完成序列留空。

四个模型的评测尝试全部结束后，另行汇总共同完整成功的序列，并通过 `comparison.json` 提供三指标的序列等权均值。图中明确标为共同成功子集，不能视为完整 00–10 的均值。该汇总按模型 `run_key` 匹配，旧运行的比较不会显示到新运行上。

`dashboard/collect.py` 只读采集服务器 JSON/日志，使用本机独立加密凭据与固定 SSH 主机密钥；凭据不在仓库中。`dashboard/render.py` 接收 `--input-dir` 和 `--output-dir`。本机绘图依赖见 `dashboard/requirements.lock.txt`。看板打开时默认每 600 秒更新，关闭网页后不自动采集；可手动刷新。采集及绘图不会启动或停止实验。

## Motion-guided LK 来源与适配
参考 VINS-Fusion 的 [predictPtsInNextFrame](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/blob/master/vins_estimator/src/estimator/estimator.cpp#L1369) 匀速位姿预测和 [setPrediction / trackImage](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/blob/master/vins_estimator/src/featureTracker/feature_tracker.cpp#L108) 投影初值机制；本仓库 experiments/relay_round1/shared.py 的 lk 已有可传 initial 的 OpenCV 调用方式。这里是适配现有 NumPy 跟踪器的实现，不是移植 VINS 的完整 VIO 流程，也不引入 IMU、滑窗优化或其额外筛选。

设最近两帧输出位姿为 P_older、P_previous（均为C2W），预测 P_current = P_previous @ inverse(P_older) @ P_previous。旧轨迹的锚点三维点通过 inverse(P_current) @ P_anchor 投影；新候选角点由上一帧输出深度反投影，再通过 inverse(P_current) @ P_previous 投影。全程只使用历史预测位姿，不使用当前真值或未来帧。

投影位置传入 calcOpticalFlowPyrLK 的 nextPts 并开启 OPTFLOW_USE_INITIAL_FLOW；金字塔仍为 maxLevel=3，窗口21×21，原误差与边界筛选不变。首个帧间匹配因没有两帧位姿而使用普通LK；深度缺失、投影到相机后方或图外的点回退同像素位置初值，不因此直接丢点。序列内按等间隔帧处理，当前KITTI为stride 1。可通过 policy.motion_guided_lk=false 做同代码无引导对照。

## BERLOF 适配与环境
BERLOF 对应 Senst 等 ICIP 2013 的 Robust Local Optical Flow Estimation using Bilinear Equations for Sparse Motion Estimation。作者 [RLOFLib](https://github.com/tsenst/RLOFLib) 指向 OpenCV contrib 开源实现；[ST_BILINEAR](https://github.com/opencv/opencv_contrib/blob/4.x/modules/optflow/include/opencv2/optflow/rlofflow.hpp) 明确引用 Senst2013。本实验是该公开实现的CPU稀疏跟踪适配，不声称逐项复现KITTI榜单的2013旧GPU程序。

使用 ST_BILINEAR、SR_FIXED、M-estimator（官方sigma=3.2/7）、21像素窗口、maxLevel=3、maxIteration=18。关闭后续2016版本的illumination/global-motion模块，关闭历史位姿初值；以1像素前后向一致性误差筛选匹配。RLOF返回的error是前后向误差，不使用LK的32灰度误差阈值。status、有限值和图像边界也参与筛选。配置恢复 flow_method=lk 可以继续使用原LK；motion_guided_lk控制位姿引导。

独立依赖目录避免覆盖旧实验的OpenCV（同为5.1.0.95）：
```bash
/root/autodl-tmp/ff-original-env/bin/python -m pip install --no-deps \
 --target /root/autodl-tmp/ff-berlof-deps -r requirements.berlof.txt
export PYTHONPATH=/root/autodl-tmp/ff-berlof-deps
```
然后运行本文的 metric_relay.run 命令，指定新的输出目录和run-key。仅安装一种OpenCV包的新环境可直接安装opencv-contrib-python-headless来替代基础opencv-python-headless。
