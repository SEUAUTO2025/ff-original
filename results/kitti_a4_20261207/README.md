# KITTI：单目度量深度 + A4 LK/PnP

代码已迁移到 westb:44304 的 `/root/autodl-tmp/ff-original`。原服务器仅被读取。

- [原始源码分支](https://github.com/SEUAUTO2025/ff-original/tree/original)
- [单目度量深度分支](https://github.com/SEUAUTO2025/ff-original/tree/metric-depth-a4)
- [科研看板：传统方法](http://127.0.0.1:62303/#session/traditional-metric-depth-a4-kitti-20261207)

## 实验口径

KITTI 00–10，image_2，全帧，stride 1。每条序列分别做 Sim(3) 对齐，再计算 ATE RMSE（米）、相邻帧平移 RPE RMSE（米）和旋转 RPE RMSE（度）。使用 P2 标定内参，评分时将 camera 0 真值换算到 camera 2。真值不进入推理。

第一帧预测深度、位姿设为单位矩阵。每到锚龄 4，或存活匹配低于 50%，或旧锚点 PnP 失败时，预测当前帧深度，并用“当前帧三维点→前一帧二维观测”的反向 PnP 接上位姿。其余帧对固定锚点三维地标做 LK 二维接力和 PnP；深度从锚点重投影，有效掩码保留孔洞。

模型使用官方原生预处理：Depth Pro 2-L 原图推理及内部补边；MoGe-2/3 自适应 patch 网格、输出恢复原图；DA3Metric-Large 使用长边 504、patch14，KITTI 实际为 504×154，内参随图像一起缩放。

## 四模型可比汇总

以下仅在四个模型**共同完整成功**的序列上取等权平均，避免不同模型各自挑成功序列后直接比较。它不是完整 KITTI 00–10 的平均。完整逐序列值见 CSV 和看板。

共同序列：00, 03, 04, 05, 06, 07, 08, 09, 10。

| 模型 | 完整成功 / 11 | 参数量 | ATE ↓ (m) | 平移 RPE ↓ (m) | 旋转 RPE ↓ (°) |
|---|---:|---:|---:|---:|---:|
| Depth Pro 2-L | 9/11 | 333.958M | 10.705545 | 0.122378 | 0.106867 |
| MoGe-2 ViT-L | 9/11 | 326.209M | 11.220759 | 0.113417 | 0.102539 |
| MoGe-3 ViT-L | 9/11 | 370.284M | 11.059718 | 0.113900 | 0.101607 |
| DA3Metric-Large | 9/11 | 334.171M | 13.923835 | 0.141472 | 0.141560 |

## 跟踪失败

新深度只提供当前帧的三维形状；仍需足够可靠、分布足够广的跨帧匹配才能把它接到已有轨迹上。失败项不补静止位姿，也不将其短轨迹当成完整序列评分。

| 模型 | 序列 | 已输出帧 / 总帧 | 原因 |
|---|---|---:|---|
| Depth Pro 2-L | 01 | 206/1101 | frame 206: fresh-depth reverse PnP failed (270 matches); no fabricated pose |
| Depth Pro 2-L | 02 | 276/4661 | frame 276: fresh-depth reverse PnP failed (251 matches); no fabricated pose |
| MoGe-2 ViT-L | 01 | 207/1101 | frame 207: fresh-depth reverse PnP failed (255 matches); no fabricated pose |
| MoGe-2 ViT-L | 02 | 276/4661 | frame 276: fresh-depth reverse PnP failed (251 matches); no fabricated pose |
| MoGe-3 ViT-L | 01 | 201/1101 | frame 201: fresh-depth reverse PnP failed (426 matches); no fabricated pose |
| MoGe-3 ViT-L | 02 | 276/4661 | frame 276: fresh-depth reverse PnP failed (251 matches); no fabricated pose |
| DA3Metric-Large | 01 | 1063/1101 | frame 1063: fresh-depth reverse PnP failed (58 matches); no fabricated pose |
| DA3Metric-Large | 02 | 264/4661 | frame 264: fresh-depth reverse PnP failed (430 matches); no fabricated pose |

## 验证与复现

四个模型分别经过 KITTI 04 前 24 帧真实短测，再执行 00–10 完整序列评测尝试。全部 36 条完整轨迹用原仓库 pose_score 复核，最大指标差小于 1.8e-15。开发检查覆盖已知变换的正反向 PnP、多种输入尺寸、逐帧内参变化、GPU 深度投影以及 DA3 原生预处理的内参缩放。看板独立状态机、真实 SSH 刷新、静态图、交互图数值提示、缩放和平移均已检查。

配置和固定上游版本见分支内 `configs/metric_depth_a4_kitti.json`，运行方法见 `METRIC_DEPTH_A4.md`。各模型原始轨迹、逐帧路由、评分及失败记录位于服务器 `/root/autodl-tmp/ff-original-runs/<model>/`。

模型比较包含各自原生输入分辨率的影响：DA3 的 LK/PnP 在 504×154 网格上运行，其余模型在原图网格上运行。Sim(3) 会校正尺度，因此这些数值不能证明未对齐的绝对尺度准确。本轮测试未进行速度排名。
