"""Audit ABot state consequences, timing repeat variance, and common warm-scale sensitivity."""

import json, numpy as np, sys
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from score_common import OUT, read, load_gt, score, open_sequence

out = OUT / "abot"
rows = []


def rpe(poses, gt, scale):
    def step(p):
        return np.linalg.inv(p[:-1]) @ p[1:]

    x = step(np.array(poses))
    g = step(np.array(gt))
    dang = np.rad2deg(
        (R.from_matrix(g[:, :3, :3]).inv() * R.from_matrix(x[:, :3, :3])).magnitude()
    )
    dt = np.linalg.norm(scale * x[:, :3, 3] - g[:, :3, 3], axis=1)
    return np.sqrt(np.mean(dang**2)), 100 * np.sqrt(np.mean(dt**2))


for d in sorted(out.iterdir()):
    if not d.is_dir() or not (d / "full.npz").exists():
        continue
    scene, st = d.name.rsplit("_", 1)
    st = int(st)
    full = read(d / "full.npz")
    ref = full
    seq = open_sequence("7scenes/" + scene)
    gt = load_gt(scene, st)
    G = seq.poses[np.r_[int(full["warm_id"]), full["ids"][full["key"].astype(bool)]]]
    wg = seq.frame(int(full["warm_id"])).depth[4::8, 4::8]
    for mode in [
        "full",
        "matching",
        "fixed",
        "guided",
        "border",
        "gated",
        "quarter_border",
        "quarter_guided",
        "burst_guided",
        "quarter_memory",
        "quarter_border_memory",
        "key4",
        "gated_border",
    ]:
        f = d / (mode + ".npz")
        if not f.exists():
            continue
        a = read(f)
        p = a["pose"]
        idx = a["key"].astype(bool)
        P = np.concatenate((a["warm_pose"][None], p[idx]))
        loc = score(f, ref, gt, scene, st)
        scale = loc["metric_scale"]
        z = a["warm_z"]
        v = (wg > 0) & (z > 0)
        own = np.median(wg[v] / z[v])
        rot, dist = rpe(P, G, scale)
        sc = loc["depth"].get("all_new", {}).get("within5cm_pct")
        o = score(f, a, gt, scene, st)["depth"].get("all_new", {}).get("within5cm_pct")
        js = sorted(d.glob(mode + ".r*.json"))
        j = [json.loads(x.read_text()) for x in js]
        allgt = rpe(p, seq.poses[a["ids"]], scale)
        rr = dict(
            scene=scene,
            mode=mode,
            scale_ratio_own_to_common=float(own / scale),
            key_to_key_gt_rotation_rpe_deg=float(rot),
            key_to_key_gt_translation_rpe_cm=float(dist),
            allframe_rot_rpe_deg=float(allgt[0]),
            allframe_trans_rpe_cm=float(allgt[1]),
            fps_reps=[k["fps"] for k in j],
            fps_mean=float(1 / np.mean([1 / k["fps"] for k in j])),
            p95_ms=float(np.mean([k["p95_ms"] for k in j])),
            tracked=int(a["tracked"].sum()),
            tiles=int(a["roi"].any((1, 2)).sum()),
            scored_writes=int((~a["tracked"].astype(bool)).sum()),
            new5cm_common=sc,
            new5cm_own=o,
        )
        if mode not in ("matching", "full"):
            b = read(d / "matching.npz")
            rr["matching_max_pose_diff"] = float(np.max(abs(p - b["pose"])))
            rr["matching_eq_tracked"] = bool(np.array_equal(a["tracked"], b["tracked"]))
        rows.append(rr)
(out / "state_and_scale.json").write_text(json.dumps(rows, indent=2))
lines = [
    "# ABot 缓存与尺度审计",
    "",
    "完整 ABot 每帧真实写入；混合模式仅完整关键帧/跟踪失败帧写入、按提交次数计位置。裁块用相同 ABot 权重，在 140×168 局部图像上真实推理，仅输出深度；其独立、单视图缓存不写入主模型。",
    "",
    "评测 3 段，每段先 16 帧再 80 帧；每段 10 个计划关键帧，加最后预热关键帧，求关键帧到关键帧的 GT 相对位姿 RMSE。平移用完整模型预热期最后一个关键帧的尺度。单位 cm。FPS 按两次正反运行的总帧数除以总耗时。",
    "",
    "|场景|策略|FPS|P95 ms|追踪数/80|裁块数/80|GT 关键帧相对旋转 °|相对平移 cm|自身预热/统一尺度|新面5cm统一/自身 %|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(
        f"|{r['scene']}|{r['mode']}|{r['fps_mean']:.2f}|{r['p95_ms']:.1f}|{r['tracked']}|{r['tiles']}|{r['key_to_key_gt_rotation_rpe_deg']:.3f}|{r['key_to_key_gt_translation_rpe_cm']:.2f}|{r['scale_ratio_own_to_common']:.3f}|{r['new5cm_common']:.2f}/{r['new5cm_own']:.2f}|"
    )
(out / "state_and_scale.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
