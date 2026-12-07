from pathlib import Path
import json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "evaluation/lingbot2_vs_abot_20261130"
sys.path.insert(0, str(EVAL))
from score import registered_depth, voxel, cloud_metrics, icp, sim3, transform

OUT = ROOT / "outputs/write_value_round1/online"


def run(scene):
    mf = json.loads((EVAL / "data" / scene / "manifest.json").read_text())
    GT = np.load(mf["gt"])
    scale = json.loads((EVAL / "results" / scene / "lingbot2/pose_alignment.json").read_text())[
        "scale"
    ]
    root = OUT / scene
    pix = np.meshgrid(np.arange(4, 512, 8), np.arange(4, 288, 8))
    u, v = pix
    x = np.rint((u + 0.5) / 0.8 - 0.5).astype(int)
    y = np.rint((v + 48 + 0.5) / 0.8 - 0.5).astype(int)
    result = {}
    cloud_gt = []
    samples = {}
    xyz = {}
    rel = {}
    for path in sorted(root.glob("*_0")):
        with np.load(path / "arrays.npz") as f:
            samples[path.name] = [f[n] for n in ("depth", "poses", "intrinsics")]
        xyz[path.name] = []
        rel[path.name] = []
    n = len(next(iter(samples.values()))[0])
    for i in range(0, n, 5):
        fn = Path(mf["images"][i])
        d = registered_depth(fn.with_name(fn.name.replace(".color.png", ".depth.png")))[y, x]
        keep = d > 0
        z = d[keep]
        g = np.stack([(x[keep] - 320) * z / 525, (y[keep] - 240) * z / 525, z], -1)
        cloud_gt.append(g @ GT[i, :3, :3].T + GT[i, :3, 3])
        for name, (ds, ps, ks) in samples.items():
            d = ds[i][keep].astype("float64")
            K = ks[i]
            P = ps[i]
            cam = np.stack(
                [(u[keep] - K[0, 2]) * d / K[0, 0], (v[keep] - K[1, 2]) * d / K[1, 1], d], -1
            )
            xyz[name].append(cam @ P[:3, :3].T + P[:3, 3])
            rel[name].append((abs(scale * d - z) / z).mean())
    gt = np.concatenate(cloud_gt)
    col = np.zeros_like(gt)
    gv, _ = voxel(gt, col)
    for name, segments in xyz.items():
        q = np.concatenate(segments)
        aligned = transform(q, *sim3(q, gt))
        pv, _ = voxel(aligned, col)
        cloud, *_ = icp(pv, gv)
        result[name] = dict(
            **cloud_metrics(cloud, gv), depth_gt_absrel_percent=100 * np.mean(rel[name])
        )
    (root / "rgbd_gt.json").write_text(
        json.dumps(
            dict(
                seq=scene,
                n_input_frames=n,
                n_sampled=len(cloud_gt),
                samples=len(gt),
                source="one every 5 frames, 8px grid, registered RGBD, Geometry Sim3+ICP",
                scores=result,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    for s in ["7scenes/chess", "7scenes/office"]:
        run(s)
