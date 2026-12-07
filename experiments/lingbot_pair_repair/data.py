"""Prepare indoor ROI pairs with sensor supervision and archived streaming-model anchor depths.

Training and validation use four named rooms; no test-room images are opened.
All depth fields and pose translations use metres. The model can renormalize
both by the same observed context scale. Run with --prepare to materialize.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/lingbot_pair_repair/data"
REFERENCE = ROOT / "evaluation/lingbot2_vs_abot_20261130/results/7scenes"
sys.path.insert(0, str(ROOT / "experiments/lingbot_motion_pilot"))
from data_geometry import open_sequence

H, W = 288, 512
HH, WW = 128, 192
UY, UX = np.mgrid[:H, :W].astype(np.float32)
SPLITS = {"heads": "train", "office": "train", "redkitchen": "train", "stairs": "val"}


def load_rgb(path):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_AREA)[48:336]


def anchor_depth(folder, anchor):
    # The export stores nearest samples selected by sample_local from the
    # original 288x512 grid. Recover integer model pixels AND predicted K.
    with np.load(folder / "dense" / f"{anchor:06}.npz") as d:
        pts = d["local_points"].reshape(88, 158, 3)
        u = np.rint((d["x"].reshape(88, 158) + .5)*.8 - .5)
        v = np.rint((d["y"].reshape(88, 158) + .5)*.8 - .5 - 48)
    z = pts[:, :, 2]
    fx, cx = np.polyfit((pts[:, :, 0]/z).ravel(), u.ravel(), 1)
    fy, cy = np.polyfit((pts[:, :, 1]/z).ravel(), v.ravel(), 1)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
    if not (150 < fx < 1500 and 150 < fy < 1500):
        raise ValueError(f"invalid predicted intrinsics at {folder}/{anchor}: {k}")
    xx = np.interp(UX[0], u[0], np.arange(z.shape[1])).astype(np.float32)
    yy = np.interp(UY[:,0], v[:,0], np.arange(z.shape[0])).astype(np.float32)
    gx, gy = np.meshgrid(xx, yy)
    up = cv2.remap(z, gx, gy, interpolation=cv2.INTER_NEAREST)
    # Exclude thin unmeasured border rather than extending it as valid memory.
    valid = (UX >= u.min()) & (UX <= u.max()) & (UY >= v.min()) & (UY <= v.max())
    return up, k, valid


def project_context(anchor_z, valid, k, cur_from_key):
    z = anchor_z[valid]
    points = np.stack(((UX[valid]-k[0,2])*z/k[0,0],
                       (UY[valid]-k[1,2])*z/k[1,1], z), axis=-1)
    p = points @ cur_from_key[:3, :3].T + cur_from_key[:3, 3]
    z = p[:, 2]
    uv = (p[:, :2]/z[:, None])*k.diagonal()[:2] + k[:2, 2]
    base = np.floor(uv).astype(int)
    buf = np.full(H*W, np.inf, np.float32)
    # Native tracker splats a depth to its four neighboring pixels at weight > .02.
    for dx, dy in ((0,0), (1,0), (0,1), (1,1)):
        x, y = base[:, 0] + dx, base[:, 1] + dy
        weight = (1 - abs(x - uv[:, 0]))*(1 - abs(y - uv[:, 1]))
        ok = (z > 0) & (weight > .02) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        np.minimum.at(buf, y[ok]*W + x[ok], z[ok])
    return buf.reshape(H, W)


def select_roi(supported):
    integral = cv2.integral((~supported).astype("uint8"))
    sums = (integral[HH::32, WW::32] - integral[HH::32, :W-WW+1:32]
            - integral[:H-HH+1:32, WW::32] + integral[:H-HH+1:32, :W-WW+1:32])
    return np.array(np.unravel_index(sums.argmax(), sums.shape))*32


def prepare_room(room):
    cv2.setNumThreads(1)
    split = SPLITS[room]
    scene = open_sequence("7scenes/" + room)
    folder = REFERENCE / room / "lingbot2"
    poses = np.load(folder / "poses_raw.npy", allow_pickle=False)
    warm_z, _, valid = anchor_depth(folder, 10)
    sensor = scene.frame(10).depth
    warm = valid & (sensor > 0) & (warm_z > 0)
    unit = float(np.median(sensor[warm]/warm_z[warm]))
    path = DATA / split
    path.mkdir(exist_ok=True, parents=True)
    anchors = np.arange(20, len(scene.images)-8, 5)
    count = 150 if split == "train" else 52
    rng = np.random.default_rng(91717 + sorted(SPLITS).index(room))
    chosen = np.sort(rng.choice(anchors, count, replace=False))
    records = []
    for anchor in chosen:
        cur = int(anchor) + int(rng.integers(2,8))
        prev = cur-1
        outfile = path / f"{room}_{cur:04}_{int(anchor):04}.npz"
        z, k, valid = anchor_depth(folder, int(anchor))
        z *= unit
        rel = np.linalg.solve(poses[cur], poses[anchor])
        rel[:3,3] *= unit
        prior = project_context(z, valid, k, rel)
        support = np.isfinite(prior)
        if split == "train" and rng.random() < .35:
            # Random missing patches supplement disocclusions produced by the warp.
            hh, ww = rng.integers(15,60), rng.integers(25,100)
            py, px = rng.integers(H-hh+1), rng.integers(W-ww+1)
            support[py:py+hh,px:px+ww] = False
        prior[~support] = 0
        for size in (3,9):
            neighbor = cv2.dilate(prior, np.ones((size,size), np.uint8))
            prior = np.where(prior > 0, prior, neighbor)
        prior = np.where(prior > 0, prior, z)
        # For this emulated tracker K from the anchor is shared by query and source.
        prev_from_cur = np.linalg.solve(poses[prev], poses[cur])
        prev_from_cur[:3, 3] *= unit
        gt = scene.frame(cur).depth
        roi = select_roi(support)
        y, x = roi
        tmp = outfile.with_suffix(".tmp.npz")
        np.savez(tmp, rgb=load_rgb(scene.images[cur]), prev_rgb=load_rgb(scene.images[prev]),
                 prior=prior.astype("float16"), support=np.packbits(support, axis=None),
                 K=k, prev_from_cur=prev_from_cur.astype("float32"),
                 gt=gt.astype("float16"), origin=roi.astype("int32"))
        tmp.replace(outfile)
        records.append(dict(room=room, anchor=int(anchor), previous=prev, current=cur,
                            file=str(outfile.relative_to(DATA)), roi=[int(y),int(x)],
                            unsupported_fraction=float((~support[y:y+HH,x:x+WW]).mean())))
    print(f"{room}: {split}, {len(records)} paired examples, prefix depth scale {unit:.4f}",flush=True)
    return dict(room=room, split=split, metric_scale=unit, records=records)


class PairTrainingDataset:
    def __init__(self, split="train", root=DATA):
        if split not in {"train", "val"}:
            raise ValueError(split)
        root = Path(root)
        entries = json.loads((root / "manifest.json").read_text())["rooms"]
        self.files = [root/r["file"] for t in entries if t["split"] == split for r in t["records"]]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch
        with np.load(self.files[i], allow_pickle=False) as d:
            rgb = torch.from_numpy(d["rgb"].transpose(2,0,1).copy()).float()/255
            prev = torch.from_numpy(d["prev_rgb"].transpose(2,0,1).copy()).float()/255
            prior = torch.from_numpy(d["prior"].astype("float32"))[None]
            mask = torch.from_numpy(np.unpackbits(d["support"],count=H*W).reshape(1,H,W).copy()).bool()
            k = torch.from_numpy(d["K"])
            transform = torch.from_numpy(d["prev_from_cur"])
            gt = torch.from_numpy(d["gt"].astype("float32"))[None]
            roi = torch.from_numpy(d["origin"]).long()
        y,x = roi.tolist()
        return dict(rgb=rgb, prev_rgb=prev, previous_rgb=prev, prior=prior, depth=prior,
                    support=mask, K=k, prev_K=k, K_prev=k, prev_from_cur=transform,
                    gt=gt, target=gt[:,y:y+HH,x:x+WW], origin=roi, roi=roi,
                    scale=prior[mask].median())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true",required=True)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(prepare_room,SPLITS))
    info=dict(description="Room-disjoint pilot. Native depth and camera trajectories from existing LingBot Uniform320 archive. Pseudo-anchor 2–7 frames in the past, sampled from 5-frame exports. Border-stripped nearest-upsampled depth projects through predicted native poses, with native-style four-tap z-buffer. Additional random cutouts on 35% of training examples. Prior and relative translation in metres after single training-room calibration on frame 10. Sensor depth registered to RGB using shared calibration. No target depth or future samples choose ROIs or create priors. Val data solely from stairs; no test rooms opened.",rooms=rows)
    out=DATA/"manifest.json"
    temp=out.with_suffix(".tmp")
    temp.write_text(json.dumps(info,indent=2)+"\n")
    temp.replace(out)

if __name__ == "__main__":
    main()
