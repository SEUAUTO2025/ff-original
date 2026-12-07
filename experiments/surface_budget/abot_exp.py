"""ABot: full state on scheduled keys/fallbacks only, actual standalone ROI point decode on reads."""

import ast, sys, time, json, gc
from pathlib import Path
import numpy as np, torch, cv2
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/ABot-Recon"))
sys.path.insert(0, str(ROOT / "experiments/lingbot_motion_pilot"))
from abot_recon.config import InferenceConfig
from abot_recon.model import ReleasedABotReconModel
from abot_recon.preprocessing import preprocess_image
from abot_recon.modeling.pi3.models.depth_utils import depth_from_log_z
from data_geometry import open_sequence


# Reuse exact geometry kernels from the LingBot experiment, avoiding import of its model-specific dependencies in ABot env.
def grab(file, name):
    p = ROOT / "evaluation/lingbot2_target_speed" / file
    node = next(
        x
        for x in ast.parse(p.read_text()).body
        if isinstance(x, ast.FunctionDef) and x.name == name
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(p),
            "exec",
        ),
        globals(),
    )


grab("robust.py", "estimate")
grab("tracking.py", "splat")
grab("roi.py", "supported_pixels")
OUT = ROOT / "outputs/surface_budget/abot"
CASES = [("pumpkin_seq-07", 16), ("fire_seq-03", 144), ("chess_seq-03", 0)]
CH, CW = 140, 168


def key(j):
    return j < 8 or (j - 7) % 8 == 0


def cpu(a):
    return a.detach().float().cpu().numpy().copy()


# Physical sample positions: same RGB rays as benchmark 512x288 [4::8,4::8] mapped to width-504, crop49 ABot canvas.
v, u = np.mgrid[4:288:8, 4:512:8]
X = np.rint((u + 0.5) * 504 / 512 - 0.5).astype("int64")
Y = np.rint((v + 0.5 + 48) * 504 / 512 - 0.5 - 49).astype("int64")
A2L = np.array(
    [
        [512 / 504, 0, 0.5 * 512 / 504 - 0.5],
        [0, 512 / 504, 49.5 * 512 / 504 - 0.5 - 48],
        [0, 0, 1.0],
    ]
)


def save(p, **kw):
    t = p.with_suffix(".tmp.npz")
    np.savez_compressed(t, **kw)
    t.replace(p)


class Policy:
    def __init__(self, model, mainmgr, cropmgr):
        self.m = model
        self.mainmgr = mainmgr
        self.cropmgr = cropmgr
        self.ref = self.state = None
        self.jj = 0
        self.ordinary = 0
        self.credit = 0
        self.last_repair = None
        self.anchor = None
        self.rays = None
        self.m._paged_manager = mainmgr
        mainmgr.reset()

    def forward(self, f):
        d = self.m._forward_frame_paged(
            f, frame_idx=self.jj, ref_hidden=self.ref, camera_state=self.state
        )
        self.state = d["camera_state"]
        self.ref = d.get("ref_hidden")
        self.jj += 1
        loc = d["local_points"].reshape(280, 504, 3).float()
        z = loc[..., 2].contiguous()
        y, x = torch.meshgrid(
            torch.arange(280, device=f.device),
            torch.arange(504, device=f.device),
            indexing="ij",
        )
        self.rays = (x.flatten().float(), y.flatten().float())
        uv = loc[7::14, 7::14, :2] / z[7::14, 7::14, None]
        k = torch.eye(3, device=f.device)
        for i, axis in enumerate([x, y]):
            a = uv[..., i].reshape(-1)
            b = axis[7::14, 7::14].reshape(-1).float()
            aa = a - a.mean()
            ff = (aa * (b - b.mean())).sum() / aa.square().sum().clamp_min(1e-6)
            k[i, i] = ff
            k[i, 2] = b.mean() - ff * a.mean()
        return (
            d["camera_poses"].reshape(4, 4).float(),
            z,
            torch.sigmoid(d["conf"].reshape(280, 504).float()),
            k,
        )

    def crop(self, f, y, x):
        # Single-view cropped only: point-head forward, isolated paged state; no full model or teacher feature on ordinary frames.
        m = self.m
        crop = f[..., y : y + CH, x : x + CW].contiguous()
        m._paged_manager = self.cropmgr
        self.cropmgr.reset()
        try:
            a = ((crop - m.image_mean) / m.image_std).reshape(1, 3, CH, CW)
            v = m.encoder(a, is_training=True)
            v = v["x_norm_patchtokens"] if isinstance(v, dict) else v
            v, pos = m._decode_paged(v, H=CH, W=CW, frame_idx=0)
            h = m.point_decoder(v, xpos=pos).float()
            with torch.autocast("cuda", enabled=False):
                out = m.point_head([h[:, m.patch_start_idx :]], (CH, CW)).reshape(
                    CH, CW, -1
                )
                return depth_from_log_z(out[..., 2], m.point_z_log_max)
        finally:
            m._paged_manager = self.mainmgr

    def update(self, f, g, P, z, c, k):
        grey = g
        kc = cpu(k)
        corn = cv2.goodFeaturesToTrack(
            grey, maxCorners=600, qualityLevel=0.01, minDistance=7, blockSize=5
        )
        pts = None
        if corn is not None:
            uv = corn[:, 0]
            ix = np.rint(uv).astype(int)
            dst = cpu(z)[ix[:, 1], ix[:, 0]]
            ok = np.isfinite(dst) & (dst > 0)
            uv, dst, corn = uv[ok], dst[ok], corn[ok]
            pts = np.ascontiguousarray(
                np.stack(
                    [
                        (uv[:, 0] - kc[0, 2]) / kc[0, 0] * dst,
                        (uv[:, 1] - kc[1, 2]) / kc[1, 1] * dst,
                        dst,
                    ],
                    axis=-1,
                )
            )
        rx, ry = self.rays
        xyz = torch.stack(
            [
                (rx - k[0, 2]) / k[0, 0] * z.ravel(),
                (ry - k[1, 2]) / k[1, 1] * z.ravel(),
                z.ravel(),
            ]
        )
        self.anchor = dict(
            gray=grey,
            K=k,
            k=kc,
            corners=corn,
            xyz=pts,
            rgb=f[0, 0].float(),
            point=xyz,
            c2w=cpu(P),
            w2c=torch.linalg.inv(P),
            depth=z,
            conf=c,
        )

    def project_last_repair(self, P, k, z, c, fill):
        if self.last_repair is None:
            return torch.zeros_like(fill)
        with torch.autocast("cuda", enabled=False):
            P = P.float()
            k = k.float()
            local = (self.last_repair - P[:3, 3]) @ P[:3, :3]
            xyz = local[:, 2]
            x = (k[0, 0] * local[:, 0] / xyz + k[0, 2]).round().long()
            y = (k[1, 1] * local[:, 1] / xyz + k[1, 2]).round().long()
            good = (
                (xyz > 0)
                & xyz.isfinite()
                & (x >= 0)
                & (x < z.shape[1])
                & (y >= 0)
                & (y < z.shape[0])
            )
            buf = torch.full_like(z, torch.inf)
            buf.view(-1).scatter_reduce_(
                0,
                y[good] * z.shape[1] + x[good],
                xyz[good],
                reduce="amin",
                include_self=True,
            )
            add = (c == 0) & ~fill & buf.isfinite()
            z.copy_(torch.where(add, buf, z))
            c.masked_fill_(add, 1.0)
            return add

    def cache_repair(self, P, k, z, fill):
        with torch.autocast("cuda", enabled=False):
            P = P.float()
            k = k.float()
            yy, xx = torch.where(fill)
            d = z[yy, xx]
            cam = torch.stack(
                [(xx - k[0, 2]) * d / k[0, 0], (yy - k[1, 2]) * d / k[1, 1], d], dim=-1
            )
            self.last_repair = cam @ P[:3, :3].T + P[:3, 3]

    def one(self, f, mode, j):
        out = None
        roi = torch.zeros((280, 504), device=f.device, dtype=torch.bool)
        fill = roi.clone()
        memory = None
        rgb = f[0, 0].float()
        gray = lambda: cv2.cvtColor(
            np.ascontiguousarray(
                cpu(rgb.permute(1, 2, 0)).clip(0, 1).__mul__(255).astype("uint8")
            ),
            cv2.COLOR_RGB2GRAY,
        )
        # RGB decode/H2D preloaded, grayscale/feature computation included. No concurrent routing GT or duplicate full forward.
        g = None
        if mode != "full" and not (key(j) or (mode == "key4" and (j - 7) % 4 == 0)):
            g = gray()
            a = self.anchor
            try:
                T = estimate(a["gray"], g, a["corners"], a["xyz"], a["k"])
            except cv2.error:
                T = None
            if T is not None:
                T = torch.as_tensor(T, device=f.device, dtype=torch.float32)
                z, c, coverage = splat(
                    a["point"], a["conf"], a["K"], 280, 504, T, a["depth"]
                )
                if coverage >= 0.8:
                    P = torch.as_tensor(a["c2w"], device=f.device) @ torch.linalg.inv(T)
                    k = a["K"]
                    self.ordinary += 1
                    run_tile = mode not in ("matching", "key4")
                    if mode.startswith("quarter_"):
                        run_tile = self.ordinary % 4 == 0
                    elif mode.startswith("gate") or mode == "burst_guided":
                        if mode == "burst_guided":
                            self.credit = min(8, self.credit + 1)
                            run_tile = self.credit >= 4
                        run_tile = run_tile and bool((c <= 0).float().mean() > 0.02)
                        if run_tile and mode == "burst_guided":
                            self.credit -= 4
                    if run_tile:
                        trust = supported_pixels(a, rgb, z, c, P, self.rays)
                        if mode in ("fixed", "gated_fixed"):
                            y, x = 70, 168
                        elif mode == "border":
                            # This first, always-on control predates the matched quarterly clockwise schedule.
                            u = ((j - 8) - (j - 8) // 8) % 4
                            y, x = [
                                (0, 0),
                                (0, 504 - CW),
                                (280 - CH, 0),
                                (280 - CH, 504 - CW),
                            ][u]
                        elif mode in (
                            "gated_border",
                            "quarter_border",
                            "quarter_border_memory",
                        ):
                            u = (
                                (self.ordinary // 4 - 1)
                                if mode.startswith("quarter_border")
                                else (self.ordinary - 1)
                            )
                            y, x = [
                                (0, 0),
                                (0, 504 - CW),
                                (280 - CH, 504 - CW),
                                (280 - CH, 0),
                            ][u % 4]
                        else:
                            score = F.avg_pool2d(
                                (~trust)[None, None].float(), (CH, CW), stride=28
                            )[0, 0]
                            i = int(score.argmax())
                            y, x = divmod(i, score.shape[1])
                            y *= 28
                            x *= 28
                        rr = (slice(y, y + CH), slice(x, x + CW))
                        local = self.crop(f, y, x)
                        ok = trust[rr] & (local > 0) & local.isfinite() & (z[rr] > 0)
                        rat = (z[rr][::4, ::4] / local[::4, ::4].clamp_min(1e-7))[
                            ok[::4, ::4]
                        ]
                        sc = rat.median().clamp(0.4, 2.5) if rat.numel() >= 16 else 1.0
                        replace = (~trust[rr]) & (local > 0) & local.isfinite()
                        fill[rr] = replace
                        roi[rr] = True
                        z[rr] = torch.where(replace, local * sc, z[rr])
                        c[rr] = torch.where(replace, 1.0, c[rr])
                    if mode in ("quarter_memory", "quarter_border_memory"):
                        memory = self.project_last_repair(P, k, z, c, fill)
                        if run_tile:
                            self.cache_repair(P, k, z, fill)
                    out = P, z, c, k, True
        if out is None:
            self.last_repair = None
            P, z, c, k = self.forward(f)
            if mode != "full":
                self.update(f, gray() if g is None else g, P, z, c, k)
            out = P, z, c, k, False
        return (*out, roi, fill, memory)


def run(m, mainmgr, cropmgr, frames, mode, s, st, rep):
    d = OUT / f"{s}_{st}"
    d.mkdir(parents=True, exist_ok=True)
    result = d / f"{mode}.npz"
    log = d / f"{mode}.r{rep}.json"
    if result.exists() and log.exists():
        return
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    p = Policy(m, mainmgr, cropmgr)
    rows = []
    last = -1
    for j, frame in enumerate(frames):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            P, z, c, k, tr, roi, fill, memory = p.one(frame, mode, j)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        ids = st + j
        aid = last
        if not tr:
            last = ids
        sm = lambda v: cpu(v)[Y, X]
        if j == 15:
            warm = sm(z)
            wp = cpu(P)
        if j < 16:
            continue
        rows.append(
            dict(
                ids=ids,
                pose=cpu(P),
                z=sm(z),
                conf=sm(c),
                K=A2L @ cpu(k),
                tracked=tr,
                key=key(j),
                roi=sm(roi) > 0,
                repair=sm(fill) > 0,
                sec=dt,
                anchor_ids=aid,
            )
        )
        if mode == "key4":
            rows[-1]["native_key"] = j < 8 or (j - 7) % 4 == 0
        if mode in ("quarter_memory", "quarter_border_memory"):
            rows[-1]["memory"] = (
                sm(memory) > 0 if memory is not None else np.zeros_like(Y, dtype=bool)
            )
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    v = dict(
        fps=float(1 / data["sec"].mean()),
        p95_ms=float(np.percentile(data["sec"], 95) * 1000),
        n=len(rows),
        tracked=int(data["tracked"].sum()),
        writes=p.jj,
        shape=[CH, CW],
        state="full: native every frame; hybrids: native writes only scheduled key/fallback, indexed by commit; independent same-weights ROI point path",
    )
    if rep == 0:
        save(result, **data, warm_z=warm, warm_id=st + 15, warm_pose=wp)
    log.write_text(json.dumps(v, indent=2))
    print(s, mode, rep, v, flush=True)


@torch.inference_mode()
def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument(
        "--modes", nargs="+", default=["full", "matching", "fixed", "guided", "border"]
    )
    args = ap.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = ReleasedABotReconModel(
        InferenceConfig(
            checkpoint=ROOT / "ABot-Acceleration/weights/base/abot_recon.safetensors",
            attention_backend="paged",
            output_points=True,
            output_confidence=True,
            loop_closure=False,
            max_frames=256,
        )
    ).network.eval()
    dev = torch.device("cuda")
    model._ensure_paged_manager(H=CH, W=CW, dtype=torch.bfloat16, device=dev)
    cm = model._paged_manager
    model._ensure_paged_manager(H=280, W=504, dtype=torch.bfloat16, device=dev)
    mm = model._paged_manager
    # All three clips receive a timed pass before reverse-order repetitions.
    for rep in range(args.reps):
        for s, st in CASES:
            order = args.modes if rep == 0 else args.modes[::-1]
            if all(
                (OUT / f"{s}_{st}" / f"{mode}.r{rep}.json").exists() for mode in order
            ):
                continue
            seq = open_sequence("7scenes/" + s)
            frames = []
            for path in seq.images[st : st + 96]:
                with Image.open(path) as im:
                    frames.append(
                        preprocess_image(im)[0][None, None].to(
                            dev, dtype=torch.bfloat16
                        )
                    )
            for mode in order:
                run(model, mm, cm, frames, mode, s, st, rep)


if __name__ == "__main__":
    main()
