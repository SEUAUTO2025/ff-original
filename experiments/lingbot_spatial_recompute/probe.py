"""Native-grid conditional replacement of reused LingBot stage outputs on read-only frames."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "evaluation/lingbot2_target_speed"
sys.path.insert(0, str(TOOLS))
import differential
from lingbot_map2 import load_model
from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
from sparse_lift import guided_field, local_field

HEIGHT, WIDTH = 18, 32
SPECIALS = 5


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_mode(mode):
    if mode in {"native", "base", "all_tokens", "all_patch", "special", "mean_patch", "rolled_patch"}:
        return mode, 0
    name, value = mode.split("@")
    selector, dot, update = name.partition(".")
    fields = {"cell", "bilinear", "shufflebilinear", "guided", "shuffleguide", "spatial3"}
    if dot and update not in {"mean", "center", "spread", *fields}:
        raise ValueError(f"Unsupported sampled correction {update}")
    if update in fields and selector != "pgrid":
        raise ValueError("Spatial interpolation requires canonical pgrid sample locations")
    name = selector
    fraction = float(value)
    if fraction not in (.125, .25, .5):
        raise ValueError(f"Unsupported spatial fraction in {mode}")
    if re.fullmatch(r"q[0-3]", name):
        if fraction != .25:
            raise ValueError("Fixed quadrants require a quarter of the grid")
    elif re.fullmatch(r"pphase[0-3]", name):
        if fraction != .25 or dot:
            raise ValueError("Fixed 2x2 phases require one local measured patch per cell")
    elif name not in {"uniform", "change", "residual", "reslow", "pgrid", "pchange", "pcenterchange", "presidual", "preslow"} and not re.fullmatch(r"p?random[0-9]+", name):
        raise ValueError(f"Unknown selector {name}")
    return name, fraction


class ConditionalIntervention:
    """Recompute a gap exactly from this branch's own input and its unchanged native commit history."""

    def __init__(self, stream, transfer, modes):
        self.stream = stream
        self.transfer = transfer
        self.skipped = transfer.skipped
        self.begin = transfer.begin
        self.finish = transfer.finish
        self.width = WIDTH
        self.height = HEIGHT
        self.num_patches = HEIGHT * WIDTH
        self.device = stream.model.device
        self.modes = {name: parse_mode(name) for name in modes}
        self.update = {m: m.split("@")[0].partition(".")[2] or "local" for m in modes}
        self.point_cells = {}
        for den in [2, 4, 8]:
            tile_h, tile_w = 2, den//2
            self.point_cells[den] = torch.arange(HEIGHT*WIDTH, device=self.device).reshape(
                HEIGHT//tile_h, tile_h, WIDTH//tile_w, tile_w).permute(0,2,1,3).reshape(-1,den)
        self.cached_clock = -1
        self.rows = {}
        self.fixed = {}
        self.mode = "base"
        self.raw_id = -1
        yy, xx = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
        tile_ids = torch.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH)
        self.tile_patches = tile_ids.reshape(HEIGHT//2, 2, WIDTH//2, 2).permute(0, 2, 1, 3).reshape(-1, 4).to(self.device)
        ty, tx = torch.meshgrid(torch.arange(HEIGHT//2), torch.arange(WIDTH//2), indexing="ij")
        # Bit-reversal priority disperses the first quarter/eighth across the entire 2x2-cell lattice.
        uniform_rank = torch.zeros_like(ty)
        for bit in range(4):
            uniform_rank += ((ty >> bit) & 1) << (7 - 2*bit)
            uniform_rank += ((tx >> bit) & 1) << (6 - 2*bit)
        for mode, (kind, frac) in self.modes.items():
            quota = round(len(self.tile_patches) * frac)
            if kind == "pgrid":
                denom = round(1/frac)
                self.fixed[mode] = self.point_cells[denom][:, denom//2 + (denom//2-1)//2]
                continue
            if kind.startswith("pphase"):
                self.fixed[mode] = self.point_cells[4][:, int(kind[-1])]
                continue
            if kind.startswith("random"):
                g = torch.Generator().manual_seed(80317 + int(kind[6:]))
                tiles = torch.randperm(len(self.tile_patches), generator=g)[:quota]
            elif kind == "uniform":
                tiles = torch.argsort(uniform_rank.flatten(), stable=True)[:quota]
            elif re.fullmatch(r"q[0-3]", kind):
                q = int(kind[1:])
                mask = ((yy >= HEIGHT//2) == bool(q//2)) & ((xx >= WIDTH//2) == bool(q%2))
                self.fixed[mode] = tile_ids[mask].to(self.device)
                continue
            else:
                continue
            self.fixed[mode] = self.tile_patches[tiles.to(self.device)].flatten()

    def coords(self):
        clock = self.stream._count
        if self.cached_clock != clock:
            agg = self.stream.model._native.aggregator
            patch_pos = agg.position_getter(1, HEIGHT, WIDTH, device=self.device) + 1
            self.spatial = torch.cat((patch_pos.new_zeros(1, SPECIALS, 2), patch_pos), dim=1)
            self.temporal = agg.rope3d(1, HEIGHT, WIDTH, SPECIALS, device=self.device,
                                       f_start=clock, f_end=clock+1)
            self.cached_clock = clock
        return self.spatial, self.temporal

    def exact(self, first, x):
        stream = self.stream
        agg = stream.model._native.aggregator
        compiled = stream.model._compiled
        spatial, temporal = self.coords()
        n = x.shape[-2]
        if n != HEIGHT * WIDTH + SPECIALS or stream._paged is None or stream.local:
            raise RuntimeError("Only the original 512x288 native dense GPU cache is supported")
        for i in range(first, self.transfer.starts[first] + 1):
            block = agg.global_blocks[i]
            local = agg.frame_blocks[i](x.reshape(1, n, -1), pos=spatial).reshape(1, 1, n, -1)
            if compiled is None:
                packed, q, k, v = prepare_global(block, local, temporal)
            else:
                packed, q, k, v = compiled[i][0](local, temporal)
            slot = stream.slot[i]
            stream._paged.write_packed(slot, k, v)
            attn = stream._paged.run(slot, q[0].transpose(0, 1).to(stream._paged.dtype))
            packed = finish_global(block, packed, attn) if compiled is None else compiled[i][1](packed, attn)
            x = unpack_tokens(packed, 1, n, SPECIALS)
        return x

    def predict(self, layer, x):
        if layer not in self.transfer.starts:
            return x
        approx = self.transfer.predict(layer, x)
        kind, frac = self.modes[self.mode]
        if kind == "base":
            return approx
        teacher = self.exact(layer, x)
        if kind == "all_tokens":
            return teacher
        if kind == "all_patch":
            return torch.cat((approx[:, :, :SPECIALS], teacher[:, :, SPECIALS:]), dim=2)
        if kind == "special":
            return torch.cat((teacher[:, :, :SPECIALS], approx[:, :, SPECIALS:]), dim=2)
        if kind in {"mean_patch", "rolled_patch"}:
            diff = teacher[..., SPECIALS:, :].float() - approx[..., SPECIALS:, :].float()
            if kind == "mean_patch":
                correction = diff.mean(dim=2, keepdim=True)
            else:
                field = diff.reshape(1, 1, HEIGHT, WIDTH, -1)
                correction = field.roll((HEIGHT//2, WIDTH//2), (2, 3)).reshape_as(diff)
            patches = (approx[..., SPECIALS:, :].float() + correction).to(approx.dtype)
            return torch.cat((approx[..., :SPECIALS, :], patches), dim=2)
        if self.mode in self.fixed:
            rows = self.fixed[self.mode]
        elif kind.startswith("prandom"):
            denom = round(1/frac)
            cells = self.point_cells[denom]
            gen = torch.Generator(device=self.device).manual_seed(
                80317 + int(kind[7:]) * 100003 + self.raw_id * 37 + layer)
            offsets = torch.randint(denom, (len(cells),), generator=gen, device=self.device)
            rows = cells.gather(1, offsets[:, None]).flatten()
        else:
            if kind in {"pchange", "pcenterchange"}:
                anchor = self.transfer.anchors[layer][0]
                delta = x[..., SPECIALS:, ::16].float() - anchor[..., SPECIALS:, ::4]
                if kind == "pcenterchange":
                    delta = delta - delta.mean(dim=-2, keepdim=True)
            elif kind == "change":
                anchor = self.transfer.anchors[layer][0]
                delta = x[..., SPECIALS:, ::4].float() - anchor[..., SPECIALS:, :]
            else:
                delta = teacher[..., SPECIALS:, :].float() - approx[..., SPECIALS:, :].float()
            patch_score = delta.square().mean(dim=-1).reshape(-1)
            if kind.startswith("p"):
                cells = self.point_cells[round(1/frac)]
                scores = patch_score[cells]
                chosen = scores.argmin(1) if kind == "preslow" else scores.argmax(1)
                rows = cells.gather(1, chosen[:, None]).flatten()
            else:
                tile_score = patch_score[self.tile_patches].mean(dim=-1)
                cells = torch.topk(tile_score, round(len(tile_score)*frac), largest=kind != "reslow").indices
                rows = self.tile_patches[cells].flatten()
        self.rows[layer] = rows
        return patch_update(approx, teacher, rows, self.update[self.mode], guidance=x)


def patch_update(approx, teacher, rows, form, guidance=None):
    # Look at exact features only at the chosen rows, including when broadcasting their mean.
    selected = rows + SPECIALS
    with torch.autocast(approx.device.type, enabled=False):
        base = approx.index_select(2, selected).float()
        measured = teacher.index_select(2, selected)
        if form == "local":
            return approx.clone().index_copy_(2, selected, measured)
        delta = measured.float() - base
        if form in ("cell", "bilinear", "shufflebilinear", "guided", "shuffleguide", "spatial3"):
            if form in ("guided", "shuffleguide", "spatial3"):
                correction = guided_field(delta, HEIGHT, WIDTH, guidance, rows, form)
            else:
                correction = local_field(delta, HEIGHT, WIDTH, form)
            patches = (approx[..., SPECIALS:, :].float() + correction).to(approx.dtype)
            out = torch.cat((approx[..., :SPECIALS, :], patches), dim=2)
            return out.index_copy_(2, selected, measured)
        mean = delta.mean(dim=2, keepdim=True)
        if form == "center":
            return approx.clone().index_copy_(2, selected, (base+delta-mean).to(approx.dtype))
        patches = (approx[..., SPECIALS:, :].float()+mean).to(approx.dtype)
        out = torch.cat((approx[..., :SPECIALS, :], patches), dim=2)
        if form == "spread":
            out.index_copy_(2, selected, measured)
        elif form != "mean":
            raise ValueError(form)
        return out


def collect(pred):
    pose = pred["poses_c2w"].detach().reshape(4, 4).float().cpu().numpy().copy()
    return pose


def sampled_depth(pred):
    return (pred["depth"].reshape(288, 512)[4::8,4::8].float().cpu().numpy().copy(),
            pred["intrinsics"].reshape(3, 3).float().cpu().numpy().copy(),
            pred["depth_conf"].reshape(288, 512)[4::8,4::8].float().cpu().numpy().copy())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--manifest-root", type=Path, default=ROOT / "evaluation/lingbot2_vs_abot_20261130")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--warm", type=int, default=64)
    parser.add_argument("--schedule", choices=("first", "two", "all"), default="two")
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    manifest_file = args.manifest_root/"data"/args.scene/"manifest.json"
    manifest = json.loads(manifest_file.read_text())
    modes = list(dict.fromkeys(args.modes))
    for mode in modes:
        parse_mode(mode)
    if args.start < args.warm or args.warm < 8 or args.length < 3 or args.start + args.length > len(manifest["images"]):
        raise ValueError("Invalid manifest clip bounds")
    if not modes:
        raise ValueError("No modes")
    commit_set = set(uniform_keyframe_ids(manifest["frames"], prefix=8))
    raw_ids = list(range(args.start, args.start + args.length))
    if all(r in commit_set for r in raw_ids):
        raise ValueError("No ordinary frames in this clip under native Uniform320")
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(sequence=args.scene, raw_ids=raw_ids, warmup_start=args.start-args.warm,
                  commit_ids=sorted(set(raw_ids) & commit_set), frames=args.length,
                  resolution=[512,288], schedule=args.schedule, manifest=str(manifest_file.resolve()),
                  eager=args.eager, diagnostic="Spatial teacher replacement at fixed native input resolution. Exact gap end recomputed from this arm's own gap input; exact current image + same committed state. Timings include teacher work and arm switching and are not deployable FPS.")
    for mode in modes.copy():
        p=args.output/mode/"meta.json"
        if p.is_file():
            prev=json.loads(p.read_text())
            if any(prev.get(k)!=v for k,v in config.items()) or prev.get("policy")!=mode:
                raise ValueError(f"Existing output protocol differs at {p}")
            modes.remove(mode)
    if not modes:
        print("All requested modes already complete", flush=True)
        return
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    wd = ROOT/"weight/lingbot-map-v2-base-streaming"
    model = load_model(wd/"model_weights.pt", config=wd/"config.json", compile=not args.eager, depth=True)
    if (model.width, model.height) != (512, 288):
        raise RuntimeError("Native 512x288 model required")
    differential.install(model, f"temporal_{args.schedule}_512")
    accum = {m: dict(poses=[], ids=[], depth=[], intrinsics=[], confidence=[], route_ids=[], selected=[]) for m in modes}
    start_time = time.monotonic()
    with model.create_stream(output_device="cuda") as stream:
        original = stream.stage_transfer
        tr = ConditionalIntervention(stream, original, modes)
        for r in range(args.start-args.warm, args.start+args.length):
            frame = model.prepare(manifest["images"][r]).to(model.device)
            persist = r < args.start-args.warm+8 or r in commit_set
            sample = manifest["dataset"]=="7scenes" and (r-args.start)%4==((r-args.start)//4)%4
            if persist:
                stream.stage_transfer = original
                pred = stream.online(frame, persistent=True)
            if r<args.start:
                # Read-only warmup calls do not change committed memory, camera, clock or the reuse anchors.
                continue
            if persist:
                pose = collect(pred)
                dense = sampled_depth(pred) if sample else None
            for mode in modes:
                obj = accum[mode]
                if not persist:
                    tr.mode = mode
                    tr.raw_id = r
                    tr.rows.clear()
                    stream.stage_transfer = None if mode=="native" else tr
                    before=stream._count
                    pred = stream.online(frame, persistent=False)
                    if stream._count != before:
                        raise RuntimeError("Intervention changed commit clock")
                    pose = collect(pred)
                    if sample:
                        dense = sampled_depth(pred)
                    if tr.rows:
                        obj["route_ids"].append(r)
                        obj["selected"].append(torch.stack([tr.rows[i] for i in original.starts]).to(
                            torch.int16).cpu().numpy())
                obj["poses"].append(pose)
                if sample:
                    obj["ids"].append(r)
                    for key, values in zip(("depth","intrinsics","confidence"),dense):
                        obj[key].append(values)
            if (r-args.start+1)%8==0 or r==raw_ids[-1]:
                print(f"{args.scene} {r-args.start+1}/{args.length}, {len(modes)} arms", flush=True)
                save_json(args.output/"progress.json", dict(frame=r-args.start+1, frames=args.length, modes=modes))
    if "native" in accum and "all_tokens" in accum:
        a,b=accum["native"],accum["all_tokens"]
        for key in ("poses","depth"):
            if not np.allclose(np.asarray(a[key]),np.asarray(b[key]),rtol=1e-5,atol=2e-5):
                raise RuntimeError(f"All-token restoration differs from native in {key}, max={np.max(np.abs(np.asarray(a[key])-np.asarray(b[key])))}")
    for mode, obj in accum.items():
        dest=args.output/mode
        dest.mkdir(exist_ok=True)
        poses=np.asarray(obj["poses"])
        if poses.shape!=(args.length,4,4) or not np.isfinite(poses).all():
            raise RuntimeError(f"Invalid pose output for {mode}")
        np.save(dest/"poses.npy",poses)
        if obj["ids"]:
            np.savez_compressed(dest/"depth_samples.npz", **{k:np.asarray(obj[k]) for k in ("ids","depth","intrinsics","confidence")})
        if obj["selected"]:
            np.savez_compressed(dest/"route.npz",raw_ids=obj["route_ids"],stage_start=list(original.starts),
                                patch_ids=np.stack(obj["selected"]))
        save_json(dest/"meta.json", dict(**config, policy=mode, elapsed_total_all_arms_seconds=time.monotonic()-start_time))
    print(f"Completed {len(modes)} arms and {args.length} frames at {args.output}", flush=True)


if __name__=="__main__":
    main()
