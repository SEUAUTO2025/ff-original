import gc

"""Expose one exact, equal-size spatial band only at the first reader of missing T."""

from pathlib import Path
import json, sys
import cv2, torch, numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/write_value_round1/first_reader_bands"
MAIN = ROOT / "outputs/write_value_round1/interleaved"
for candidate in [
    "experiments/prefix_writer_round1",
    "experiments/motion_writer_round1",
    "experiments/bracket_writer_round1",
]:
    sys.path.insert(0, str(ROOT / candidate))
from prefix import masked, GROUPS
from run import run_one, get_inputs, load_model, DATA, gpu_only, dump
from interleaved import InterleavedWriter


class DeadlineBand(InterleavedWriter):
    def __init__(self, s, condition):
        super().__init__(s, "first_true_all")
        self.condition = condition
        self.visible = GROUPS.get(condition, 0)
        self.limited = {}
        self.observers = []

    def remember(self, p):
        super().remember(p)
        masked(self.s._paged)

    def prep(self):
        pool = self.s._paged
        # At R+1 the same complete history becomes readable for every variant.
        for t, frame in tuple(self.limited.items()):
            if frame != self.s.rid:
                pool.visibility.pop(t, None)
                self.limited.pop(t)
        staged = list(self.future)
        old = len(self.events)
        super().prep()
        if len(self.events) == old:
            return
        for T in staged:
            t = T["t"]
            if t not in dict(pool.active):
                continue
            assert T["raw"] < self.s.rid and t < self.s._count
            pool.visibility[t] = self.visible
            self.limited[t] = self.s.rid
            self.observers.append((T["raw"], self.s.rid, self.visible.bit_count()))


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    w = ROOT / "weight/lingbot-map-v2-base-streaming"
    model = load_model(
        w / "model_weights.pt",
        config=w / "config.json",
        compile=True,
        depth=True,
        max_frames=1024,
        device="cuda",
    )
    warm = json.loads((DATA / "kitti/07/manifest.json").read_text())["images"][:10]
    model.warmup(warm, output_device="cuda")
    gpu_only()
    for seq, n in [
        ("kitti/07", 256),
        ("7scenes/redkitchen", 256),
        ("vbr/spagna_train0_processed_aligned", 512),
    ]:
        q = seq.replace("/", "-")
        dest = OUT / q
        dest.mkdir(exist_ok=True)
        src = get_inputs(model, seq, n)
        for k in ["age4", "first_true_all", "native_matched", "nospatial"]:
            for ext in [".npz", ".json"]:
                target = dest / (k + ext)
                if not target.exists():
                    target.symlink_to(MAIN / "test" / q / (k + ext))
        for condition in ["none", "shallow", "middle", "deep"]:
            fname = dest / (condition + ".json")
            ok = dest / (condition + ".verified")
            if ok.exists():
                continue
            gc.collect()
            torch.cuda.empty_cache()
            fname.unlink(missing_ok=True)
            holders = []

            def factory(s):
                w = DeadlineBand(s, condition)
                holders.append(w)
                return w

            run_one(model, seq, src, condition, dest, 2, writer_factory=factory)
            obs = holders[0].observers
            assert all(t < r and c == (0 if condition == "none" else 8) for t, r, c in obs)
            row = json.loads(fname.read_text())
            row.update(
                diagnostic_only=True,
                extra_native_snapshots=row["counts"].get("cheap", 0),
                first_reader_events=obs,
            )
            row["real_neural_forwards"] += row["counts"].get("cheap", 0)
            dump(fname, row)
            if obs:
                with (
                    np.load(dest / "nospatial.npz") as ref,
                    np.load(dest / (condition + ".npz")) as trial,
                ):
                    start = obs[0][1]
                    for k in ["poses", "depth", "K", "actions"]:
                        np.testing.assert_array_equal(ref[k][:start], trial[k][:start])
            ok.touch()
        if seq.startswith("vbr"):
            directory = MAIN / "test" / q
            baseline = json.loads((directory / "nospatial.json").read_text())
            evidence = {}
            for mode in ("first_proj", "first_static", "first_visual"):
                path = directory / (mode + ".json")
                if not path.exists():
                    continue
                r = json.loads(path.read_text())
                a = r["ate_common_m"] / baseline["ate_common_m"]
                d = r["depth_delta_pct"] / max(baseline["depth_delta_pct"], 1e-9)
                evidence[mode] = [a, d]
            events = json.loads((directory / "nospatial_events.json").read_text())["events"]
            with np.load(directory / "nospatial.npz") as z:
                actions = z["actions"]
            early = sum(
                any(k in ("refresh", "fallback") for k in actions[t + 1 : b]) for t, b in events
            )
            run_single = early >= 2 and any(
                (a <= 0.90 and d <= 1.05) or (d <= 0.90 and a <= 1.05) for a, d in evidence.values()
            )
            dump(
                OUT / "single_source_gate.json",
                dict(early_reads=early, evidence=evidence, passed=run_single),
            )
            if run_single:
                run_one(
                    model,
                    seq,
                    src,
                    "first_R_only",
                    dest,
                    2,
                    writer_factory=lambda s: InterleavedWriter(s, "first_Rgrid"),
                )
        del src
    (OUT / "GPU_done").touch()


if __name__ == "__main__":
    main()
