"""Full four-single factorial intervention on exactly the same shallow-visible baseline."""

import gc, json
from pathlib import Path
import numpy as np, torch, cv2
from probe import (
    ROOT,
    OUT as ORIGINAL,
    L,
    M,
    D,
    FULL,
    masked,
    Regional,
    Stream,
    decode,
    load_model,
    get_inputs,
    DATA,
    gpu_only,
    uniform_keyframe_ids,
)

OUT = ORIGINAL / "factorial"
CONDITIONS = {
    "ref": (FULL, FULL),
    "neither": (L, L),
    "A_M": (L | M, L),
    "A_D": (L | D, L),
    "B_M": (L, L | M),
    "B_D": (L, L | D),
    "coherent_A": (FULL, L),
    "coherent_B": (L, FULL),
    "split_AB": (L | M, L | D),
    "split_BA": (L | D, L | M),
}


@torch.inference_mode()
def survey(model, seq):
    dest = OUT / (seq.replace("/", "-") + ".npz")
    if dest.exists():
        return
    frozen = json.loads((ORIGINAL / (seq.replace("/", "-") + ".json")).read_text())
    cases = {}
    for q in frozen:
        a, b, h = q["first"], q["second"], q["horizon"]
        cases.setdefault(b + h, []).append((a, b, h))
    mf = json.loads((DATA / seq / "manifest.json").read_text())
    commits = set(uniform_keyframe_ids(mf["frames"], prefix=8))
    fields = []
    P = []
    Z = []
    memory = {}
    s = Regional(model, "matching")
    model._stream = s
    try:
        for t in range(max(cases) + 1):
            if t not in commits and t not in cases:
                continue
            frame = model.prepare(mf["images"][t]).to(model.device)
            s.rid = t
            for a, b, h in cases.get(t, []):
                first, second = memory[a], memory[b]
                pool = s._paged
                assert first in dict(pool.active) and second in dict(pool.active)
                current_pose = []
                current_depth = []
                try:
                    for a_mask, b_mask in CONDITIONS.values():
                        pool.visibility[first] = a_mask
                        pool.visibility[second] = b_mask
                        p, z = decode(Stream.online(s, frame, persistent=False))
                        current_pose.append(p)
                        current_depth.append(z)
                finally:
                    pool.visibility.pop(first, None)
                    pool.visibility.pop(second, None)
                again = decode(Stream.online(s, frame, persistent=False))
                np.testing.assert_array_equal(again[0], current_pose[0])
                np.testing.assert_array_equal(again[1], current_depth[0])
                fields.append((a, b, h))
                P.append(current_pose)
                Z.append(current_depth)
            if t in commits:
                result = Stream.online(s, frame, persistent=True)
                if result is not None:
                    masked(s._paged)
                    memory[t] = s._count - 1
    finally:
        s.close()
    assert len(fields) == len(frozen) and len(set(fields)) == len(fields)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        times=np.array(fields),
        conditions=np.array(list(CONDITIONS)),
        poses=np.array(P, dtype=np.float32),
        depth=np.array(Z, dtype=np.float32),
    )
    tmp.replace(dest)
    print("FACTORIAL", seq, len(fields), "signed pose/depth saved", flush=True)


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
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
    model.warmup(get_inputs(model, "kitti/07", 10)[0]["images"][:10], output_device="cuda")
    gpu_only()
    for seq in json.loads((ORIGINAL / "precommit.json").read_text())["sequences"]:
        (OUT / "progress.json").write_text(json.dumps(dict(seq=seq)))
        survey(model, seq)
        gc.collect()
        torch.cuda.empty_cache()
        gpu_only()
    (OUT / "GPU_done").touch()


if __name__ == "__main__":
    main()
