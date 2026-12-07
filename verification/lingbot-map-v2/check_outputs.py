import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
assert manifest["status"] == "complete", manifest.get("error")
indices, poses = [], []
depth_min, depth_max = float("inf"), float("-inf")
for name in manifest["completed_outputs"]:
    with np.load(root / name) as data:
        for key in ("poses_c2w", "intrinsics", "depth", "depth_conf"):
            assert np.isfinite(data[key]).all(), (name, key)
        count = len(data["raw_indices"])
        assert data["poses_c2w"].shape == (count, 4, 4)
        assert data["intrinsics"].shape == (count, 3, 3)
        assert data["depth"].shape == (count, 288, 512, 1)
        assert data["depth_conf"].shape == (count, 288, 512)
        assert (data["depth"] > 0).all(), name
        indices.extend(data["raw_indices"].tolist())
        poses.append(data["poses_c2w"].copy())
        depth_min = min(depth_min, float(data["depth"].min()))
        depth_max = max(depth_max, float(data["depth"].max()))
assert indices == list(range(manifest["input_count"]))
poses = np.concatenate(poses)
rotation = poses[:, :3, :3]
orthogonal_error = float(np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))))
assert orthogonal_error < 1e-3, orthogonal_error
assert np.allclose(np.linalg.det(rotation), 1, atol=1e-3)
assert np.allclose(poses[:, 3], [0, 0, 0, 1])
result = {
    "status": "passed",
    "frames": len(indices),
    "output_groups": len(manifest["completed_outputs"]),
    "all_outputs_finite": True,
    "depth_range_arbitrary_scale": [depth_min, depth_max],
    "max_rotation_orthogonality_error": orthogonal_error,
    "compile": manifest["compile"],
    "checkpoint_sha256": manifest["checkpoint_sha256"],
}
(root / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
