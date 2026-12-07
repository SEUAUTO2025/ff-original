"""Matched RGB paths and camera geometry for LingBot's cover resize and center crop.

For *diagnostics only*: depth and C2W are metric dataset estimates, not deployment inputs.
Pixel coordinates name integer OpenCV pixel centers; zero depth is missing. 7Scenes
RGB-D registration uses the experiment's ABot/SimpleRecon calibration (common Kinect
calibration, not individually measured per sequence); poses provided by KinectFusion
refer to the *depth* camera and are converted to the matching RGB camera here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_ROOTS = (ROOT / "evaluation/lingbot2_vs_abot_20261130/data",
                  ROOT / "outputs/lingbot2_internal_compute/inputs/data")
T_RGB_FROM_DEPTH = np.array([
    [.9999651801256764, .0026765126468950343, -.00790410123130009, -.025558943178152542],
    [-.00274093112813167, .9999630280302759, -.008150452077801329, .00010109636268061706],
    [.007881994213044533, .008171832877189063, .9999355455801403, .002031832172948704],
    [0., 0., 0., 1.]])
K_7SCENES_RGB = np.array([[525., 0., 320.], [0., 525., 240.], [0., 0., 1.]])


def cover_transform(source_hw: tuple[int,int], hw=(288,512)) -> np.ndarray:
    """Maps native RGB (u,v,1) centers to actual LingBot network canvas centers."""
    h0, w0 = source_hw
    h, w = hw
    scale = max(w/w0, h/h0)
    wr, hr = round(w0*scale), round(h0*scale)
    sx, sy = wr/w0, hr/h0
    left, top = (wr-w)//2, (hr-h)//2
    return np.array([[sx,0,(sx-1)/2-left], [0,sy,(sy-1)/2-top], [0,0,1.]])


@lru_cache(maxsize=8)
def _raw_samples(source_hw, hw):
    # Inverse RGB resize/crop pixel centers; nearest measured range, do not
    # average across depth boundaries or interpolate through missing returns.
    A = cover_transform(source_hw, hw)
    yy, xx = np.indices(hw)
    u = np.rint((xx - A[0,2])/A[0,0]).astype(int)
    v = np.rint((yy - A[1,2])/A[1,1]).astype(int)
    return v.clip(0,source_hw[0]-1), u.clip(0,source_hw[1]-1)


@lru_cache(maxsize=1)
def _rotated_depth_rays():
    yy, xx = np.indices((480,640))
    rays = np.stack(((xx+.5-320)/585, (yy+.5-240)/585, np.ones_like(xx)), axis=-1)
    return np.einsum("...j,ij->...i", rays, T_RGB_FROM_DEPTH[:3,:3])


def registered_native_depth(raw_path):
    """Unproject Kinect depth, apply extrinsic, project onto RGB and z-buffer."""
    with Image.open(raw_path) as image:
        mm = np.asarray(image)
    if mm.shape != (480,640):
        raise ValueError(f"Unexpected Kinect depth shape {mm.shape}: {raw_path}")
    valid = (mm > 0) & (mm != 65535)
    points = _rotated_depth_rays()[valid]*(mm[valid,None]/1000.) + T_RGB_FROM_DEPTH[:3,3]
    z = points[:,2]
    uv = np.rint(points[:,:2]/z[:,None]*525 + [320,240]).astype(int)
    valid = (z > 0) & (uv[:,0] >= 0) & (uv[:,0] < 640) & (uv[:,1] >= 0) & (uv[:,1] < 480)
    out = np.full(640*480, np.inf, dtype=np.float64)
    np.minimum.at(out, uv[valid,1]*640 + uv[valid,0], z[valid])
    out[~np.isfinite(out)] = 0
    out = np.floor(out*1000)/1000
    out[(out < .001) | (out > 10)] = 0
    return out.reshape(480,640).astype(np.float32)


@dataclass(frozen=True)
class FrameGeometry:
    image_path: Path
    c2w: np.ndarray
    K: np.ndarray
    depth: np.ndarray | None


@dataclass(frozen=True)
class GeometrySequence:
    name: str
    images: tuple[Path, ...]
    poses: np.ndarray
    K_native: np.ndarray
    source_hw: tuple[int, int]
    nominal_length: int

    def frame(self, i: int, hw=(288,512)) -> FrameGeometry:
        if not 0 <= i < len(self.images):
            raise IndexError(f"frame {i} is not staged in {self.name}: 0..{len(self.images)-1}")
        path = self.images[i]
        h, w = map(int,hw)
        if h <= 0 or w <= 0:
            raise ValueError(f"invalid target geometry {hw}")
        shape = (h,w)
        depth = None
        if self.name.startswith("7scenes/"):
            raw_path = path.with_name(path.name.replace(".color.png", ".depth.png"))
            native = registered_native_depth(raw_path)
            v,u = _raw_samples(self.source_hw,shape)
            depth = native[v,u]
        return FrameGeometry(path,self.poses[i],cover_transform(self.source_hw,shape)@self.K_native,depth)


@lru_cache(maxsize=32)
def open_sequence(name: str) -> GeometrySequence:
    """Accept frozen manifest IDs, e.g. '7scenes/office', '7scenes/chess_seq-03', 'kitti/09'."""
    dataset, scene = name.split("/")
    if dataset not in ("7scenes", "kitti"):
        raise ValueError(f"Unsupported dataset: {name}")
    sources = [p/name/"manifest.json" for p in MANIFEST_ROOTS]
    manifest = next((p for p in sources if p.is_file()),None)
    if manifest is None:
        raise FileNotFoundError(str(sources))
    d = json.loads(manifest.read_text())
    images = tuple(map(Path,d["images"]))
    poses = np.load(d["gt"],allow_pickle=False)
    if len(images) != len(poses) or poses.shape[1:] != (4,4) or not np.isfinite(poses).all():
        raise ValueError(f"Unmatched C2W/images: {name}")
    # Manifests for external official 7Scenes traversals stage only first 320.
    for i,p in enumerate(images):
        expected = f"frame-{i:06d}.color.png" if dataset == "7scenes" else f"{i:06d}.png"
        if p.name != expected:
            raise ValueError(f"Unexpected frame id in manifest {name} at {i}: {p}")
    with Image.open(images[0]) as im:
        w,h = im.size
    if dataset == "7scenes":
        if (h,w) != (480,640):
            raise ValueError(f"Unexpected RGB size for 7Scenes: {(h,w)}")
        K = K_7SCENES_RGB.copy()
        poses = poses @ np.linalg.inv(T_RGB_FROM_DEPTH)
    else:
        # KITTI odometry GT is rectified grayscale camera 0.  Inputs are
        # rectified color image_2; P2 maps camera-0 points into RGB image_2.
        calib = images[0].parent.parent/"calib.txt"
        line = next(v for v in calib.read_text().splitlines() if v.startswith("P2:"))
        P = np.fromstring(line.partition(":")[2],sep=" ").reshape(3,4)
        K = P[:,:3].copy()
        T_2_from_0 = np.eye(4)
        T_2_from_0[:3,3] = np.linalg.solve(K,P[:,3])
        poses = poses @ np.linalg.inv(T_2_from_0)
    return GeometrySequence(name,images,poses,K,(h,w),int(d["frames"]))
