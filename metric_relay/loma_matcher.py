"""LoMa-B matching at exact existing track coordinates (no nearest-point reassignment)."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class LoMaMatcher:
    def __init__(self):
        from loma import LoMa, LoMaB
        self.model = LoMa(LoMaB()).eval()
        self.device = next(self.model.parameters()).device

    def _image(self, rgb, size):
        image = np.array(Image.fromarray(rgb).resize(size), copy=True)
        return torch.from_numpy(image).permute(2, 0, 1)[None].to(self.device).float() / 255.

    @torch.inference_mode()
    def prepare(self, rgb):
        # Same resizing as upstream path API: DaD longest side 1024/multiple8;
        # DeDoDe-G 784x784 (patch14). Normalized coordinates link both grids.
        h, w = rgb.shape[:2]
        scale = 1024 / max(h, w)
        image = self._image(rgb, (int(scale*w)//8*8, int(scale*h)//8*8))
        points = self.model._detector.detect({'image': image}, num_keypoints=2048)['keypoints']
        grid = self.model._descriptor(self._image(rgb, (784, 784))).float()
        descriptions = self._sample(grid, points)
        return dict(shape=(h, w), points=points, grid=grid, descriptions=descriptions)

    @staticmethod
    def _sample(grid, points):
        return F.grid_sample(grid, points[:, None], mode='bilinear', align_corners=False)[:, :, 0].mT

    @torch.inference_mode()
    def track(self, previous, current, uv):
        from loma.loma import filter_matches, to_pixel_coords
        if len(uv) == 0:
            return np.empty((0, 2), np.float32), np.zeros(0, bool)
        h, w = previous['shape']
        points = torch.as_tensor(uv, device=self.device, dtype=torch.float32)[None]
        points = 2 * points / points.new_tensor([w, h]) - 1
        descriptions = self._sample(previous['grid'], points)
        scores = self.model(points, current['points'], descriptions, current['descriptions'])['scores']
        matches, *_ = filter_matches(scores, self.model.cfg.filter_threshold)
        ids = matches[0]
        valid = ids >= 0
        result = np.zeros_like(uv, dtype=np.float32)
        h, w = current['shape']
        result[valid.cpu().numpy()] = to_pixel_coords(current['points'][0][ids[valid]], h, w).cpu().numpy()
        ok = valid.cpu().numpy() & np.isfinite(result).all(1)
        ok &= (result[:, 0] > 1) & (result[:, 0] < w-2) & (result[:, 1] > 1) & (result[:, 1] < h-2)
        return result, ok
