"""Two-frame VGGT-mu inference in metric camera coordinates."""
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image


class VGGTMuFallback:
    def __init__(self, config, device):
        for path in reversed(config.get('python_paths', [])):
            sys.path.insert(0, str(Path(path).resolve()))
        from vggtmu import VGGTMu
        self.device = device
        self.model = VGGTMu.from_pretrained(config['checkpoint']).to(device).eval()
        self.source_parameter_count = sum(t.numel() for t in self.model.parameters())
        self.quantization = None
        options = dict(config.get('quantization') or {})
        graph = options.pop('graph', False)
        if options.get('package_path'):
            from tools.export_decoders import load_decoder
            self.quantization = load_decoder(self.model, options['package_path'])
        elif options:
            from .quant_pose import apply_pose
            self.quantization = apply_pose(self.model, **options)
        self.optimisation = config.get('optimisation', {})
        from .optimisation import optimise_vggt
        optimise_vggt(self.model, self.optimisation)
        if graph:
            from .pose_graph import capture_pose
            capture_pose(self.model)
            self.quantization['graph'] = self.model.pose_graph_stats

    @torch.inference_mode()
    def prepare_inputs(self, previous_rgb, current_rgb, previous_K, current_K):
        from vggtmu import load_images, build_conditioning
        from vggtmu.io import input_transform
        pictures = [Image.fromarray(previous_rgb), Image.fromarray(current_rgb)]
        images = load_images(pictures, resolution=256).to(self.device)
        hw = tuple(images.shape[-2:])
        intrinsics = np.stack([input_transform(im.size, hw, resolution=256) @ K
                               for im, K in zip(pictures, (previous_K, current_K))])
        K = torch.as_tensor(intrinsics, dtype=torch.float32, device=self.device)[None]
        poses = torch.eye(4, device=self.device)[None, None].repeat(1, 2, 1, 1)
        cond = build_conditioning(poses, K, hw,
                                  pose_mask=torch.zeros((1, 2), dtype=torch.bool, device=self.device),
                                  fov_mask=torch.ones((1, 2), dtype=torch.bool, device=self.device))
        return images, cond

    @torch.inference_mode()
    def predict(self, previous_rgb, current_rgb, previous_K, current_K):
        """Return current-camera -> previous-camera SE(3), translation in metres."""
        images, cond = self.prepare_inputs(previous_rgb, current_rgb, previous_K, current_K)
        prediction = self.model.predict(images, cond=cond)
        extrinsics = prediction['extrinsics'][0].float().cpu().numpy()
        scale = float(prediction['scale'][0])
        if not np.isfinite(extrinsics).all() or not np.isfinite(scale) or scale <= 0:
            raise RuntimeError('VGGT-mu returned invalid metric cameras')
        E = np.tile(np.eye(4), (2, 1, 1))
        E[:, :3, :] = extrinsics
        E[:, :3, 3] *= scale
        return E[0] @ np.linalg.inv(E[1])
