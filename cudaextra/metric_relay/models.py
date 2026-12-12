"""Native single-image depth APIs. Dataset calibration is used for all geometry."""
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import numpy as np
import torch


@dataclass
class Frame:
    rgb: np.ndarray
    K: np.ndarray
    tensor: object = None


class DepthProvider:
    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device

    def prepare(self, rgb, K):
        return Frame(rgb, np.array(K, dtype=np.float64, copy=True))

    @property
    def parameter_count(self):
        return self.source_parameter_count


class DepthPro2(DepthProvider):
    def __init__(self, config, device='cuda'):
        super().__init__(config, device)
        from depth_pro_2 import create_model_and_transforms
        from depth_pro_2.model import PRESETS
        # Calibrated focal length is supplied at every anchor: no FOV network needed.
        preset = replace(PRESETS[config.get('preset', 'depthpro2-l')], checkpoint_uri=config['checkpoint'], fov_checkpoint_uri=None)
        self.model, self.transform = create_model_and_transforms(preset, device=device, precision=torch.bfloat16)
        self.source_parameter_count = sum(t.numel() for t in self.model.parameters())
        self.quantization = None
        options = config.get('quantization') or {}
        if options.get('package_path'):
            from tools.export_decoders import load_decoder
            self.quantization = load_decoder(self.model, options['package_path'])
            if options.get('graph'):
                from .decoder_graph import capture_decoder
                self.quantization['graph'] = capture_decoder(self.model)
        elif options:
            from .quant_depth import apply_depth
            self.quantization = apply_depth(self.model, **options)
        from .optimisation import optimise_dp2
        optimise_dp2(self.model, config.get('optimisation', {}))

    @torch.inference_mode()
    def predict(self, frame):
        # Native infer pads bottom/right to multiples of 32 internally and unpads
        # its output. Tracking and calibrated K remain on the original image grid.
        prediction = self.model.infer(self.transform(frame.rgb), f_px=float(frame.K[0, 0]))
        depth = prediction['depth'].float()
        return depth, torch.isfinite(depth) & (depth > 0)


def load_provider(config, device='cuda'):
    for path in reversed(config.get('python_paths', [])):
        sys.path.insert(0, str(Path(path).resolve()))
    if config['kind'] != 'depthpro2':
        raise ValueError('Expected a Depth Pro 2 preset')
    return DepthPro2(config, device)
