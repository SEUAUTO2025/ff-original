"""Native single-image depth APIs. Dataset calibration is used for all geometry."""
from dataclasses import dataclass, replace
from pathlib import Path
import importlib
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
        return sum(p.numel() for p in self.model.parameters())


class DepthPro2(DepthProvider):
    def __init__(self, config, device='cuda'):
        super().__init__(config, device)
        from depth_pro_2 import create_model_and_transforms
        from depth_pro_2.model import PRESETS
        # Calibrated focal length is supplied at every anchor: no FOV network needed.
        preset = replace(PRESETS[config.get('preset', 'depthpro2-l')], checkpoint_uri=config['checkpoint'], fov_checkpoint_uri=None)
        self.model, self.transform = create_model_and_transforms(preset, device=device, precision=torch.bfloat16)
        from .optimisation import optimise_dp2
        optimise_dp2(self.model, config.get('optimisation', {}))

    @torch.inference_mode()
    def predict(self, frame):
        # Native infer pads bottom/right to multiples of 32 internally and unpads
        # its output. Tracking and calibrated K remain on the original image grid.
        prediction = self.model.infer(self.transform(frame.rgb), f_px=float(frame.K[0, 0]))
        depth = prediction['depth'].float()
        return depth, torch.isfinite(depth) & (depth > 0)


class MoGe(DepthProvider):
    def __init__(self, config, device='cuda'):
        super().__init__(config, device)
        module = importlib.import_module('moge.model.'+config['version'])
        self.model = module.MoGeModel.from_pretrained(config['checkpoint']).to(device).eval()

    @torch.inference_mode()
    def predict(self, frame):
        image = torch.from_numpy(frame.rgb.copy()).permute(2, 0, 1).to(self.device).float()/255
        fov = float(np.degrees(2*np.arctan(frame.rgb.shape[1]/(2*frame.K[0, 0]))))
        options = dict(fov_x=fov, resolution_level=self.config.get('resolution_level', 9), use_fp16=True)
        if self.config['version'] == 'v3':
            options['refine_steps'] = self.config.get('refine_steps', 3)
        output = self.model.infer(image, **options)
        # MoGe chooses its own patch-aligned encoder grid and returns maps at
        # original input size. Reconstruct points with dataset K, not predicted K.
        depth = output['depth'].float().cpu().numpy()
        mask = output.get('mask')
        valid = np.isfinite(depth) if mask is None else mask.cpu().numpy().astype(bool)
        return depth, valid


class DA3Metric(DepthProvider):
    def __init__(self, config, device='cuda'):
        super().__init__(config, device)
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from safetensors.torch import load_file
        cfg = load_config('depth_anything_3.configs.da3metric-large')
        self.model = create_object(cfg)
        weights = load_file(config['checkpoint'], device='cpu')
        # Official hub weights wrap the native network in the public API's model.
        if all(k.startswith('model.') for k in weights):
            weights = {k[len('model.'):]: v for k, v in weights.items()}
        self.model.load_state_dict(weights, strict=True)
        self.model.to(device).eval()
        self.processor = InputProcessor()

    def prepare(self, rgb, K):
        tensor, _, intrinsics = self.processor(
            [rgb], intrinsics=np.asarray(K)[None].copy(),
            process_res=self.config.get('process_res', 504),
            process_res_method='upper_bound_resize', sequential=True)
        mean = tensor.new_tensor([.485, .456, .406])[:, None, None]
        std = tensor.new_tensor([.229, .224, .225])[:, None, None]
        processed = ((tensor[0]*std+mean)*255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
        return Frame(processed, intrinsics[0].numpy().astype(np.float64), tensor)

    @torch.inference_mode()
    def predict(self, frame):
        from depth_anything_3.utils.alignment import apply_metric_scaling
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=str(self.device).startswith('cuda')):
            output = self.model(frame.tensor[None].to(self.device))
        K = torch.as_tensor(frame.K, device=self.device, dtype=torch.float32)[None, None]
        # DA3Metric predicts canonical depth: official metric conversion is
        # depth * mean(fx, fy) / 300, using focal lengths on the processed grid.
        depth = apply_metric_scaling(output['depth'].float(), K)[0, 0].cpu().numpy()
        valid = np.isfinite(depth) & (depth > 0)
        if 'sky' in output:
            valid &= output['sky'][0, 0].float().cpu().numpy() < .3
        return depth, valid


def load_provider(config, device='cuda'):
    for path in reversed(config.get('python_paths', [])):
        sys.path.insert(0, str(Path(path).resolve()))
    providers = {'depthpro2': DepthPro2, 'moge': MoGe, 'da3metric': DA3Metric}
    return providers[config['kind']](config, device)
