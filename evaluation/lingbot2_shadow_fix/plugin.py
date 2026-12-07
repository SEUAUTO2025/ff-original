"""Causal readout correction with exact commits and sampled transient history."""
from functools import partial
from pathlib import Path
from types import MethodType
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'acc-research/experiments/lingbot2_history'))
from caches import SpatialCache
from stream import Stream
from lingbot_map2.utils.rotation import quat_to_mat


def compose_quats(left, right):
    lv, lw = left[:3], left[3]
    rv, rw = right[:3], right[3]
    xyz = lw*rv + rw*lv + torch.linalg.cross(lv, rv)
    return torch.cat((xyz, (lw*rw - torch.dot(lv, rv)).reshape(1)))


class PoseCorrection:
    def __init__(self, mode):
        self.mode = mode
        self.frame = -1
        self.last_read = None
        self.before_anchor = None
        self.previous_read = None
        self.second_before = None
        self.anchor = None
        self.previous_anchor = None
        self.offset = None
        self.rotation = None
        self.rotation_matrix = None

    def update(self, pred, persistent, active):
        self.frame += 1
        if pred is None:
            return
        raw = torch.as_tensor(pred['pose_enc'][-1, :7]).clone()
        if persistent:
            self.previous_anchor = self.anchor
            self.anchor = (self.frame, raw)
            self.before_anchor = self.last_read
            self.second_before = self.previous_read
            self.offset = self.rotation = self.rotation_matrix = None
            return
        self.previous_read = self.last_read
        self.last_read = (self.frame, raw)
        if not active or self.anchor is None:
            return
        k, anchor = self.anchor
        if self.frame == k+1:
            if self.mode.startswith('first_transient'):
                if self.previous_anchor is None:
                    return
                old_id, previous = self.previous_anchor
                self.offset = anchor[:3] + (anchor[:3]-previous[:3])/(k-old_id) - raw[:3]
            elif self.before_anchor is not None and self.before_anchor[0] == k-1:
                before = self.before_anchor[1]
                middle_position = (before[:3] + raw[:3]) * .5
                target_position = anchor[:3]
                if self.mode.endswith('_se3') or self.mode=='bracket_shrink':
                    q1 = F.normalize(before[3:], dim=0)
                    q2 = F.normalize(raw[3:], dim=0)
                    # Normalized quaternion average at half-time equals shortest-arc SLERP.
                    midpoint = F.normalize(q1 + torch.where(torch.dot(q1,q2)<0,-q2,q2), dim=0)
                    inverse = torch.cat((-midpoint[:3],midpoint[3:]))
                    self.rotation = compose_quats(F.normalize(anchor[3:],dim=0), inverse)
                    if self.mode=='bracket_shrink' and self.second_before is not None and self.second_before[0]==k-2:
                        from shrink import confidence
                        self.rotation, target_position = confidence(
                            self.second_before[1],before,raw,anchor,midpoint,middle_position)
                    self.rotation_matrix = quat_to_mat(self.rotation)
                    middle_position = self.rotation_matrix @ middle_position
                self.offset = target_position - middle_position
        if self.offset is None:
            return
        pose = torch.as_tensor(pred['poses_c2w']).clone()
        enc = torch.as_tensor(pred['pose_enc']).clone()
        if self.rotation is not None:
            pose[-1,:3,:] = self.rotation_matrix @ pose[-1,:3,:]
            enc[-1,3:7] = compose_quats(self.rotation, raw[3:])
        pose[-1,:3,3] += self.offset
        enc[-1,:3] = pose[-1,:3,3]
        is_numpy = isinstance(pred['pose_enc'], np.ndarray)
        pred['poses_c2w'] = pose.numpy() if is_numpy else pose
        pred['pose_enc'] = enc.numpy() if is_numpy else enc


class ReadoutStream(Stream):
    def __init__(self, model, *, mode, **kwargs):
        super().__init__(model, **kwargs)
        self.mode = mode
        self.correct = PoseCorrection(mode) if mode in CORRECTIONS else None

    @torch.inference_mode()
    def online(self, frame, *, persistent=True):
        count = self._count
        if self._paged is not None:
            self._paged.sampled_read = self.mode == 'sparse' or (self.mode != 'full' and not persistent)
        pred = super().online(frame, persistent=persistent)
        # The first anchor with a reduced page is commit slot 24 (zero-based).
        if self.correct is not None:
            threshold = self.model.config.scale_frames + self._paged.recent if self._paged is not None else count
            self.correct.update(pred, persistent, count > threshold)
        return pred


CORRECTIONS = ('first_transient_translation','bracket_translation','bracket_se3','bracket_shrink')


def install(model, variant, *, recent=16, tile=(2,2)):
    if variant.startswith(('reuse_','zero_')):
        from residual import install as install_residual
        return install_residual(model, variant, recent=recent, tile=tile)
    if variant=='native':
        return
    if variant not in ('full','sparse','mixed',*CORRECTIONS):
        raise ValueError(variant)
    model.local_layers = []
    model.cache_factory = partial(SpatialCache, 'sample', recent=recent, tile=tile,
                                  retain_full_history=variant!='sparse')
    def create_stream(instance, **kwargs):
        if instance._stream is not None:
            raise RuntimeError('close active stream before creating another stream')
        instance._stream=ReadoutStream(instance,mode=variant,**kwargs)
        return instance._stream
    model.create_stream = MethodType(create_stream,model)
