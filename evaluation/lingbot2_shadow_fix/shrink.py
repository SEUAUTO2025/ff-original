"""Confidence from the curvature of sparse motion, in translation and rotation separately."""
import torch
from torch.nn import functional as F

from plugin import compose_quats


def inverse_quaternion(q):
    return torch.cat((-q[:3],q[3:]))


def rotation_vector(q):
    q = F.normalize(q,dim=0)
    q = torch.where(q[3] < 0, -q, q)
    length = torch.linalg.vector_norm(q[:3])
    angle = 2 * torch.atan2(length,q[3])
    return q[:3] * (angle/length.clamp_min(1.e-12))


def quat_from_vector(vector):
    angle = torch.linalg.vector_norm(vector)
    return torch.cat((vector * (.5*torch.sinc(angle/(2*torch.pi))), torch.cos(.5*angle)[None]))


def signal_gain(signal, discrepancy):
    s = torch.dot(signal, signal)
    # A midpoint's quadratic interpolation error is one third of the
    # difference between the centered two-step velocity and the left one-step velocity.
    noise2 = torch.dot(discrepancy,discrepancy)/9.
    return s/(s+noise2+1.e-30)


def confidence(before2, before, raw, anchor, midpoint_q, midpoint_t):
    rot_signal=rotation_vector(compose_quats(anchor[3:],inverse_quaternion(midpoint_q)))
    half_chord=.5*rotation_vector(compose_quats(raw[3:],inverse_quaternion(before[3:])))
    prev_step=rotation_vector(compose_quats(before[3:],inverse_quaternion(before2[3:])))
    rot_gain=signal_gain(rot_signal,half_chord-prev_step)
    trans_signal=anchor[:3]-midpoint_t
    discrepancy=(raw[:3]-before[:3])*.5-(before[:3]-before2[:3])
    translation_gain=signal_gain(trans_signal,discrepancy)
    return quat_from_vector(rot_gain*rot_signal), midpoint_t+translation_gain*trans_signal
