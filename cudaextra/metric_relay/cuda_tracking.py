"""OpenCV CUDA sparse tracking; calibrated PnP remains on the CPU."""
import numpy as np
import torch


class CudaTracking:
    def __init__(self, maximum, device, *, aligned=False):
        from ._opencv_cuda import CudaTracker
        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError('CUDA tracking requires a CUDA device')
        index = torch.cuda.current_device() if device.index is None else device.index
        self.impl = CudaTracker(maximum, index, True) if aligned else CudaTracker(maximum, index)

    def set_frame(self, image):
        self.impl.set_frame(image)
        self.shape = image.shape

    def corners(self):
        return self.impl.corners()

    def lk(self, xy):
        uv, status, error = self.impl.track(xy)
        h, w = self.shape
        valid = ((status > 0) & (error < 32) & np.isfinite(uv).all(1)
                 & (uv[:, 0] > 1) & (uv[:, 0] < w - 2)
                 & (uv[:, 1] > 1) & (uv[:, 1] < h - 2))
        return uv, valid
