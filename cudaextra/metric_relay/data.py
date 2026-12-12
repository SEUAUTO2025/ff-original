"""Calibrated KITTI, 7Scenes and aligned VBR RGB sequence readers."""
from pathlib import Path
import cv2
import numpy as np


class SevenScenesSequence:
    def __init__(self, root, sequence, max_frames=None):
        self.directory = Path(root)/sequence/'seq-01'
        self.images = sorted(self.directory.glob('*.color.png'))[:max_frames]
        if not self.images:
            raise FileNotFoundError(self.directory)
        # RGB calibration used by the original repository's 7Scenes protocol.
        self.K = np.array([[525., 0., 320.], [0., 525., 240.], [0., 0., 1.]])

    def __len__(self):
        return len(self.images)

    def frame(self, index):
        bgr = cv2.imread(str(self.images[index]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(self.images[index])
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.K.copy()

    def ground_truth(self):
        return np.stack([np.loadtxt(p.with_name(p.name.replace('.color.png', '.pose.txt')))
                         for p in self.images])


class VBRSequence(SevenScenesSequence):
    def __init__(self, root, sequence, max_frames=None):
        self.directory = Path(root)/sequence
        self.images = sorted((self.directory/'rgb').glob('*.png'))[:max_frames]
        if not self.images:
            raise FileNotFoundError(self.directory)
        self.K = np.loadtxt(self.directory/'intrinsics.txt').reshape(3, 3)

    def ground_truth(self):
        from scipy.spatial.transform import Rotation
        raw = np.loadtxt(self.directory/'camera_pose.txt')
        # processed_aligned poses are reindexed 0..N-1 in sorted RGB order.
        # RGB filenames may retain a different starting index or stride.
        if len(raw) < len(self.images):
            raise ValueError('Not enough VBR ground-truth poses')
        selected = raw[:len(self.images)]
        result = np.tile(np.eye(4), (len(selected), 1, 1))
        result[:, :3, :3] = Rotation.from_quat(selected[:, 4:8]).as_matrix()
        result[:, :3, 3] = selected[:, 1:4]
        return result


def open_sequence(config, sequence, max_frames=None):
    loader = {'kitti': KittiSequence, '7scenes': SevenScenesSequence, 'vbr': VBRSequence}[config.get('dataset', 'kitti')]
    return loader(config['dataset_root'], sequence, max_frames)


class KittiSequence:
    def __init__(self, root, sequence, max_frames=None):
        root = Path(root)
        self.directory = root/'sequences'/sequence
        self.images = sorted((self.directory/'image_2').glob('*.png'))
        if not self.images:
            raise FileNotFoundError(f'No image_2 PNG frames in {self.directory}')
        if max_frames is not None:
            self.images = self.images[:max_frames]
        calibration = {}
        for line in (self.directory/'calib.txt').read_text().splitlines():
            key, values = line.split(':', 1)
            calibration[key] = np.fromstring(values, sep=' ').reshape(3, 4)
        P2 = calibration['P2']
        self.K = P2[:, :3].copy()
        intrinsics = self.directory/'intrinsics.npy'
        self.per_frame_K = np.load(intrinsics) if intrinsics.exists() else None
        if self.per_frame_K is not None and self.per_frame_K.shape not in ((3, 3), (len(self.images), 3, 3)):
            if self.per_frame_K.ndim != 3 or len(self.per_frame_K) < len(self.images) or self.per_frame_K.shape[1:] != (3, 3):
                raise ValueError('intrinsics.npy must be [3,3] or [N,3,3] in original image pixels')
        # KITTI GT is rectified camera 0 -> world, but image_2 is camera 2.
        # P2 = K2 [I | t_2_from_0]. Convert GT before any trajectory alignment.
        self.camera2_from_camera0 = np.eye(4)
        self.camera2_from_camera0[:3, 3] = np.linalg.solve(self.K, P2[:, 3])
        self.gt_path = root/'poses'/f'{sequence}.txt'

    def __len__(self):
        return len(self.images)

    def frame(self, index):
        bgr = cv2.imread(str(self.images[index]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f'Cannot decode {self.images[index]}')
        K = self.K if self.per_frame_K is None else (self.per_frame_K if self.per_frame_K.ndim == 2 else self.per_frame_K[index])
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K.copy()

    def ground_truth(self):
        poses = np.loadtxt(self.gt_path).reshape(-1, 3, 4)
        if len(poses) < len(self):
            raise ValueError('Not enough KITTI ground-truth poses')
        result = np.tile(np.eye(4), (len(self), 1, 1))
        result[:, :3] = poses[:len(self)]
        return result @ np.linalg.inv(self.camera2_from_camera0)
