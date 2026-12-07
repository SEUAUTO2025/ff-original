"""Compare equal-budget choices of representative patches within the same 2x2 cells."""
from pathlib import Path
import sys

import numpy as np
import torch


def load_rows(mask_archive, field):
    """Validate external raw commit IDs; return each row in native cell-major order."""
    if field not in ('unique', 'redundant', 'shuffle'):
        raise ValueError(f'Unsupported selection field: {field}')
    with np.load(mask_archive, allow_pickle=False) as data:
        ids = np.asarray(data['ids'])
        patches = np.asarray(data[field])
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu'
            or (ids < 0).any() or len(np.unique(ids)) != len(ids)):
        raise ValueError('ids must be distinct nonnegative raw commit indices')
    if (patches.shape != (len(ids), 144) or patches.dtype.kind not in 'iu'
            or (patches < 0).any() or (patches >= 576).any()):
        raise ValueError(f'{field} must hold 144 native patch indices per commit in [0, 576)')
    patches = patches.astype(np.int32)
    cells = (patches // 64) * 16 + (patches % 32) // 2
    order = np.argsort(cells, axis=1)
    if not np.all(np.take_along_axis(cells, order, axis=1) == np.arange(144)):
        raise ValueError(f'{field} must include exactly one representative per 2x2 cell')
    return ids, np.take_along_axis(patches, order, axis=1)


def attach(model, mask_archive, field, warm_start, recent=1):
    """Apply after the model's native or 512 differential install, before creating the clip stream.

    The stream's first input must be raw frame warm_start. Post-prefix committed frames
    must exist in the archive. Evaluation records only transient reads that used samples.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lingbot_speed_budget'))
    import ordinary_cache

    if not isinstance(warm_start, (int, np.integer)) or warm_start < 0:
        raise ValueError('warm_start must be the first raw frame index')
    ids, values = load_rows(mask_archive, field)
    rows = torch.from_numpy(values).to(device=model.device)
    # Build tensor views outside the timed frame loop.
    by_raw_id = dict(zip(map(int, ids), rows.unbind()))

    def select(raw_id):
        if raw_id not in by_raw_id:
            raise KeyError(f'Missing {field} representatives for committed raw frame {raw_id}')
        return by_raw_id[raw_id]

    return ordinary_cache.attach(model, recent=recent, representatives=select,
                                 first_raw_id=int(warm_start))
