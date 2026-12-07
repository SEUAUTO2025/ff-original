from functools import partial
import hashlib
from pathlib import Path
from types import MethodType
import sys
import torch
from layout import ROOT, read

sys.path.insert(0,str(ROOT/'acc-research/experiments/lingbot2_training_free'))
from campaign_stream import PrunedStream

class HistoryStream(PrunedStream):
    """Keep the correction's committed features local to each stream, including warmup."""
    def __init__(self, model, *, history, **kwargs):
        super().__init__(model, **kwargs)
        from history_map import HistoryMap
        stage, mode, weights = history
        self.stage = stage
        self.previous_maps = model.pruning_maps[stage]
        self.correction = HistoryMap(weights, mode)
        model.pruning_maps[stage] = [self.correction]

    def online(self, frame, *, persistent=True):
        self._check()
        self.correction.begin(persistent)
        try:
            output = super().online(frame, persistent=persistent)
        except BaseException:
            self.correction.abort()
            raise
        self.correction.finish()
        return output

    def close(self):
        if self._closed:
            return
        if self.model._stream is self:
            self.model.pruning_maps[self.stage] = self.previous_maps
        self.correction.reset()
        super().close()


def create(model, *, history=None, **kwargs):
    if model._stream is not None:raise RuntimeError('Stream already open')
    if history is None:
        model._stream = PrunedStream(model, **kwargs)
    else:
        model._stream = HistoryStream(model, history=history, **kwargs)
    return model._stream

def install(model,path):
    spec=read(path)
    model.pruning_skip={i for a,b in spec['cuts'] for i in range(a,b+1)}
    assert 2*len(model.pruning_skip)==spec['blocks'] and not model.pruning_skip.intersection({0,4,11,17,23})
    assert model.config.sliding_window==64
    model.pruning_maps={b:[x.to(model.device) for x in torch.load(f,weights_only=True)] for (_,b),f in zip(spec['cuts'],spec['maps'],strict=True)}
    factory = create
    if 'history_correction' in spec:
        cfg = spec['history_correction']
        if cfg['mode'] not in ('off', 'last') or cfg['stage'] != 10:
            raise ValueError('Unsupported history correction mode or stage')
        if spec['cuts'] not in ([[5,10]], [[5,10],[13,14]]) or model.config.scale_frames != 8:
            raise ValueError('History correction requires the calibrated layout and eight-frame prefix')
        path = Path(cfg['weights'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg['sha256']:
            raise ValueError(f'History correction weights changed: {path}')
        weights = torch.load(path, map_location=model.device, weights_only=True)
        sys.path.insert(0, str(ROOT/'experiments/lingbot_prune_streaming'))
        factory = partial(create, history=(cfg['stage'], cfg['mode'], weights))
    model.create_stream=MethodType(factory,model)
    model.metadata['pruning_spec']=spec
