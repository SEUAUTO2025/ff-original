"""LingBot paired-stage 5..10 native read-only capture and replacement, no teacher state injection.

torch model under env/lingbot-map2, 288 x 512 checkpoint resolution. In populated
streams, all hypothetical replacements are read-only and leave the same committed
camera/attention history. A joint 8-view prefix reports its *last* frame.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / 'baseline/lingbot-map-v2', ROOT / 'evaluation/lingbot2_target_speed'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

START, END, SPECIAL = 5, 10, 5


@dataclass
class Record:
    entry: torch.Tensor                 # [N,C], camera, 4 registers, then row-major patches
    exit: torch.Tensor                  # [N,C], global(10) output = frame(11) input
    hw: tuple                           # patch grid (18,32)

    @property
    def residual(self):
        return self.exit - self.entry


def load_probe_model(*, compile=False, device='cuda:0'):
    from lingbot_map2 import load_model
    import fast_region
    folder = ROOT / 'weight/lingbot-map-v2-base-streaming'
    model = load_model(folder/'model_weights.pt', config=folder/'config.json',
                       device=device, compile=compile, depth=True)
    fast_region.install(model, 'native')
    assert (model.height, model.width) == (288, 512)
    return model


class _Replace:
    skipped = set(range(START, END+1))
    def __init__(self, replacement):
        self.replacement = replacement
    def predict(self, i, x):
        if i != START:
            return x
        if x.shape[:2] != (1,1) or x.shape[2:] != self.replacement.shape:
            raise ValueError(f'expected replacement shape {tuple(x.shape[2:])}')
        return self.replacement.to(x)[None,None]


class Probe:
    def __init__(self, model):
        self.model = model
        self.stream = None
        self._capture = False
        self._tmp = {}
        self._handles = []
        self._weights = None
        self.hw = (model.height//16,model.width//16)

    def __enter__(self):
        self.stream = self.model.create_stream(output_device='cuda')
        agg = self.model._native.aggregator
        for layer, name in [(START,'entry'),(END+1,'exit')]:
            def save(_, args, label=name):
                if self._capture:
                    self._tmp[label] = args[0][-1].detach().clone().contiguous()
            self._handles.append(agg.frame_blocks[layer].register_forward_pre_hook(save))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.stream.close()
        self.stream = None
        self._tmp.clear()

    @staticmethod
    def _last(out):
        if out is None: return None
        return {k:v[-1:].detach().clone() for k,v in out.items()}

    @torch.inference_mode()
    def teacher(self, image, persistent=False):
        """Initial 8 inputs must be persistent. Save exact input/output of six paired stages."""
        self._tmp.clear()
        self._capture = True
        try:
            pred = self.stream.online(image, persistent=persistent)
        finally:
            self._capture = False
        if pred is None:
            return None, None
        return Record(self._tmp.pop('entry'), self._tmp.pop('exit'), self.hw), self._last(pred)

    @torch.inference_mode()
    def inject(self, image, replacement):
        """Skip six full stage pairs and feed replacement to native suffix and both heads."""
        if not self.stream.ready: raise ValueError('run the initialization prefix first')
        if replacement.ndim != 2 or replacement.shape != (SPECIAL+self.hw[0]*self.hw[1], 1024):
            raise ValueError('replacement must be the full token grid (including five special tokens)')
        if getattr(self.stream,'stage_transfer',None) is not None:
            raise RuntimeError('another transfer is active')
        state = self.stream._count, id(self.stream._camera), self.stream._paged.count
        self.stream.stage_transfer = _Replace(replacement)
        try:
            pred = self.stream.online(image,persistent=False)
        finally:
            del self.stream.stage_transfer
        assert state == (self.stream._count,id(self.stream._camera),self.stream._paged.count)
        return self._last(pred)

    @torch.inference_mode()
    def generic(self, anchor, rec):
        """Original calibrated 512 temporal baseline, native dtype/rounding."""
        from differential import DEFAULT_MAP, ROLES, contract
        if self._weights is None:
            fitted = torch.load(DEFAULT_MAP,map_location='cpu',weights_only=True)
            self._weights = [tuple(x.to(self.model.device,dtype=torch.bfloat16)
                                   for x in fitted[START,END,role,'temporal'])
                             for role in ROLES]
        x = rec.entry[None,None]
        old = anchor.entry[None,None,...,::4].float().contiguous()
        # Existing differential.predict executes within the CUDA autocast context.
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return contract(x,old,anchor.residual[None,None].contiguous(),
                            self._weights,temporal=True)[0,0]


if __name__ == '__main__':
    import argparse, json
    parser=argparse.ArgumentParser()
    parser.add_argument('--compile',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    files = json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/7scenes/office/manifest.json').read_text())['images'][240:250]
    model=load_probe_model(compile=args.compile)
    with Probe(model) as p:
        for i,image in enumerate(files[:8]):
            anchor,_=p.teacher(image,persistent=True)
        image=files[8]
        rec,base=p.teacher(image)
        exact=p.inject(image,rec.exit)
        generic=p.inject(image,p.generic(anchor,rec))
        rec_after,after=p.teacher(image)
        keys=['poses_c2w','intrinsics','depth']
        print(json.dumps(dict(record_shape=list(rec.entry.shape),grid=rec.hw,
            teacher_vs_exact={k:float((base[k]-exact[k]).abs().max()) for k in keys},
            history_after_interventions={k:float((base[k]-after[k]).abs().max()) for k in keys},
            generic_minus_full_depth_mae=float((generic['depth']-base['depth']).abs().mean()),
            pixel_hw=model.height*model.width)))
        assert all(torch.equal(base[k],exact[k]) and torch.equal(base[k],after[k]) for k in keys)
