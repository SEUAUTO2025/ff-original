"""Use exact state-update frames as online paired feature examples for cheap read-only stage transitions."""
from functools import partial
import importlib.util
from pathlib import Path
from types import MethodType
import torch
from torch.nn.functional import normalize

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('transfer_base', ROOT/'evaluation/lingbot2_shadow_fix/plugin.py')
shadow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)

class StageTransfer:
    def __init__(self, intervals, mode):
        self.starts=dict(intervals)
        self.ends={end:start for start,end in intervals}
        self.skipped={i for start,end in intervals for i in range(start,end+1)}
        assert self.skipped.isdisjoint({4,11,17,23})
        self.mode=mode
        self.entry={}
        self.examples={}

    def begin(self,layer,x):
        if layer in self.starts:
            self.entry[layer]=x[:,-1:].contiguous().clone()

    def finish(self,layer,y):
        if layer not in self.ends:return
        start=self.ends[layer]
        x=self.entry.pop(start)
        delta=(y[:,-1:]-x).to(torch.bfloat16).contiguous()
        key=normalize(x[0,0,5:,::4].float(),dim=-1).to(torch.bfloat16)
        self.examples[start]=(key,delta)

    def predict(self,layer,x):
        if layer not in self.starts or self.mode=='identity':return x
        k,delta=self.examples[layer]
        if self.mode=='static':return x+delta.to(x.dtype)
        q=normalize(x[0,0,5:,::4].float(),dim=-1).to(torch.bfloat16)
        # Current patch appearance selects residuals from the last fully computed view.
        # Special tokens have fixed semantic IDs and use their own residual.
        weights=torch.softmax((q@k.T).float()*32,dim=-1).to(torch.bfloat16)
        patches=(weights@delta[0,0,5:]).to(x.dtype)
        update=torch.cat((delta[0,0,:5].to(x.dtype),patches),dim=0)
        return x+update[None,None]

class TransferStream(shadow.ReadoutStream):
    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        prev=self._count
        if self._paged is not None:self._paged.sampled_read=not persistent
        pred=shadow.Stream.online(self,frame,persistent=persistent)
        self.correct.update(pred,persistent,prev>=8)
        return pred

def install(model,variant):
    mode,n=variant.split('_')
    assert mode in ('content','static','identity')
    intervals={'4':[(6,9)],'8':[(6,9),(12,15)],'2':[(7,8)]}[n]
    model.local_layers=[]
    model.cache_factory=partial(shadow.SpatialCache,'sample',recent=16,tile=(2,2),retain_full_history=True)
    def create(instance,**kw):
        if instance._stream is not None:raise RuntimeError('active stream')
        stream=TransferStream(instance,mode='bracket_se3',**kw)
        stream.stage_transfer=StageTransfer(intervals,mode)
        instance._stream=stream
        return stream
    model.create_stream=MethodType(create,model)
