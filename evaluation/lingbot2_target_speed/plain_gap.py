"""Matched sparse stage schedule without a learned or cached transition predictor."""
from types import MethodType
from differential import SCHEDULES
import fast_region


class Skip:
    def __init__(self,intervals):
        self.skipped={index for start,end in intervals for index in range(start,end+1)}
    def begin(self,layer,x):
        pass
    def finish(self,layer,x):
        pass
    def predict(self,layer,x):
        return x


def install(model,name):
    schedule,width=name.split('_')
    if width!='512' or schedule not in SCHEDULES:
        raise ValueError(name)
    fast_region.install(model,'native')
    create=model.create_stream
    def start(owner,**kwargs):
        stream=create(**kwargs)
        stream.stage_transfer=Skip(SCHEDULES[schedule])
        return stream
    model.create_stream=MethodType(start,model)
    return model
