"""Intermediate dense compute baselines for equal-latency comparisons with selective models."""
import grid
import fast_region


def install(model,name):
    hw={'w416':(240,416),'w448':(256,448)}[name]
    grid.SIZES[hw[1]]=hw
    return fast_region.install(model,'uniform_'+str(hw[1]))
