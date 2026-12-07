"""Pillow-compatible 32x18 L/BILINEAR thumbnail. C++ owns no frame pointers.
For Pillow use checked local ImagingMemoryInstance ABI only for known versions; fall back to Pillow on unknown ABI.
Contiguous numpy uint8 [H,W,(3|4)] and L always use the portable buffer interface.
"""
from pathlib import Path
import ctypes as C
from PIL import Image
import numpy as np
_LIB=C.CDLL(str(Path(__file__).resolve().with_name('fastthumb_native.so')))
_fn=_LIB.thumbnail32
_fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_void_p]
_fn.restype=C.c_int
_cap=C.pythonapi.PyCapsule_GetPointer;_cap.argtypes=[C.py_object,C.c_char_p];_cap.restype=C.c_void_p
class _Core(C.Structure):
    _fields_=[('mode',C.c_int),('type',C.c_int),('depth',C.c_int),('bands',C.c_int),('w',C.c_int),('h',C.c_int),('palette',C.c_void_p),('image8',C.c_void_p),('image32',C.c_void_p)]
def prepare(raw):
    if isinstance(raw,Image.Image):
        raw.load();return raw
    if isinstance(raw,np.ndarray) and raw.dtype==np.uint8 and (raw.ndim==2 or raw.ndim==3 and raw.shape[2] in (3,4)):
        return np.ascontiguousarray(raw)
    raise TypeError('Expected a decoded Pillow image or uint8 L/RGB/RGBA array')
def thumbnail(raw):
    raw=prepare(raw)
    if isinstance(raw,Image.Image):
        if Image.__version__ not in ('12.3.0','13.0.0') or raw.mode not in ('L','RGB','RGBA'):
            return np.asarray(raw.convert('L').resize((32,18), Image.Resampling.BILINEAR),float)/255
        w,h=raw.size
        core=_Core.from_address(_cap(raw.getim(),b'Pillow Imaging'))
        bands=len(raw.getbands())
        if (core.w,core.h,core.type,core.bands)!=(w,h,0,bands):
            return np.asarray(raw.convert('L').resize((32,18), Image.Resampling.BILINEAR),float)/255
        data=None;table=core.image8 if bands==1 else core.image32;pix=1 if bands==1 else 4
        if not table:raise ValueError('Pillow rows not accessible')
    else:
        h,w=raw.shape[:2];pix=1 if raw.ndim==2 else raw.shape[2];table=None;data=raw.ctypes.data
    out=np.empty((18,32),np.float64)
    if _fn(data,table,w,h,pix,out.ctypes.data):raise ValueError('Bad frame layout')
    return out
