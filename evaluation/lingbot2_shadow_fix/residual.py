"""Keyframe-attention reuse for read-only frames, with exact memory updates."""
from functools import partial
from types import MethodType

import torch
from torch.nn import functional as F

from plugin import ReadoutStream, SpatialCache
from stream import prepare_global
from lingbot_map2.aggregator.base import finish_global, pack_tokens, unpack_tokens
from lingbot_map2.utils.pose_enc import decode_predictions

# Adjacent-stage CKA peaks at stages 7-10 on the original disjoint calibration set.
LAYERS = {'4': (7,8,9,10), '8': (5,6,7,8,9,10,13,14)}


class CaptureCache(SpatialCache):
    def __init__(self, *, selected, **kwargs):
        super().__init__('sample', **kwargs)
        self.selected = selected
        self.capture = False
        self.latest = {}
        self.pending_outputs = {}

    def run(self, layer, query):
        output = super().run(layer, query)
        if self.capture and layer in self.selected:
            self.pending_outputs[layer] = output.detach().clone()
        return output

    def commit(self):
        super().commit()
        self.latest.update(self.pending_outputs)
        self.pending_outputs.clear()

    def rollback(self):
        super().rollback()
        self.pending_outputs.clear()


class ResidualStream(ReadoutStream):
    def __init__(self, model, *, operation, selected, **kwargs):
        super().__init__(model, mode='bracket_se3', **kwargs)
        self.operation = operation
        self.selected = selected

    def _online(self, frame, *, persistent):
        cache = self._paged
        if cache is not None:
            cache.capture = persistent
        if persistent or cache is None or not cache.latest:
            return super()._online(frame, persistent=persistent)
        # This path never commits or changes camera-head state. The calling
        # Stream.online guarantees rollback even on a failed depth prediction.
        image = self.model.prepare(frame)
        if image.shape[1] != 1:
            raise ValueError('online accepts one arrival')
        image = image.detach().to(self.model.device, copy=True)
        native = self.model._native
        agg = native.aggregator
        compiled = self.model._compiled
        needed = {4,11,17,23} if native.depth_head is not None else {23}
        features = {}
        cache.begin()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, spatial, temporal = agg.embed(image, self._count)
            patches, channels = tokens.shape[-2:]
            for layer, block in enumerate(agg.global_blocks):
                local = agg.frame_blocks[layer](tokens.reshape(1,patches,channels),pos=spatial)
                local = local.reshape(1,1,patches,channels)
                if layer in self.selected:
                    packed = pack_tokens(local,5)
                    cached = cache.latest[layer]
                    output = cached if self.operation == 'reuse' else torch.zeros_like(cached)
                else:
                    if compiled is None:
                        packed, query, key, value = prepare_global(block,local,temporal)
                    else:
                        packed, query, key, value = compiled[layer][0](local,temporal)
                    k = unpack_tokens(key,1,patches,5)[0,:,0].transpose(0,1)
                    v = unpack_tokens(value,1,patches,5)[0,:,0].transpose(0,1)
                    cache.write(layer,k.to(cache.dtype),v.to(cache.dtype))
                    output = cache.run(layer,query[0].transpose(0,1).to(cache.dtype))
                finished = (finish_global(block,packed,output) if compiled is None
                            else compiled[layer][1](packed,output))
                tokens = unpack_tokens(finished,1,patches,5)
                if layer in needed:
                    features[layer] = torch.cat((local,tokens),dim=-1)
        with torch.autocast('cuda', enabled=False):
            poses, _ = native.camera_head(features[23].float(),self._camera)
            head_output = {'pose_enc':poses}
            if native.depth_head is not None:
                kwargs = {} if self._depth_chunk_size is None else {'frames_chunk_size':self._depth_chunk_size}
                depth, conf = native.depth_head([features[i].float() for i in (4,11,17,23)],
                    images=image.float(),patch_start_idx=5,**kwargs)
                head_output.update(depth=depth,depth_conf=conf)
        result = decode_predictions(head_output,image.shape[-2:],output_device=self.output_device)
        indices = torch.tensor([self._count],device=self.output_device)
        result['frame_indices'] = indices.numpy() if indices.device.type=='cpu' else indices
        return result


def install(model, variant, *, recent=16, tile=(2,2)):
    operation, number = variant.rsplit('_',1)
    if operation not in ('reuse','zero') or number not in LAYERS:
        raise ValueError(variant)
    selected = frozenset(LAYERS[number])
    model.local_layers = []
    model.cache_factory = partial(CaptureCache, selected=selected, recent=recent,
                                  tile=tile, retain_full_history=True)
    def create_stream(instance, **kwargs):
        if instance._stream is not None:
            raise RuntimeError('close existing stream')
        instance._stream=ResidualStream(instance,operation=operation,selected=selected,**kwargs)
        return instance._stream
    model.create_stream = MethodType(create_stream, model)
