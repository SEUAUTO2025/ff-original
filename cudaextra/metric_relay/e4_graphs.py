"""E4 for the serial two-frame inference path, with no PTQ or model casting."""
import inspect
from dataclasses import fields
import torch
from .pose_graph import capture_pose


def _outer_capture(blocks):
    # Do not nest reduce-overhead's per-block CUDA graphs. Retain Inductor kernels.
    for block in blocks:
        block.forward = torch.compile(inspect.unwrap(block.forward),
                                      options={'triton.cudagraphs': False})


class Replay:
    """Single current geometry. Replace the graph on shape, layout or stream changes."""
    def __init__(self, fn, stats, name):
        self.fn = fn
        self.key = None
        self.count = stats[name] = dict(captures=0, replays=0, fallbacks=0, shapes=[])

    def __call__(self, *args):
        if not torch.is_inference_mode_enabled() or not all(x.is_cuda for x in args):
            raise RuntimeError('E4 requires CUDA tensors and inference_mode')
        stream = torch.cuda.current_stream(args[0].device)
        key = (stream.cuda_stream, torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'),
               tuple((x.device, x.dtype, x.shape, x.stride()) for x in args))
        if self.key != key:
            self.key = None
            self.storage = None
            static = [x.contiguous().clone() for x in args]
            side = torch.cuda.Stream(device=args[0].device)
            side.wait_stream(stream)
            with torch.autocast('cuda', enabled=key[1], dtype=key[2], cache_enabled=False):
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self.fn(*static)
                stream.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    out = self.fn(*static)
            self.storage = graph, static, out
            self.key = key
            self.count['captures'] += 1
            self.count['shapes'].append(list(args[0].shape))
        else:
            graph, static, out = self.storage
            for dst, src in zip(static, args):
                dst.copy_(src)
        graph.replay()
        self.count['replays'] += 1
        if isinstance(out, dict):
            return {k: v.clone() for k, v in out.items()}
        if isinstance(out, tuple):
            return tuple(v.clone() for v in out)
        return out.clone()


def depth_graph(provider, stats):
    model = provider.model
    assert provider.quantization is None and not model.training
    _outer_capture(model.encoder.blocks)

    def infer(x, f):
        z = model.infer(x, f_px=f)['depth'].float()
        return z, torch.isfinite(z) & (z > 0)

    replay = Replay(infer, stats, 'dp2_infer')

    @torch.inference_mode()
    def predict(frame):
        x = provider.transform(frame.rgb)
        f = torch.as_tensor(float(frame.K[0, 0]), dtype=torch.float32, device=x.device)
        return replay(x, f)
    provider.predict = predict


def pose_graph(provider, stats):
    model = provider.model
    assert provider.quantization is None and not model.training and model.cfg.steps == 12
    _outer_capture(model.encoder.blocks)
    enc = Replay(model.encode, stats, 'vggt_encode')
    def encode(images, cls=False):
        if cls:
            raise ValueError('E4 uses the two-frame prediction path only')
        return enc(images)
    model.encode = encode
    # Frame and global blocks share one 12-step capture, separate from the encoder.
    stats['vggt_trunk'] = capture_pose(model)
    from vggtmu.conditioning import Conditioning
    condition = model.conditioner.forward
    cond_graph = Replay(lambda *a: condition(Conditioning(*a)), stats, 'vggt_conditioner')
    def conditioner(cond):
        return cond_graph(*(getattr(cond, f.name) for f in fields(cond)))
    model.conditioner.forward = conditioner
    # Move only the shape-dependent nonzero out of RelCameraHead.forward.
    # CameraHead.forward, solver, and geometric conversion stay upstream.
    head = model.rel_head
    ids = (~torch.eye(2, device=model.camera_token.device, dtype=torch.bool)).nonzero(as_tuple=True)
    def relative(feat, pose_enc):
        b, n, _ = feat.shape
        assert n == 2
        feat = feat.float()
        i, j = ids
        t = feat.new_zeros(b, n, n, 3)
        q = feat.new_zeros(b, n, n, 4)
        q[..., 3] = torch.eye(n, device=feat.device)
        info = feat.new_zeros(b, n, n, 21)
        conf = feat.new_zeros(b, n, n)
        x = head.rel_backbone(torch.cat([feat[:, i], feat[:, j]], dim=-1))
        t[:, i, j] = head.fc_rel_t(x)
        q[:, i, j] = head.fc_rel_qvec(x)
        info[:, i, j] = head.fc_rel_l_params(x)
        conf[:, i, j] = head.fc_rel_conf(x).squeeze(-1)
        fov = pose_enc[:, None, :, 7:9].float().expand(-1, n, -1, -1)
        return dict(rel_pose_enc=torch.cat([t, q, fov], dim=-1), rel_l_params=info, rel_conf=conf)
    head.forward = Replay(relative, stats, 'vggt_rel_head')
    model.scale_head.forward = Replay(model.scale_head.forward, stats, 'vggt_scale_head')


def install(stats):
    from .models import DepthPro2
    from .pose_fallback import VGGTMuFallback
    for cls, setup, name in [(DepthPro2, depth_graph, 'depth'),(VGGTMuFallback, pose_graph, 'pose')]:
        orig = cls.__init__
        def init(self, *args, _orig=orig, _setup=setup, _name=name, **kwargs):
            _orig(self, *args, **kwargs)
            def inventory():
                counts = {}
                for p in self.model.parameters():
                    key = str(p.dtype)
                    counts[key] = counts.get(key, 0) + p.numel()
                return counts
            before = inventory()
            _setup(self, stats)
            assert inventory() == before
            stats.setdefault('parameter_dtypes', {})[_name] = before
        cls.__init__ = init
