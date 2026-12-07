"""Install only the selected inference policy, then reuse the common evaluation worker."""
import importlib.util
from pathlib import Path
import runpy
import sys
import lingbot_map2

ROOT = Path(__file__).resolve().parents[2]
policy = sys.argv.pop(1)
origin = lingbot_map2.load_model
def load_model(*args, **kwargs):
    model = origin(*args, **kwargs)
    if policy == 'native':
        return model
    if policy == 'sample':
        from functools import partial
        from types import MethodType
        sys.path.insert(0, str(ROOT/'acc-research/experiments/lingbot2_history'))
        from caches import SpatialCache
        from stream import Stream
        model.local_layers = []
        model.cache_factory = partial(SpatialCache,'sample',recent=16,tile=(2,2))
        def create_stream(instance, **kw):
            if instance._stream is not None: raise RuntimeError('active stream')
            instance._stream = Stream(instance, **kw)
            return instance._stream
        model.create_stream = MethodType(create_stream,model)
    else:
        family, name = policy.split('.',1)
        directory = {'shadow':'shadow_fix','select':'selective_read','mass':'mass','query':'query_transport','fast':'fast','quant':'quant_history','transfer':'state_transfer','secant':'state_transfer'}[family]
        path = ROOT/'evaluation'/('lingbot2_'+directory)/'plugin.py'
        if family=='secant':path=path.with_name('secant_plugin.py')
        sys.path.insert(0,str(path.parent))
        spec = importlib.util.spec_from_file_location('research_'+family,path)
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=plugin
        spec.loader.exec_module(plugin)
        plugin.install(model,name)
    model.metadata['research_policy']=policy
    return model

lingbot_map2.load_model = load_model
runpy.run_path(str(ROOT/'evaluation/lingbot2_vs_abot_20261130/infer.py'),run_name='__main__')
