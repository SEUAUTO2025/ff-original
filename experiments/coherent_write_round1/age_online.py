"""Age-matched follow-up to compare identical per-layer budgets on recent and on all eligible frames."""
from online import ROOT, OUT, LOCK, gc, cv2, torch, FULL, GROUPS, masked, get_inputs, gpu_only, load_model, run_one


class AgeSchedule:
    def __init__(self, stream, name):
        self.stream = stream
        self.scope, self.group, self.phase = name.split('_')
        self.frame = None

    def remember(self, prediction):
        pool = self.stream._paged
        masked(pool)
        lower = max(pool.scale, pool.count + 1 - pool.window)
        pool.visibility.clear()
        if self.group == 'uniform':
            # Align complete six-write groups to the latest write. Four full spatial pages per
            # layer have the same total as six shallow + three middle + three deep pages.
            # The boundary remainder uses the same aligned-pair policy to preserve the exact count.
            phase = int(self.phase)
            for newest in range(pool.count-1, lower+4, -6):
                for offset in range(6):
                    if offset % 3 == phase:
                        pool.visibility[newest-offset] = 0
            tail = (pool.count-lower) % 6
            for older in range(lower+tail-2, lower-1, -2):
                pool.visibility[older + (phase % 2)] = GROUPS['shallow']
            return
        if self.scope == 'latest':
            pairs = [pool.count-2] if pool.count-2 >= lower else []
        elif self.scope == 'all':
            # Pair backwards from most recent. Unpaired oldest remains native.
            pairs = range(pool.count-2, lower-1, -2)
        else:
            raise ValueError(self.scope)
        for older in pairs:
            a,b = (older,older+1) if self.phase=='a' else (older+1,older)
            if self.group=='aligned':
                pool.visibility[b] = GROUPS['shallow']
            elif self.group=='split':
                pool.visibility[a] = GROUPS['shallow'] | GROUPS['middle']
                pool.visibility[b] = GROUPS['shallow'] | GROUPS['deep']
            else:
                raise ValueError(self.group)


def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = ROOT / 'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights/'model_weights.pt', config=weights/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    model.warmup(get_inputs(model, 'kitti/07',10)[0]['images'][:10],output_device='cuda')
    order = ['latest_aligned_a','all_split_b','all_aligned_b','latest_split_a',
             'latest_split_b','all_aligned_a','all_split_a','latest_aligned_b']
    order += ['all_uniform_0','all_uniform_1','all_uniform_2']
    for ix,seq in enumerate(LOCK['scenes']):
        inputs = get_inputs(model, seq, LOCK['frames'])
        folder=OUT/'age_online'/seq.replace('/','-');folder.mkdir(parents=True,exist_ok=True)
        for policy in ['age4',*(order if ix%2==0 else reversed(order))]:
            factory=None if policy=='age4' else lambda s: AgeSchedule(s,policy)
            run_one(model,seq,inputs,policy,folder,1,writer_factory=factory)
            gc.collect();torch.cuda.empty_cache()
        del inputs
        gc.collect();torch.cuda.empty_cache()
    gpu_only()
    (OUT/'age_online/GPU_done').touch()

if __name__=='__main__':main()
