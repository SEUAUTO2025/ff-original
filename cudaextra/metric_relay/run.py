"""Run complete calibrated image sequences and publish incremental, explicit results."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback
import cv2
import numpy as np
import torch
from .data import open_sequence
from .metrics import score
from .models import load_provider
from .state import dump, RunState
from .tracker import MetricRelay, Policy, TrackingLost


METRICS = ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')


def run(config, model_name, output, run_key, sequences=None, max_frames=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'state.json').exists():
        previous = json.loads((output/'state.json').read_text())
        if previous.get('status') not in ('registered', 'queued') or previous.get('run_key') != run_key:
            raise FileExistsError(f'Use a new output directory for a new run: {output}')
    state = RunState(output, run_key)
    selected = sequences or config['sequences']
    dataset = config.get('dataset', 'kitti')
    summary = dict(run_key=run_key, model=model_name, protocol='Sim(3); adjacent-frame RPE RMSE',
                   expected_sequences=selected, rows=[], failures=[], macro=None,
                   parameters=config, submitted_at=datetime.now(timezone.utc).isoformat())
    dump(output/'summary.json', summary)
    try:
        cv2.setNumThreads(2); torch.set_num_threads(4)
        torch.manual_seed(42); np.random.seed(42)
        provider = load_provider(config['models'][model_name], config.get('device', 'cuda'))
        summary['parameter_count'] = provider.parameter_count
        dump(output/'summary.json', summary)
        policy = Policy(**config.get('policy', {}))
        from .pose_fallback import VGGTMuFallback
        fallback = VGGTMuFallback(config['pose_fallback'], config.get('device', 'cuda'))
        summary['quantization'] = dict(depth=getattr(provider, 'quantization', None), pose=fallback.quantization)
        summary['pose_parameter_count'] = fallback.source_parameter_count
        summary['model_tensor_bytes'] = {
            name: sum(t.numel()*t.element_size() for t in (*m.parameters(), *m.buffers()))
            for name, m in [('depth', provider.model), ('pose', fallback.model)]
        }
        print('QUANTIZATION ' + json.dumps(summary['quantization']), flush=True)
        dump(output/'summary.json', summary)
        dump(output/'run_config.json', dict(model=model_name, model_config=config['models'][model_name],
                                          policy=asdict(policy), pose_fallback=config['pose_fallback'], sequences=selected, max_frames=max_frames))
        datasets = [(seq, open_sequence(config, seq, max_frames)) for seq in selected]
        total = sum(len(data) for _, data in datasets)
        done = 0
        for sequence, data in datasets:
            tracker = MetricRelay(provider, policy, fallback)
            directory = output/sequence; directory.mkdir(exist_ok=True)
            poses, actions, records = [], [], []
            failure = None
            print(f'START {model_name} {dataset} {sequence} frames={len(data)}', flush=True)
            with (directory/'frames.jsonl').open('w') as log:
                for index in range(len(data)):
                    try:
                        rgb, K = data.frame(index)
                        result = tracker.step(rgb, K, index)
                    except TrackingLost as exc:
                        failure = str(exc)
                        break
                    poses.append(result['pose']); actions.append(result['action'])
                    row = {k: result[k] for k in ('action', 'anchor_id', 'track_ratio', 'inliers', 'coverage', 'depth_calls', 'height', 'width', 'pose_source', 'pose_model_calls')}
                    row['frame'] = index
                    log.write(json.dumps(row)+'\n')
                    if index % 20 == 0:
                        log.flush()
                        state.update(summary=f'{model_name}: {dataset} {sequence} {index+1}/{len(data)}',
                                     progress=dict(done=done+index+1, total=total, sequence=sequence, frame=index+1,
                                                   completed_sequences=len(summary['rows'])))
                        print(f'FRAME {sequence} {index+1}/{len(data)} depth_calls={tracker.depth_calls} action={result["action"]}', flush=True)
                    if config.get('save_depth', False):
                        def host(x): return x.detach().cpu().numpy() if torch.is_tensor(x) else x
                        np.savez_compressed(directory/f'depth_{index:06d}.npz', depth=host(result['depth']), valid=host(result['valid']), K=result['K'])
                    records.append((result['anchor_id'], result['track_ratio'], result['inliers'], result['coverage']))
            prediction = np.asarray(poses)
            np.save(directory/'poses_raw.npy', prediction)
            np.savez_compressed(directory/'routing.npz', actions=np.asarray(actions), records=np.asarray(records))
            if failure is None:
                # Ground truth is first loaded after this sequence's inference finishes.
                gt = data.ground_truth()
                metrics, aligned = score(prediction, gt)
                np.save(directory/'poses_aligned.npy', aligned)
                np.save(directory/'poses_gt.npy', gt)
                metrics.update(sequence=sequence, depth_calls=tracker.depth_calls, pose_model_calls=tracker.pose_model_calls,
                               actions=dict(Counter(actions)), processed_shape=[result['height'], result['width']])
                dump(directory/'metrics.json', metrics)
                summary['rows'].append(metrics)
                print('RESULT '+json.dumps(metrics), flush=True)
            else:
                item = dict(sequence=sequence, completed_frames=len(poses), total_frames=len(data), reason=failure)
                summary['failures'].append(item)
                dump(directory/'failure.json', item)
                print('TRACKING_LOST '+json.dumps(item), flush=True)
            done += len(data)
            # Report a full benchmark mean only after every selected sequence succeeds.
            if len(summary['rows']) == len(selected):
                summary['macro'] = {key: float(np.mean([r[key] for r in summary['rows']])) for key in METRICS}
            dump(output/'summary.json', summary)
            if failure is not None and config.get('stop_on_tracking_failure', False):
                state.update(progress=dict(done=done-len(data)+len(poses), total=total,
                                           completed_sequences=len(summary['rows']),
                                           failed_sequences=len(summary['failures'])))
                state.finish('failed', 'Stopped on first tracking failure; remaining sequences were not attempted')
                return 2
            state.update(progress=dict(done=done, total=total, completed_sequences=len(summary['rows']), failed_sequences=len(summary['failures'])))
            tracker.close()
            del tracker
            torch.cuda.empty_cache()
        if summary['failures']:
            state.finish('failed', f'Finished evaluation attempts; {len(summary["failures"])} sequence(s) lost tracking. No partial trajectory reported as complete.')
            return 2
        state.finish('completed', f'All {len(selected)} {dataset} sequences completed and scored')
        return 0
    except BaseException as exc:
        state.finish('failed', f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--run-key', required=True)
    parser.add_argument('--sequences', nargs='+')
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    return run(json.loads(Path(args.config).read_text()), args.model, args.output, args.run_key, args.sequences, args.max_frames)


if __name__ == '__main__':
    raise SystemExit(main())
