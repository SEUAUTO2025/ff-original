"""Paired observed contrasts, identical camera/DPT opportunities annotated explicitly."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/write_value_round1/depth_refresh'
CASES = {
    'direct_vs_chain_alternating_sanity': ('half_true', 'halfperiod'),
    'direct_vs_chain_burst': ('half_burst_true', 'half_burst'),
    'rays_vs_periodic': ('half_lineage', 'halfperiod'),
    'rays_vs_coverage': ('half_lineage', 'half_cov'),
    'rays_vs_age': ('half_lineage', 'half_age'),
    'rays_vs_shuffled': ('half_lineage', 'half_shuffled'),
    'rays_after_direct_vs_direct_periodic': ('half_true_lineage', 'half_true'),
    'main_support_vs_key4': ('support', 'age4'),
    'source_only_vs_periodic': ('half_surface', 'halfperiod'),
    'sweep_risk_vs_periodic': ('half_geom', 'halfperiod'),
}

def run():
    comparison = []
    for scene in sorted((OUT / 'test').iterdir()):
        cloud = scene / 'cloud.json'
        f1 = json.loads(cloud.read_text())['scores'] if cloud.exists() else {}
        for test, (a, b) in CASES.items():
            if not (scene / (a + '.json')).exists() or not (scene / (b + '.json')).exists():
                continue
            x, y = (json.loads((scene / (k + '.json')).read_text()) for k in (a, b))
            if a.startswith('half') and b.startswith('half'):
                assert x['dpt_calls'] == y['dpt_calls']
                assert x['scheduled_camera_calls'] == y['scheduled_camera_calls']
            row = dict(seq=x['seq'], comparison=test, first=a, second=b, first_dense_frames=x['dpt_calls'],
                       second_dense_frames=y['dpt_calls'])
            row.update({key+'_ratio': x[key] / y[key] for key in ('fps','fps_file_to_device','fps_file_to_host')})
            row.update({key+'_change': x[key] - y[key] for key in ('ate_local_sim3_m','rpe_rotation_deg','rpe_translation_m','depth_delta_pct')})
            row.update(f1_change_pp=None, gt_depth_change_pp=None)
            if a in f1 and b in f1:
                row['f1_change_pp'] = f1[a]['f1_05_percent'] - f1[b]['f1_05_percent']
                row['gt_depth_change_pp'] = f1[a]['depth_absrel_gt_pct'] - f1[b]['depth_absrel_gt_pct']
            comparison.append(row)
    if comparison:
        with (OUT/'paired.csv').open('w') as f:
            writer=csv.DictWriter(f,comparison[0]);writer.writeheader();writer.writerows(comparison)

if __name__ == '__main__':
    run()
