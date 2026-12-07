"""Check delayed and read-only effects in real pose traces, before Sim(3) alignment."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/'outputs/lingbot_prune_streaming'


def compare():
    config=json.loads((ROOT/'frozen_windows.json').read_text())
    checked=[]
    for budget in (12,16):
        for row in config['cases']:
            idx=row['index']
            commits=np.isin(row['raw_ids'],row['submitted_raw_ids'])
            base=ROOT/'results'/f'b{budget:02}_base'/f'{idx:02}.poses.npy'
            if not base.is_file():continue
            original=np.load(base)
            assert len(original)==len(commits)
            for arm in ('read','memory','patch'):
                path=ROOT/'results'/f'b{budget:02}_{arm}'/f'{idx:02}.poses.npy'
                if not path.is_file():continue
                poses=np.load(path)
                assert poses.shape==original.shape
                error=np.abs(poses-original).max((1,2))
                first8=float(error[:8].max())
                c=float(error[commits].max())
                r=float(error[~commits].max()) if any(~commits) else None
                checked.append(dict(budget=budget,index=idx,arm=arm,submitted=int(sum(commits)),ordinary=int(sum(~commits)),
                      max_abs_first8=first8,max_abs_committed_pose=c,max_abs_ordinary_pose=r,
                      pass_prefix_bitwise=first8==0,pass_readonly_commits_bitwise=(c==0 if arm=='read' else None)))
    report={'rows':checked,'tested':len(checked),'all_pass':all(r['pass_prefix_bitwise'] and
            r['pass_readonly_commits_bitwise'] is not False for r in checked)}
    if checked:
        dest=ROOT/'write_v/real_trace_checks.json'
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2)+'\n')
        tmp.replace(dest)
    return report


if __name__=='__main__':
    r=compare()
    print(f"{r['tested']} real pose pairs; all available transaction checks pass={r['all_pass']}")
    if not r['all_pass']:raise SystemExit(1)
