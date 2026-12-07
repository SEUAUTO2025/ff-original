"""Report short-clip performance paired against native, same-stage skip and channel control."""
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from explore_lightweight import NATIVE, OUT, policies


def compare(rows, schedule, group):
    base, read, unread=policies(schedule)
    available={(r['policy'],r['scene']):r for r in rows if r['group']==group}
    scenes=sorted(scene for pol,scene in available if pol==unread)
    items=[]
    for scene in scenes:
        folders=OUT/'runs'/group
        meta=json.loads((folders/unread/scene/'meta.json').read_text())
        for treatment,control in [(unread,read),(unread,base),(unread,NATIVE),(read,base)]:
            if (control,scene) not in available or (treatment,scene) not in available:
                continue
            b=available[control,scene]; t=available[treatment,scene]
            for pol in (control,treatment):
                other=json.loads((folders/pol/scene/'meta.json').read_text())
                if any(meta[k]!=other[k] for k in ('frames','sequence','raw_ids','commit_ids','warmup_start')):
                    raise ValueError(f'Unpaired frame or commit schedule at {group}/{scene}/{pol}')
            n=float(t['frames'])
            item=dict(group=group,schedule=schedule,scene=scene,treatment=treatment,control=control,frames=int(n),
                      speedup=float(t['fps'])/float(b['fps']),io_speedup=float(t['io_fps'])/float(b['io_fps']),
                      inference_s=n/float(t['fps']),control_s=n/float(b['fps']),
                      ate_delta_m=float(t['ate_m'])-float(b['ate_m']),gt_rpe_delta_deg=float(t['rpe_rotation_deg'])-float(b['rpe_rotation_deg']),
                      gt_rpe_translation_delta_m=float(t['rpe_translation_m'])-float(b['rpe_translation_m']),
                      ordinary_pair_rpe_delta_deg=float(t['ordinary_pair_rpe_deg'])-float(b['ordinary_pair_rpe_deg']),
                      key_boundary_rpe_delta_deg=float(t['key_boundary_rpe_deg'])-float(b['key_boundary_rpe_deg']),
                      peak_allocated_delta_GiB=float(t['peak_gib'])-float(b['peak_gib']))
            if t.get('f1_5cm_pct',''):
                item['f1_5cm_delta_pp']=float(t['f1_5cm_pct'])-float(b['f1_5cm_pct'])
                item['ordinary_absrel_delta_pp']=float(t['ordinary_absrel_pct'])-float(b['ordinary_absrel_pct'])
            items.append(item)
    return items


def write_atomically(path, data):
    with NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8') as f:
        f.write(data)
    Path(f.name).replace(path)


def main():
    source=OUT/'metrics.csv'
    if not source.is_file():return
    with source.open() as f:
        rows=list(csv.DictReader(f))
    groups=sorted(set(r['group'] for r in rows)); compared=[]
    for group in groups:
        for stage in ('first','two'):
            compared.extend(compare(rows,stage,group))
    if not compared:return
    stream=StringIO(newline='');fields=list(dict.fromkeys(k for r in compared for k in r))
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(compared)
    write_atomically(OUT/'lightweight_paired.csv',stream.getvalue())
    by=defaultdict(list)
    for r in compared:
        by[r['group'],r['treatment'],r['control']].append(r)
    summ=[]
    for (group,t,c),items in by.items():
        inside=[r for r in items if 'f1_5cm_delta_pp' in r]
        summ.append(dict(group=group,treatment=t,control=c,n_scenes=len(items),paired_scenes=[r['scene'] for r in items],
                         speedup=sum(r['control_s'] for r in items)/sum(r['inference_s'] for r in items),
                         scenes_lower_GT_rpe=sum(r['gt_rpe_delta_deg']<0 for r in items),
                         angular_RPE_delta_equal_clip_deg=sum(r['gt_rpe_delta_deg'] for r in items)/len(items),
                         scenes_lower_GT_ate=sum(r['ate_delta_m']<0 for r in items),
                         f1_delta_equal_indoor_clip_pp=(sum(r['f1_5cm_delta_pp'] for r in inside)/len(inside) if inside else None)))
    write_atomically(OUT/'lightweight_paired.json',json.dumps({'protocol':'Direct paired comparisons on identical measured and warmup frames with identical key schedules. Speedup is total control seconds over total treatment seconds. Count each scene once within its suite and repetition. Positive F1 difference and negative ATE/RPE differences denote improvement. The equal-width read32 control measures whether reading different input channels helps beyond another learned low-rank update.','groups':summ},indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
