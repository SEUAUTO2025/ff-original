"""Prospective two-stage promotion. Score development sequences only; freeze before full benchmark."""
import json
from pathlib import Path
import os
import time
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'evaluation/lingbot2_research'
OUT=ROOT/'outputs/lingbot2_research'
BASE=ROOT/'evaluation/lingbot2_vs_abot_20261130/results'
CANDIDATES=['shadow.bracket_se3','fast.bracket_se3','fast.bracket_w8','fast.bracket_2x4',
            'fast.bracket_se3_packed','fast.bracket_shrink','fast.bracket_r4_3x4','fast.bracket_r2_6x8','quant.bracket_se3','secant.secant_4','secant.secant_2','secant.secant_8','transfer.content_4','transfer.identity_4','shadow.reuse_4','shadow.zero_4',
            'query.half','query.quarter','query.quarter_plain','mass.mass4',
            'select.commit_top4','select.always_top4','select.special_top4']

def read(p):return json.loads(p.read_text())
def finished(policy,seq,rep='r1'):
    p=OUT/rep/policy/seq
    return any((p/m).exists() for m in ['metrics.json','gpu.failed','cpu.failed'])
def wait(jobs):
    while not all(finished(*j) for j in jobs):time.sleep(30)
def measures(folder):
    p=read(folder/'metrics.json')
    t=np.load(folder/'forward_seconds.npy')
    return dict(**p['pose'],fps=len(t)/t.sum(),f1=p.get('dense',{}).get('geometry_sim3_icp',{}).get('f1_05_percent'),
                nn=len(t))
def compare(v,seq,rep='r1'):
    path=OUT/rep/v/seq
    if not (path/'metrics.json').exists():return None
    ref=OUT/rep/'native'/seq
    if not (ref/'metrics.json').exists():ref=BASE/seq/'lingbot2'
    b,m=measures(ref),measures(path)
    assert b['nn']==m['nn']
    return dict(ate=m['ate_m']/b['ate_m'],tr=m['rpe_translation_m']/b['rpe_translation_m'],
                rot=m['rpe_rotation_deg']/b['rpe_rotation_deg'],speed=m['fps']/b['fps'],
                f1_drop=0 if m['f1'] is None else b['f1']-m['f1'])
def pass_quality(x):
    return x is not None and x['ate']<=1.05 and x['tr']<=1.10 and x['rot']<=1.15 and x['f1_drop']<=1
def insert(lines):
    p=HERE/'queue.tsv'
    s=p.read_text()
    anchor='# promotion\n'
    assert anchor in s
    new=[x for x in lines if x not in s.splitlines()]
    tmp=p.with_suffix('.new')
    tmp.write_text(s.replace(anchor,anchor+'\n'.join(new)+'\n'))
    tmp.replace(p)
def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False))

def main():
    wait([(v,'kitti/09') for v in CANDIDATES])
    dev={v:compare(v,'kitti/09') for v in CANDIDATES}
    shortlist=sorted([v for v in dev if pass_quality(dev[v]) and dev[v]['speed']>1.05],key=lambda v:-dev[v]['speed'])[:3]
    save('shortlist.json',dict(choices=shortlist,development_kitti09=dev))
    if not shortlist:
        save('freeze.json',dict(status='no_candidate_passed',stage='development_kitti09'));return
    jobs=[('native','kitti/09','r2'),('native','7scenes/office','r1')]
    for v in shortlist:
        jobs+=[(v,'7scenes/office','r1'),(v,'kitti/09','r2')]
    insert([' '.join(j) for j in jobs])
    wait(jobs)
    repeat={v:compare(v,'kitti/09','r2') for v in shortlist}
    office={v:compare(v,'7scenes/office') for v in shortlist}
    passed=[v for v in shortlist if pass_quality(repeat[v]) and pass_quality(office[v]) and
            min(repeat[v]['speed'],office[v]['speed'])>1.03]
    if not passed:
        save('freeze.json',dict(status='no_candidate_passed',stage='indoor_and_repeat',repeat=repeat,office=office));return
    pick=max(passed,key=lambda v:(repeat[v]['speed']*office[v]['speed']*dev[v]['speed'])**(1/3))
    save('freeze.json',dict(status='frozen',policy=pick,repeat=repeat,office=office,
         rule='fastest geometric mean in eligible dev runs, before viewing remaining sequences for this decision'))
    insert([f'{pick} {dataset}/* r1' for dataset in ('kitti','7scenes','vbr')])
if __name__=='__main__':main()
