"""Untuned, sealed-background validation of causal Key4 refresh policies."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import audit_fixed_route
OUT = ROOT/'outputs/key4_effect_round/confirm'
CLOCK = ROOT/'outputs/key4_effect_round/route_selected.json'
DATA = ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
SEQS=('kitti/10','7scenes/pumpkin','vbr/campus_train1_processed_aligned')
START=159; LENGTH=96

def dump(p, d):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)); tmp.replace(p)

def run(model):
 from extract import run as extract
 from live_batch import run_clip
 from route import Clip
 conf_text=CLOCK.read_bytes(); sig=hashlib.sha256(conf_text).hexdigest(); conf=json.loads(conf_text)
 OUT.mkdir(exist_ok=True,parents=True)
 (OUT/'pairs').mkdir(exist_ok=True);(OUT/'timing').mkdir(exist_ok=True)
 print('CONFIRM_START frozen config',sig,flush=True)
 rows=[]
 for seq in SEQS:
  tag=seq.replace('/','-')+'_'+str(START)
  mp=DATA/seq/'manifest.json'
  f=OUT/'pairs'/(tag+'.npz'); dst=OUT/'timing'/(tag+'.json')
  assert hashlib.sha256(CLOCK.read_bytes()).hexdigest()==sig, 'Policy changed in confirmation!'
  dump(OUT/'progress.json',dict(sequence=seq,phase='generating native reference and original Key4 pair scores',completed=len(rows),sequences=3,frozen_policy_sha256=sig))
  if not f.is_file():
   print('CONFIRM_PAIRS',seq,flush=True)
   extract(argparse.Namespace(output=f,manifest=mp,start=START,length=LENGTH,gap=12,eager=False),model=model)
  audit=audit_fixed_route(f,ROOT/'outputs/lingbot_key4_uniform320/results'/seq)
  assert audit['abs_pose_diff_max'] <= 1e-4 and all(audit[k]==0 for k in ('track_mismatches','anchor_mismatches','fallback_mismatches')),audit
  dump(OUT/f'{tag}.audit.json',audit)
  clip=Clip(f)
  scores={}
  for name,opts in [('fixed',{'family':'fixed'}),('tuned_clock',conf['clock_params']),('selected',conf['params']),('same_clock_no_coverage',{**conf['params'],'risk':0})]:
   vals=clip.run(opts)
   scores[name]={k:float(v) for k,v in zip(('ate_common_m','rpe_translation_m','rpe_rotation_deg','teacher_depth_absrel_pct','native_count','fallback_count'),vals)}
  dump(OUT/f'{tag}.replay.json',scores)
  print('CONFIRM fixed-vs-archived audit',seq,audit,'paired ablation',scores,flush=True)
  dump(OUT/'progress.json',dict(sequence=seq,phase='single GPU timing & closed-loop scoring',completed=len(rows),sequences=3,frozen_policy_sha256=sig))
  if not dst.is_file():
   run_clip(model,mp,START,LENGTH,f,dst,copy.deepcopy(conf))
  assert dst.is_file() and hashlib.sha256(CLOCK.read_bytes()).hexdigest()==sig
  sr=json.loads(dst.read_text())
  rows.append(dict(seq=seq,source=str(dst.relative_to(ROOT)),summary=sr['summary'],audit=audit,quality=scores))
  dump(OUT/'results.json',dict(frozen_policy_sha256=sig,clips=rows,complete=len(rows)==len(SEQS)))
 print('CONFIRM_DONE',len(rows),flush=True)
 from confirm_report import render
 render()
 dump(OUT/'progress.json',dict(phase='complete',completed=len(rows),sequences=3,frozen_policy_sha256=sig))
