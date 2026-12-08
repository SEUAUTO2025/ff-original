"""One model's dataset sequence metrics: static SVG and self-contained interactive HTML."""
import argparse
import base64
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


METRICS = [('ate_m', 'ATE RMSE (m)'), ('rpe_translation_m', 'Translation RPE RMSE (m)'),
           ('rpe_rotation_deg', 'Rotation RPE RMSE (deg)')]
COLORS = ['#2563eb', '#059669', '#d97706']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', required=True)
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    source, dest = Path(args.input_dir), Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    data = json.loads((source/'summary.json').read_text())
    state = json.loads((source/'state.json').read_text())
    retention = data.get('parameters', {}).get('policy', {}).get('min_track_ratio')
    retention_note = '' if retention is None else f' | retention {retention:.0%}'
    dataset = data.get('parameters', {}).get('dataset', 'kitti')
    sequences = data['expected_sequences']
    rows = {row['sequence']: row for row in data['rows']}
    common = None
    comparison_path = source/'comparison.json'
    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text())
        item = comparison.get('models', {}).get(data['model'])
        if item and item.get('run_key') == data['run_key']:
            common = dict(sequences=comparison['common_successful_sequences'], metrics=item['metrics'])
    common_note = ''
    if common:
        common_note = f'Common {len(common["sequences"])} successful sequences only: '+ ' | '.join(
            f'{label} = {common["metrics"][key]:.6f}' for key, label in METRICS)
    for row in rows.values():
        if not all(np.isfinite(row[k]) for k, _ in METRICS):
            raise ValueError('Non-finite completed metric')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, (key, label), color in zip(axes, METRICS, COLORS):
        values = [rows[s][key] if s in rows else np.nan for s in sequences]
        ax.bar(np.arange(len(sequences)), values, color=color)
        ax.set_xticks(np.arange(len(sequences)), [s.replace('_processed_aligned', '') for s in sequences], rotation=45 if dataset != 'kitti' else 0, ha='right' if dataset != 'kitti' else 'center')
        ax.set(xlabel=dataset+' sequence', ylabel=label, title=label)
        ax.grid(axis='y', alpha=.2)
        ax.set_ylim(0, max([rows[s][key] for s in sequences if s in rows], default=1)*1.15 or 1)
        if not rows:
            ax.text(.5, .5, 'Waiting for completed sequences', ha='center', transform=ax.transAxes)
    fig.suptitle(data['model']+' | A4 '+data.get('parameters', {}).get('policy', {}).get('flow_method', 'lk')+'/PnP'+retention_note+' | Sim(3) | '+str(len(rows))+'/'+str(len(sequences))+
                 ('\n'+common_note if common_note else ''), fontsize=11)
    svg = dest/'metrics.svg'; fig.savefig(svg); plt.close(fig)
    # The interactive chart uses the same values, order, units and colours as the SVG.
    # Hover reveals exact values; wheel zoom and pointer dragging change the viewport.
    encoded = base64.b64encode(svg.read_bytes()).decode()
    payload = json.dumps(dict(data=data, state=state, metrics=METRICS, colors=COLORS, common=common), ensure_ascii=False).replace('</', '<\\/')
    template = '''<!doctype html><html><meta charset="utf-8"><style>
body{font:14px system-ui;margin:20px;color:#172033;background:#f8fafc}h2{margin-bottom:6px}
button{padding:7px 14px;margin:4px;border:1px solid #cbd5e1;background:white;border-radius:6px;cursor:pointer}
.charts{display:grid;grid-template-columns:repeat(3,minmax(240px,1fr));gap:12px}.panel{background:white;padding:12px;border-radius:10px}
svg{width:100%;touch-action:none;cursor:grab}.tip{position:fixed;display:none;background:#172033;color:white;padding:8px;border-radius:6px;pointer-events:none}
table{border-collapse:collapse;width:100%;background:white;margin-top:18px}td,th{padding:8px;text-align:right;border-bottom:1px solid #e2e8f0}td:first-child,th:first-child{text-align:left}
#static{display:none;width:100%}.note{color:#526277}#failures{color:#b91c1c}
</style><h2 id="title"></h2><div id="status" class="note"></div>
<p id="common"></p>
<p class="note">Sim(3) trajectory alignment. Adjacent-frame RPE. Hover for exact values; wheel to zoom; drag to pan. Missing sequences are not zero.</p>
<button id="toggle">Static / interactive</button><button id="reset">Reset zoom</button>
<div class="charts" id="charts"></div><img id="static" src="data:image/svg+xml;base64,__SVG__"><div class="tip" id="tip"></div>
<div id="failures"></div><table id="table"></table><script>
const P=__DATA__, D=P.data, retention=D.parameters?.policy?.min_track_ratio;
document.getElementById('title').textContent=D.model+' · '+(D.parameters?.dataset||'kitti')+' A4'+(retention===undefined?'':' · retention '+(retention*100).toFixed(0)+'%');
document.getElementById('status').textContent=P.state.status+' — '+P.state.summary;
if(P.common)document.getElementById('common').textContent='共同完整成功序列（'+P.common.sequences.join(', ')+
 '）等权平均，仅代表该子集：'+P.metrics.map(([k,label])=>label+' = '+P.common.metrics[k].toFixed(6)).join(' | ');
const map=Object.fromEntries(D.rows.map(r=>[r.sequence,r])), labels=D.expected_sequences;
const tip=document.getElementById('tip'), NS='http://www.w3.org/2000/svg';
function node(tag,attrs,parent,text){const e=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;parent.appendChild(e);return e;}
for(let m=0;m<3;m++){
 const [key,label]=P.metrics[m],panel=document.createElement('div');panel.className='panel';document.getElementById('charts').appendChild(panel);
 const svg=node('svg',{viewBox:'0 0 400 360',role:'img','aria-label':label},panel);svg.dataset.default='0 0 400 360';
 node('text',{x:45,y:20,'font-size':14},svg,label);
 const vals=D.rows.map(r=>r[key]), max=vals.length?Math.max(...vals)*1.15||1:1;
 for(let j=0;j<=4;j++){let y=250-j*50;node('line',{x1:45,x2:390,y1:y,y2:y,stroke:'#e2e8f0'},svg);node('text',{x:40,y:y+4,'text-anchor':'end','font-size':10},svg,(j*max/4).toPrecision(3));}
 const bw=340/labels.length;
 labels.forEach((s,i)=>{const x=45+i*bw;node('text',{x:x+bw/2,y:270,'text-anchor':s.length>3?'end':'middle','font-size':10,transform:s.length>3?'rotate(-35 '+(x+bw/2)+' 270)':''},svg,s.replace('_processed_aligned',''));
  if(!map[s]){node('text',{x:x+bw/2,y:245,'text-anchor':'middle',fill:'#94a3b8'},svg,'—');return;}
  const v=map[s][key],rect=node('rect',{x:x+bw*.12,y:250-v/max*200,width:bw*.76,height:Math.max(1,v/max*200),fill:P.colors[m],tabindex:0},svg);
  const showTip=e=>{const box=rect.getBoundingClientRect();tip.style.display='block';tip.style.left=((e.clientX||box.x)+12)+'px';tip.style.top=((e.clientY||box.y)+12)+'px';tip.textContent=(D.parameters?.dataset||'kitti')+' '+s+' | '+label+': '+v.toPrecision(9);};
  rect.addEventListener('pointerenter',showTip);rect.addEventListener('pointermove',showTip);rect.addEventListener('focus',showTip);
  rect.addEventListener('blur',()=>tip.style.display='none');rect.addEventListener('pointerleave',()=>tip.style.display='none');node('title',{},rect,(D.parameters?.dataset||'kitti')+' '+s+' '+label+' '+v);
 });
 let view=[0,0,400,360],drag=null;const draw=()=>svg.setAttribute('viewBox',view.join(' '));
 svg.addEventListener('wheel',e=>{e.preventDefault();const z=e.deltaY>0?1.15:1/1.15;view=[view[0],view[1],Math.min(1200,Math.max(100,view[2]*z)),Math.min(900,Math.max(75,view[3]*z))];draw();},{passive:false});
 svg.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY,...view];svg.setPointerCapture(e.pointerId);});
 svg.addEventListener('pointermove',e=>{if(drag){view[0]=drag[2]-(e.clientX-drag[0])*view[2]/svg.clientWidth;view[1]=drag[3]-(e.clientY-drag[1])*view[3]/svg.clientHeight;draw();}});
 svg.addEventListener('pointerup',()=>drag=null);document.getElementById('reset').addEventListener('click',()=>{view=[0,0,400,360];draw();});
}
const table=document.getElementById('table');function row(items,head=false){const tr=document.createElement('tr');items.forEach(x=>{const td=document.createElement(head?'th':'td');td.textContent=x;tr.appendChild(td)});table.appendChild(tr)}
const failed=new Set((D.failures||[]).map(x=>x.sequence));
row(['Sequence',...P.metrics.map(x=>x[1])],true);labels.forEach(s=>row([s,...P.metrics.map(([k])=>map[s]?map[s][k].toPrecision(9):(failed.has(s)?'Tracking failed':'Pending / unavailable'))]));
if(D.macro)row(['Macro mean (all sequences)',...P.metrics.map(([k])=>D.macro[k].toPrecision(9))]);
if(P.common)row(['Common '+P.common.sequences.length+' successful sequences only',...P.metrics.map(([k])=>P.common.metrics[k].toPrecision(9))]);
document.getElementById('failures').textContent=(D.failures||[]).map(x=>(D.parameters?.dataset||'kitti')+' '+x.sequence+': '+x.reason).join(' | ');
document.getElementById('toggle').onclick=()=>{const s=document.getElementById('static'),c=document.getElementById('charts'),show=s.style.display!=='block';s.style.display=show?'block':'none';c.style.display=show?'none':'grid';};
</script></html>'''
    (dest/'metrics.html').write_text(template.replace('__SVG__', encoded).replace('__DATA__', payload), encoding='utf-8')
    (dest/'artifacts.json').write_text(json.dumps({'version': 1, 'artifacts': [
        {'id': 'metrics-static', 'title': dataset+' three metrics · static', 'kind': 'image', 'path': 'metrics.svg'},
        {'id': 'metrics-interactive', 'title': dataset+' three metrics · interactive', 'kind': 'html', 'path': 'metrics.html'}]}))


if __name__ == '__main__':
    main()
