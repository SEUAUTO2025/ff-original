"""Equal original landmark identities and, independently, equal 4x3 source-image counts."""
import argparse,hashlib,json,time
import cv2,numpy as np
from shared import Anchor,Video,OUT,lk,pnp,rangle,save
from pathlib import Path
CASES=[('kitti/07','handoff/live/kitti-07/r0/8-stock'),('kitti/10','bracket/test/kitti-10/age4'),
       ('7scenes/redkitchen','confirm/7scenes-redkitchen/r0/8-stock'),('7scenes/fire','handoff/live/7scenes-fire/r0/8-stock'),
       ('vbr/campus_train1_processed_aligned','confirm/vbr-campus_train1_processed_aligned/r0/8-stock'),
       ('vbr/pincio_train0_processed_aligned','handoff/live/vbr-pincio_train0_processed_aligned/r0/8-stock')]
ARMS=['direct_full','direct_id','relay_id','direct_cell','relay_cell']
def lock():
    rec=dict(dev='kitti/02 selected plain relay; no new fitting',cases=CASES,calls=2,max_segments=26,
        identity='At every original ordinary-frame attempt, use the previous causal relay survivors as shared original landmark IDs. Compare root RGB→current with preceding RGB→current. A second arm uses only these same-ID points remaining in the same 4x3 spatial cell in root and previous images, capping each such cell at 16 root-ranked points in both queries. It gives identical source-image occupancy as well as identical 3D features. A direct-root full-corner run disentangles the effect of count. All queries same stock 21x21/L3, 18 iters and finish threshold, same original depth grid, K and RANSAC, same image order, 2 repetitions in opposite order after two warmup calls. True full prior and true mandatory schedule never change. Independent KITTI10 uses Age4 ordinary frames; the other five cases use Age8. Weight scenes equally.',
        primary='On ordinary frames at all executed ages require geometric mean LK+PnP wall ratio <=.90 for same IDs and strict cells, <=.95 in every domain, at least 3 scenes independently faster, margin in pose/coverage acceptance no worse than -2pp macro and -5pp per domain, and common-accepted relative GT rotation/translation RMS ratios <=1.05 macro. If these pass, recheck using two OpenCV threads; only then consider true single-GPU timing at queue end. Time only actual ordinary matching calls incl memory/indexing in query, excluding shared decodes/corner init and dense splat; no offline speed extrapolation called FPS.',
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());p=OUT/'point_control_locked.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(rec))
    else:p.write_text(json.dumps(rec,indent=2))
def cells(uv):
    return np.clip((uv[:,0]*4/512).astype(int),0,3)+4*np.clip((uv[:,1]*3/288).astype(int),0,2)
def cell_ids(a,ids,last):
    c=cells(a.xy[ids]);z=cells(last);k=np.arange(len(ids))
    pick=np.sort(np.concatenate([k[(c==i)&(z==i)][:16] for i in range(12)]))
    assert np.array_equal(np.bincount(c[pick],minlength=12),np.bincount(z[pick],minlength=12))
    return pick
def get_jobs(v,limit=26):
    seg=[];anchor=7;tent=[]
    for t in range(8,len(v.actions)):
        action=v.actions[t]
        if action in ('fallback','match'):tent.append(t)
        if action!='match':
            if anchor>=32 and tent:seg.append((anchor,tent))
            anchor=t;tent=[]
    if anchor>=32 and tent:seg.append((anchor,tent))
    choose=np.linspace(0,len(seg)-1,min(limit,len(seg))).round().astype(int)
    return [seg[i] for i in choose]
def query(a,frame,old,q,ids,t):
    wall=time.perf_counter_ns();cpu=time.thread_time_ns()
    uv,ok=lk(old,frame,q)
    elapsed_lk=(time.perf_counter_ns()-wall)*1.e-6;cpu_lk=(time.thread_time_ns()-cpu)*1.e-6
    wall=time.perf_counter_ns();cpu=time.thread_time_ns();ok_ids=ids[ok];xy=uv[ok]
    T,n=pnp(np.ascontiguousarray(a.xyz[ok_ids]),np.ascontiguousarray(xy),a.k,11283+t*37+a.i)
    pn=(time.perf_counter_ns()-wall)*1.e-6;cpu_pn=(time.thread_time_ns()-cpu)*1.e-6
    return T,n,ok_ids,xy,np.array([elapsed_lk,pn,cpu_lk,cpu_pn])
def run(threads):
    lock();cv2.setNumThreads(threads);rows=[]
    for si,(seq,src) in enumerate(CASES):
        v=Video(seq,src);jobs=get_jobs(v)
        a=Anchor(v,jobs[0][0]);all_ids=np.arange(len(a.xy))
        for _ in range(2):query(a,v.gray(jobs[0][1][0]),a.im,a.xy,all_ids,jobs[0][1][0])
        for j,(start,events) in enumerate(jobs):
            a=Anchor(v,start);ids=np.arange(len(a.xy));base=ids.copy();prev=a.im;last=a.xy.copy()
            for t in events:
                b=v.gray(t);sub=cell_ids(a,ids,last)
                args=dict(direct_full=(a.im,a.xy,base),direct_id=(a.im,a.xy[ids],ids),relay_id=(prev,last,ids),
                          direct_cell=(a.im,a.xy[ids[sub]],ids[sub]),relay_cell=(prev,last[sub],ids[sub]))
                ofs=(si+j+t)%len(ARMS);order=ARMS[ofs:]+ARMS[:ofs];timers={m:[] for m in ARMS};results={}
                for m in order+list(reversed(order)):
                    T,count,ok_ids,xy,elapsed=query(a,b,*args[m],t);timers[m].append(elapsed);results[m]=(T,count,ok_ids,xy)
                for m in ARMS:
                    T,count,useid,uv=results[m];ms=np.mean(timers[m],axis=0);cov=np.nan;rot=np.nan;tr=np.nan
                    if T is not None:
                        cov=a.coverage(T,4);gt=np.linalg.solve(v.gt[t],v.gt[start]);tr=np.linalg.norm(v.native_scale*T[:3,3]-gt[:3,3]);rot=rangle(gt[:3,:3].T@T[:3,:3])
                    rows.append(dict(scene=seq,anchor=start,frame=t,age=t-start,actual=v.actions[t],arm=m,points=len(args[m][2]),matches=len(useid),inliers=count,pnp=int(T is not None),cov=cov,accepted=int(cov>=.8),tr=tr,rot=rot,lk_ms=ms[0],pnp_ms=ms[1],wall_ms=ms[0]+ms[1],lk_cpu_ms=ms[2],pnp_cpu_ms=ms[3],cpu_ms=ms[2]+ms[3]))
                ids,last=results['relay_id'][2:4];prev=b
        print(seq,len(jobs),sum(len(x[1]) for x in jobs),flush=True)
    save(OUT/(f'point_control_t{threads}.csv'),rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);a=p.parse_args();run(a.threads)
