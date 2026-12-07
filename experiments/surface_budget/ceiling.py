"""Hold pose and ordinary-frame decisions fixed. Compare actual crop vs hypothetical full teacher pixels on the same crop.
GT-selected oracle is only a diagnostic. Denominator is ALL novel GT rays on matched frames."""
from score_common import *
def run(policy,match,full,gt,scene,start,summary):
  a,b,f=[read(p) for p in (policy,match,full)]
  get=lambda v:raster(value(v,'z','depth'))
  # Each policy infers from same stream; ensure direct matched IDs.
  for v in [b,f]:np.testing.assert_array_equal(v['ids'],a['ids'])
  ind=np.searchsorted(gt['ids'],a['ids']);d=raster(gt['depth'])[ind];m=raster(gt['mask'])[ind]==2
  tracked=np.asarray(b['tracked']).reshape(-1).astype(bool);m &= tracked[:,None,None]
  sa=summary['metric_scale']; n=int(m.sum())
  def hit(v):
   z=get(v);c=value(v,'support','conf','confidence')
   return (z>0)&np.isfinite(z)&(abs(z*sa-d)<=.05)&(np.ones_like(z,dtype=bool) if c is None else raster(c)>0)
  h0=hit(b); ht=hit(f); h=hit(a)
  roi=raster(value(a,'roi','roi_mask')).astype(bool)
  # Max derivable positive gain under replacing the selected rectangle with native teacher,
  # also keeping all not improved pixels (optimistic). Shows what the crop pathway fails to realize.
  delta=(ht.astype(float)-h0)*m
  active=(roi.sum((1,2))>0) & tracked
  def sum_windows(img,hh,ww):
   s=np.pad(img,((1,0),(1,0))).cumsum(0).cumsum(1)
   return s[hh:,ww:]-s[:-hh,ww:]-s[hh:,:-ww]+s[:-hh,:-ww]
  allg=0; crops=[]
  for i in np.flatnonzero(active):
   y,x=np.where(roi[i]);hh=int(y.max()-y.min()+1);ww=int(x.max()-x.min()+1)
   if hh*ww!=len(y):continue
   crops.append([hh,ww]);allg+=max(0,float(sum_windows(delta[i],hh,ww).max()))
  if not n:return dict(n=0)
  return dict(n=n,frames=int(tracked.sum()),active=int(active.sum()),crop_shapes=list({tuple(x) for x in crops}),raw_matching_hit=100*(h0&m).sum()/n,actual_hit=100*(h&m).sum()/n,full_native_hit=100*(ht&m).sum()/n,roi_covers_novel=100*(roi&m).sum()/n,ideal_full_substitution_gain_pp=100*delta[roi].sum()/n,oracle_rect_full_substitution_gain_pp=100*allg/n)
