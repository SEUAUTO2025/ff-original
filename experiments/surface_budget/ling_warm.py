"""Read the exact last warm key camera without affecting the timed streaming sessions."""
from ling_exp import *
def main():
 weights=ROOT/'weight/lingbot-map-v2-base-streaming';m=load_model(weights/'model_weights.pt',config=weights/'config.json',device='cuda',compile=True,depth=True)
 for sn,st in CASES:
  seq=open_sequence('7scenes/'+sn);folder=OUT/f'{sn}_{st}'
  with m.create_stream(output_device='cuda') as stream:
   for j in [*range(8),15]:
    d=stream.online(m.prepare(str(seq.images[st+j])).to(m.device),persistent=True)
  z=sample(d['depth'][-1]);p=cp(d['poses_c2w'][-1]);save(folder/'warm.npz',warm_id=st+15,warm_pose=p,warm_z=z)
  if (folder/'full.npz').exists():
   with np.load(folder/'full.npz') as f: assert np.array_equal(f['warm_z'],z)
  print(sn,st,'warm pose',flush=True)
if __name__=='__main__':main()
