import time,sys,torch,numpy as np,resource
sys.path[:0]=['repos/co-tracker']
dev=sys.argv[1]; torch.set_grad_enabled(False)
def sync():
    if dev=='mps': torch.mps.synchronize()
def bench(n,f,k=12):
    f(); f(); sync(); T=[]
    for _ in range(k):
        s=time.perf_counter(); f(); sync(); T.append((time.perf_counter()-s)*1e3)
    print(f'{dev} {n:44s} min {min(T):7.1f} median {np.median(T):7.1f} ms',flush=True)
import torchvision.models as tm
from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
m=raft_small(weights=Raft_Small_Weights.DEFAULT).eval().to(dev)
for (w,h) in ((480,208),(320,136),(800,448)):
    a,b=(torch.rand(1,3,h,w,device=dev) for _ in 'ab')
    for it in (12,6,4): 
        if w!=480 and it!=6: continue
        bench(f'RAFT-small {w}x{h} it{it}',lambda:m(a,b,num_flow_updates=it))
r50=tm.resnet50(weights=None).eval().to(dev); r34=tm.resnet34(weights=None).eval().to(dev)
x=torch.rand(1,3,255,255,device=dev); y=torch.rand(1,3,127,127,device=dev)
bench('HDN lower bound: 2x ResNet50@255 + ResNet34@127',lambda:(r50(x),r50(x),r34(y)))
from cotracker.predictor import CoTrackerOnlinePredictor
c=CoTrackerOnlinePredictor(checkpoint='weights/cotracker3_online.pth').eval().to(dev)
v=torch.rand(1,16,3,450,800,device=dev)*255
q=torch.cat([torch.zeros(64,1),torch.rand(64,2)*400],1)[None].to(dev)
def ct(): c(video_chunk=v,is_first_step=True,queries=q); return c(video_chunk=v)[0].sum()
bench(f'CoTracker3 online 16-frame window, 64 pts (step={c.step})',ct,4)
