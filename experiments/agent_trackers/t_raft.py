"""torchvision RAFT-small against the scan, forward and backward in one batch.
DEV=mps|cpu, ITERS, PASSES, RAFT_FIT=plane"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import flowtrack as f
import cv2 as cv, numpy as np, torch
from torchvision.models.optical_flow import raft_small,Raft_Small_Weights
torch.set_grad_enabled(False)
D=os.getenv('DEV','mps'); N=int(os.getenv('ITERS',6)); net=raft_small(weights=Raft_Small_Weights.DEFAULT).eval().to(D)
def prep(g): return torch.from_numpy(cv.copyMakeBorder(g,0,208-f.H,0,0,cv.BORDER_REPLICATE)).to(D).float()[None].expand(3,-1,-1)/127.5-1
def match(ref,flat,colour):
    a,b=prep(ref),prep(flat)
    fl=net(torch.stack([a,b]),torch.stack([b,a]),num_flow_updates=N)[-1].permute(0,2,3,1).cpu().numpy()
    after=(f.SPOTS+f.sample(fl[0].copy())).astype('f')
    back=cv.remap(fl[1].copy(),after[:,:1],after[:,1:],cv.INTER_LINEAR).reshape(-1,2)
    return after,(np.linalg.norm(after+back-f.SPOTS,axis=1)<1.5).astype('f')
class Tracker(f.Tracker):
    match=staticmethod(match); passes=int(os.getenv('PASSES',1)); fit=staticmethod(f.one_plane if os.getenv('RAFT_FIT')=='plane' else f.per_corner)
