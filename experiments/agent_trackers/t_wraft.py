"""WOFT's weighted RAFT as the flow step in the baseline's align(); weights replace the back-check. FIT=plane|corner, ITERS"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import t_woft as w; f=w.f
import cv2 as cv, numpy as np, torch
net=w.T.flower.net; D=os.getenv('DEV','mps'); N=int(os.getenv('ITERS',6))
def prep(g): return torch.from_numpy(cv.copyMakeBorder(g,0,208-f.H,0,0,cv.BORDER_REPLICATE)).to(D).float()[None,None].expand(1,3,-1,-1)
def match(ref,flat,colour):
    _,fl,_,_,wt=net(prep(ref),prep(flat),iters=N,test_mode=True)
    o=torch.cat([fl,torch.sigmoid(wt)],1)[0].permute(1,2,0).cpu().numpy().copy(); s=f.sample(o)
    return f.SPOTS+s[:,:2],s[:,2].astype('f')
class Tracker(f.Tracker): match=staticmethod(match); passes=1; fit=staticmethod(f.one_plane if os.getenv('RAFT_FIT')=='plane' else f.per_corner)
