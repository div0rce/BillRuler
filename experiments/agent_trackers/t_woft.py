"""Official WOFT code and weights (CC BY-NC-SA); only 'cuda' -> DEV changed.
WOFT_CFG=WOFT|WOFT_downscale_2x|_3x|_4x.  TEMPLATE=first: template is the first frame, as published.
TEMPLATE=scan: template is the clean scan on a canvas, pre-warped from the SIFT start."""
import os,sys; H_=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H_,H_+'/woft_mps']; import flowtrack as f
import cv2 as cv, numpy as np, torch
from pathlib import Path
from pytracking.utils.config import load_config
torch.set_grad_enabled(False)
b=f.b; C=load_config(Path(H_)/f"woft_mps/pytracking/configs/{os.getenv('WOFT_CFG','WOFT_downscale_3x')}.py"); C.flow_config.padding_mode='RAFT'
T=C.tracker_class(C); SCAN=os.getenv('TEMPLATE')=='scan'
Q=np.float32([[100,75],[700,75],[700,330],[100,330]])   # bill on the canvas
canvas=np.full((450,800,3),128,np.uint8); canvas[75:330,100:700]=cv.resize(cv.imread(f.HERE+'/../arena/dollar.jpg'),(600,255),interpolation=cv.INTER_AREA)
class Tracker:
    q=None
    def update(s,im):
        if s.q is None:
            d=b.detect(im,None,strict=True)
            if not d: return
            s.q=Q if SCAN else np.float32(d[1]); m=np.zeros(im.shape[:2],np.uint8); cv.fillConvexPoly(m,s.q.astype(int),255)
            T.init(canvas if SCAN else im,m)
            if SCAN:
                k=C.downscale_inputs or 1; T.last_good_H2init=T.prev_H2init=cv.getPerspectiveTransform(np.float32(d[1])/k,Q/k)
            else: return s.q
        G=T.track(im)[0]
        return cv.perspectiveTransform(s.q[None],np.linalg.inv(G))[0]
