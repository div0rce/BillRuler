"""OpenCV DIS dense flow against the scan. No new dependency. DIS_FIT=plane uses one homography."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import flowtrack as f
import cv2 as cv, numpy as np
dis=cv.DISOpticalFlow_create({'fast':cv.DISOPTICAL_FLOW_PRESET_FAST,'medium':cv.DISOPTICAL_FLOW_PRESET_MEDIUM}[os.getenv('DIS','medium')])
def match(ref,flat,colour):
    fwd=dis.calc(ref,flat,None); after=f.SPOTS+f.sample(fwd)
    bwd=dis.calc(flat,ref,None)
    back=cv.remap(bwd,after[:,:1].astype('f'),after[:,1:].astype('f'),cv.INTER_LINEAR).reshape(-1,2)
    return after,(np.linalg.norm(after+back-f.SPOTS,axis=1)<1).astype('f')
class Tracker(f.Tracker):
    match=staticmethod(match); fit=staticmethod(f.one_plane if os.getenv('DIS_FIT')=='plane' else f.per_corner)
