"""One refine pass while following, plus One Euro filtering instead of stabilize(). No new library.
dt is fixed at 1/30 because the arena has no clock; a live app must pass the real frame time."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import flowtrack as f
import numpy as np; from euro import OneEuro
class Tracker(f.Tracker):
    passes=2; e=None; from_raw=os.getenv('RAW','1')=='1'
    def smooth(s,old,new):
        if not new: s.e=None; return new
        if s.e is None or not old: s.e=OneEuro(.5,.5)
        c=np.float32(s.e(new[1])); return f.cv.getPerspectiveTransform(c,f.b.bill_plane),c,new[2]
