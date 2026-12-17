import bill as F, cv2 as cv, numpy as np, os
mode=os.environ['V']; orig=cv.cvtColor
class C:                       # swap colour space used by learn/search only
    def __getattr__(s,k): return getattr(cv,k)
    def cvtColor(s,p,code):
        if code!=cv.COLOR_BGR2Lab: return orig(p,code)
        if 'blur' in mode: p=cv.GaussianBlur(p,(5,5),0)
        q=orig(p,code)
        if 'norm' in mode:
            q=q.astype('f'); g=float(mode[4:7])/np.maximum(q[...,:1],40); q[...,1:]=np.clip(128+(q[...,1:]-128)*g**POW,0,255)
        return q
POW=.5 if 'half' in mode else 1
F.cv=C()
