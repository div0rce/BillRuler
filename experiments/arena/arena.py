"""Shared test. python arena.py your_module.py   (module defines class Tracker: update(bgr 800x450)->4x2 corners TL,TR,BR,BL in pixels, or None)
A fresh Tracker() is made per scene. Frames are real desk frames with realistic changes; truth is known up to ~3 px (paper corners read by eye)."""
import sys,glob,time,importlib.util,os
import cv2 as cv, numpy as np
D=os.path.dirname(os.path.abspath(__file__))
TRUTH={'hard':np.float32([[205,162],[549,295],[458,418],[82,252]]),'earlier':np.float32([[207,167],[563,300],[472,427],[89,262]])}
FR={n:[cv.imread(p) for p in sorted(glob.glob(f'{D}/frames/{n}_*.png'))] for n in TRUTH}
def noisy(im,r,lo=.8,hi=1.15): return np.clip(im*r.uniform(lo,hi)+r.normal(0,4,im.shape),0,255).astype(np.uint8)
def scenes():
    for n in TRUTH:
        F,T=FR[n],TRUTH[n]; r=np.random.default_rng(0); pick=lambda:F[r.integers(len(F))]
        yield n+' still',[(noisy(pick(),r),T) for _ in range(80)]
        yield n+' dark',[(noisy(pick(),r,.35,.5),T) for _ in range(40)]
        s=[]
        for i in range(60):
            a=np.sin(i/8)*45; M=cv.getRotationMatrix2D((400,225),a*.15,1+a*.002); M[:,2]+=[a,a*.4]
            s.append((noisy(cv.warpAffine(pick(),M,(800,450),borderMode=cv.BORDER_REFLECT),r),cv.transform(T[None],M)[0]))
        yield n+' moving',s
        s=[]
        for i in range(60):
            f=noisy(pick(),r)
            if 15<i<45: cv.ellipse(f,(int(80+i*11),330),(45,130),20,0,360,(120,150,200),-1)
            s.append((f,T))
        yield n+' hand',s
        yield n+' restarts',[(noisy(pick(),r,.4,1.1),T) for _ in range(25)]   # new Tracker every frame
def main(path):
    sp=importlib.util.spec_from_file_location('cand',path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    print(f"{'scene':18s} lost  wrong>10px  jumps>5px  maxjump  err_med  err_max  wobble  ms")
    for name,seq in scenes():
        t=m.Tracker(); C=[]; ms=[]
        for im,_ in seq:
            if 'restarts' in name: t=m.Tracker()
            s=time.time(); c=t.update(im); ms.append((time.time()-s)*1000); C.append(None if c is None else np.float32(c).reshape(4,2))
        resid=[None if c is None else c-g for c,(_,g) in zip(C,seq)]; e=np.array([np.linalg.norm(x,axis=1).max() for x in resid if x is not None])
        j=np.array([np.abs(a-b).max() for a,b in zip(resid,resid[1:]) if a is not None and b is not None]); ok=[x for x in resid if x is not None]
        if not len(e): print(f'{name:18s} {len(seq):3d} ALL LOST'); continue
        print(f"{name:18s} {sum(x is None for x in resid):3d}   {(e>10).sum():3d}/{len(e):3d}    {(j>5).sum():3d}     {j.max() if len(j) else 0:6.1f}   {np.median(e):6.1f}  {e.max():6.1f}  {np.std(ok,0).max():6.2f}  {np.median(ms):4.0f}",flush=True)
if __name__=='__main__': main(sys.argv[1])
