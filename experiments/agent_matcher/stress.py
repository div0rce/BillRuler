"""Many independent starts, with what each stage does. Also turned bills and frames without a bill."""
import sys,time; sys.path.insert(0,'../arena')
import numpy as np,cv2 as cv,arena; cv.setNumThreads(2)
import matcher as m
b=m.b; N=int(sys.argv[1])
def run(label,frames,f):
    e=[];ms=[]
    for im,T in frames:
        t=time.time(); r=f(im); ms.append(time.time()-t); e.append(np.nan if r is None else np.linalg.norm(r[1]-T,axis=1).max())
    e=np.array(e); print(f'{label:34s} none {np.isnan(e).sum():3d}  wrong>12px {(e>12).sum():3d}/{len(e)}  max {np.nanmax(e) if (~np.isnan(e)).any() else 0:7.1f}  ms {np.median(ms)*1000:.0f}',flush=True)
F={'sift':lambda im:b.detect(im,strict=True),'xfeat no check':lambda im:m.find(im,False),'xfeat':m.find}
for n in arena.TRUTH:
    r=np.random.default_rng(7); fr=[(arena.noisy(arena.FR[n][r.integers(len(arena.FR[n]))],r,.4,1.1),arena.TRUTH[n]) for _ in range(N)]
    for k,f in F.items(): run(f'{n} {k}',fr,f)
    tu=[]
    for im,T in fr[:24]:
        a=r.uniform(0,360); M=cv.getRotationMatrix2D((400,225),a,.8); M[:,2]+=[400-400,0]
        c=T.mean(0); q=M[:,:2]@c+M[:,2]; M[:,2]+=[400,225]-q
        tu.append((cv.warpAffine(im,M,(800,450)),cv.transform(T[None],M)[0]))
    for k in ('sift','xfeat'): run(f'{n} turned {k}',tu,F[k])
    no=[]
    for im,T in fr[:15]:
        x=im.copy(); cv.fillConvexPoly(x,np.int32(T+(T-T.mean(0))*.15),(90,110,130)); no.append((x,T))
    for k in ('sift','xfeat'): run(f'{n} no bill {k}',no,F[k])
