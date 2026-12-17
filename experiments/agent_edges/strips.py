# unrolled border: for each side, rows = perpendicular offset in px (outside up), columns along side. shows colour and B/R
import sys;sys.path.insert(0,'../arena')
import cv2 as cv,numpy as np,arena,baseline_bill as b
for n in arena.FR:
    r=None
    for f in arena.FR[n][8:] or arena.FR[n]: r=b.stabilize(r,b.locate(f,r))
    f=np.mean(arena.FR[n][6:],0).astype('f'); C=r[1]; out=[]
    for i,nm in enumerate(['top','right','bottom','left']):
        a,c=C[i],C[(i+1)%4]; d=(c-a)/np.linalg.norm(c-a); o=np.array([d[1],-d[0]])  # outward
        t=np.linspace(0,1,200)[None,:,None]; off=np.arange(16,-16,-.5)[:,None,None]
        P=np.float32(a+t*(c-a)+off*o)
        S=cv.remap(f,P,None,1)
        ra=S[...,0]/(S[...,2]+8)
        mk=lambda x:cv.resize(cv.cvtColor(np.uint8(np.clip((x-x.min())/np.ptp(x)*255,0,255)),8),None,fx=4,fy=4)
        sc=np.vstack([cv.resize(np.uint8(S),None,fx=4,fy=4),mk(S[...,0]),mk(ra)])
        cv.putText(sc,n+' '+nm,(5,20),0,.6,(0,0,255),1)
        for k in range(3): sc[k*256+128]=(0,0,255)
        out.append(sc)
    cv.imwrite(f'strip_{n}.png',np.vstack([np.hstack(out[:2]),np.hstack(out[2:])]))
