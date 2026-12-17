import cv2;cv2.setNumThreads(2)
from clean import *
import edge_tracker as et,time,pickle
from run import NEW
base=pickle.load(open('base.pkl','rb'))
for n in NEW:
  for lab,lo,hi in (('lit',.8,1.15),('dark',.35,.5)):
    t=et.Tracker();g=np.random.default_rng(3);O=[];P=[];ms=[];raw=t.print.update;pt=[0]
    def timed(x):
        s=time.perf_counter();r=raw(x);pt[0]=time.perf_counter()-s;return r
    t.print.update=timed
    for q in range(90):
        im=arena.noisy(arena.FR[n][g.integers(len(arena.FR[n]))],g,lo,hi)
        s=time.perf_counter();u=t.update(im);ms.append((time.perf_counter()-s-pt[0])*1000);O.append(np.full((4,2),np.nan) if u is None else u);P.append(np.full((4,2),np.nan) if u is None else t.print.r[1])
    O=np.array(O);P=np.array(P);k=40
    f=lambda A:(np.linalg.norm(np.median(A[k:],0)-NEW[n],axis=1).round(1).tolist(),'std',A[k:].std(0).max().round(2),'max step',np.abs(np.diff(A[k:],axis=0)).max().round(2))
    print(n,lab,'PRINT',*f(P),'| PAPER',*f(O),'| added ms',np.median(ms[6:]).round(2),'first frames ms',np.round(ms[:6]),flush=True)
    if lab=='lit':
        m=base[n][0];view(m,NEW[n],[(NEW[n],None,(0,0,255)),(P[-1],None,(0,200,0)),(O[-1],None,(255,120,0))],f'result_{n}.png')
        q=cv.resize(m,None,fx=2,fy=2);[cv.polylines(q,[np.int32(A[-1]*2+1)],True,col,1,cv.LINE_AA) for A,col in ((P,(0,200,0)),(O,(255,120,0)))];cv.imwrite(f'outline_{n}.png',q[260:,120:1200])
# hide one corner (TR) after 45 frames: does the output hop?
for n in NEW:
    t=et.Tracker();g=np.random.default_rng(4);O=[];P=[]
    for q in range(110):
        im=arena.noisy(arena.FR[n][g.integers(len(arena.FR[n]))],g)
        if 45<=q<80: cv.circle(im,tuple(int(v) for v in NEW[n][1]),38,(120,150,200),-1)
        O.append(t.update(im)[1]);P.append(t.print.r[1][1])
    O=np.array(O);P=np.array(P);d=lambda A:np.abs(np.diff(A,axis=0)).max(1)[40:].max().round(2)
    D=np.linalg.norm(np.diff(O-P,axis=0),axis=1)[40:].max().round(2)
    print(n,'covered TR: biggest step print',d(P),'paper',d(O),'extra step from edge part',D,'err while covered print',np.linalg.norm(P[45:80]-NEW[n][1],axis=1).max().round(1),'paper',np.linalg.norm(O[45:80]-NEW[n][1],axis=1).max().round(1))
