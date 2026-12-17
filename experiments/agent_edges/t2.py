import cv2;cv2.setNumThreads(2)
from try_ import *
import edge_tracker as et,time,pickle
from run import NEW
src=open('edge_tracker.py').read()
base={}
for n in T:
    G=arena.FR[n][6:] if n=='hard' else arena.FR[n];best=None
    for g in G[:6]:
        f=b.detect(g,strict=True)
        if f and (best is None or et.print_match(g,f[1])>et.print_match(g,best[1])):best=f
    r=best
    for g in G[:8]: r=b.stabilize(r,b.locate(g,r))
    base[n]=(np.mean(G,0).round().astype(np.uint8),np.float64(r[1]))
pickle.dump(base,open('base.pkl','wb'))
for lo in ('(.03, .14)','(.02, .10)','(.02, .07)'):
  for sh in ('(.04, .25)','(.04, .16)','(.02, .12)'):
    m={'__file__':et.__file__,'__name__':'x'};exec(src.replace('(.03, .14)',lo).replace('(.04, .25)',sh),m)
    for n,(im,c) in base.items():
        S,G=m['cut_strips'](im,c);e=[m['find_edge'](*z) for z in zip(S,G)]
        P=np.array([m['cross'](e[2*i][0],e[2*i+1][0]) for i in range(4)]);w=np.array([np.clip((min(e[2*i][1],e[2*i+1][1])-.03)/.04,0,1) for i in range(4)])[:,None]
        print(lo,sh,n,'raw',np.linalg.norm(P-NEW[n],axis=1).round(1),'blend',np.linalg.norm(c+w*(P-c)-NEW[n],axis=1).round(1),'print',np.linalg.norm(c-NEW[n],axis=1).round(1),[round(float(x[1]),2) for x in e])
im,c=base['earlier'];s=time.perf_counter()
for _ in range(50):S,G=et.cut_strips(im,c)
a=time.perf_counter()
for _ in range(50):et.find_edge(S[0],G[0])
z=time.perf_counter();print('cut ms',(a-s)*20,'find_edge ms',(z-a)*20)
