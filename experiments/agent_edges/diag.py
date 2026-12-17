from try_ import *
import edge_tracker as et,time
from run import NEW
for n in T:
    t=et.Tracker();rng=np.random.default_rng(1);O=[];P=[];F_=arena.FR[n]
    for q in range(60):
        im=arena.noisy(F_[rng.integers(len(F_))],rng);O.append(t.update(im));P.append(t.print.r[1])
    O=np.array(O);P=np.array(P)
    s=time.time();c=np.float64(P[-1])
    for _ in range(20):
        S,G=et.cut_strips(im,c);e=[et.find_edge(*z) for z in zip(t.average,G)]
    ms=(time.time()-s)*50
    print(n,'print',np.linalg.norm(P[-1]-NEW[n],axis=1).round(1),'paper',np.linalg.norm(O[-1]-NEW[n],axis=1).round(1),'first',np.linalg.norm(O[0]-NEW[n],axis=1).round(1),'scores',[round(float(x[1]),3) for x in e],'maxstep',np.abs(np.diff(O,axis=0)).max((0,2)).round(2),'ms %.1f'%ms)
    c=np.float64(P[-1]);sc=[float(x[1]) for x in e]
    G=arena.FR[n][6:] if n=='hard' else arena.FR[n];m=np.median(G,0).astype(np.uint8)
    import clean
    L=[[(p[0],p[1]-p[0]) for p in (e[2*i][0],e[2*i+1][0])] for i in range(4)]
    clean.view(m,NEW[n],[(NEW[n],None,(0,0,255)),(P[-1],None,(0,200,0)),(O[-1],L,(255,120,0))],f'view_{n}.png')
