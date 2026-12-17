# how often does the baseline start on a wrong half of the bill, does it heal, and does a per-quarter picture match reveal it?
from try_ import *
from run import NEW
def q(im,c):
    M=cv.getPerspectiveTransform(F,np.float32(c));fl=b.even(cv.warpPerspective(cv.cvtColor(im,6),M,b.FLAT,flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP))
    w,h=b.FLAT;return [round(float(np.corrcoef(fl[s].ravel(),b.flat_ref[s].ravel())[0,1]),2) for s in (np.s_[:h//2,:w//3],np.s_[:h//2,-w//3:],np.s_[h//2:,-w//3:],np.s_[h//2:,:w//3])]
for n in T:
  for lo,hi in ((.8,1.15),(.35,.5)):
    rng=np.random.default_rng(5);bad=0;heal=0;bq=[];gq=[]
    for s in range(25):
        im=arena.noisy(arena.FR[n][rng.integers(len(arena.FR[n]))],rng,lo,hi);r=b.locate(im,None)
        if r is None: print('none');continue
        e=np.linalg.norm(r[1]-NEW[n],axis=1).max();(bq if e>12 else gq).append(min(q(im,r[1])))
        if e>12:
            bad+=1;r0=r
            for _ in range(15):
                im=arena.noisy(arena.FR[n][rng.integers(len(arena.FR[n]))],rng,lo,hi);r=b.stabilize(r,b.locate(im,r)) or r
            heal+=np.linalg.norm(r[1]-NEW[n],axis=1).max()<12
    print(n,lo,'bad starts',bad,'/25 healed after 15 frames',heal,'quarter match bad',sorted(bq),'good min',min(gq),flush=True)
