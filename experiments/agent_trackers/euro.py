"""One Euro filter (Casiez, Roussel, Vogel, CHI 2012) on the 8 corner numbers, against stabilize().
Tune on 'hard', judge on 'earlier'. Same raw align() corners go into every filter."""
import sys,os,numpy as np,itertools; import flowtrack as f; sys.path.insert(0,f.HERE+'/../arena')
class OneEuro:
    """mincut: cutoff when still (Hz). beta: how fast it opens up with speed. dt in seconds."""
    def __init__(s,mincut=1.,beta=.05,dcut=1.,dt=1/30): s.m,s.b,s.d,s.dt,s.x,s.v=mincut,beta,dcut,dt,None,0
    def a(s,c): r=2*np.pi*c*s.dt; return r/(r+1)
    def __call__(s,z):
        if s.x is None: s.x=z; return z
        s.v=s.v+s.a(s.d)*((z-s.x)/s.dt-s.v)
        speed=np.linalg.norm(s.v.reshape(4,2).mean(0))      # one speed for the whole bill, corners move together
        s.x=s.x+s.a(s.m+s.b*speed)*(z-s.x); return s.x
def stab():
    p=[None]
    def g(z):
        p[0]=f.b.stabilize(p[0],(None,np.float32(z),1.)); return p[0][1]
    return g
def score(F,raw,truth):
    out=np.array([F(z) for z in raw]); e=out-truth; c=e-e.mean(0)
    step=np.abs(np.diff(e,axis=0)).max((1,2)); v=np.diff(truth,axis=0,prepend=truth[:1]); den=(v*v).sum()
    lag=-(c*v).sum()/den if den else 0
    return e.std(0).max(),step.max(),np.linalg.norm(c,axis=2).max(1).mean(),lag
if __name__=='__main__':
    if not os.path.exists('raw.npz'):
        import arena; D={}
        for n,s in arena.scenes():
            if n.split()[1] not in('still','dark','moving'): continue
            r=f.b.detect(s[0][0],None,True); R=[]
            for im,_ in s: r=f.b.align(im,r[1],2) or r; R.append(r[1])
            D[n]=np.array(R); D[n+'|t']=np.array([t for _,t in s])
        np.savez('raw.npz',**D)
    D=np.load('raw.npz'); N=[k for k in D if '|' not in k]
    def table(tag,mk):
        for n in N: print(f'{tag:26s} {n:15s} wobble %.2f  maxstep %.2f  jitter+lag err %.2f  lag %.2f frames'%score(mk(),D[n],D[n+'|t']))
    table('none',lambda:lambda z:z); table('stabilize()',stab)
    best=[]
    for m,be in itertools.product((.3,.5,1,1.5,2,3),(.005,.01,.02,.05,.1,.2,.5,1,2,4)):
        r=[score(OneEuro(m,be),D[n],D[n+'|t']) for n in N if n.startswith('hard')]
        best.append((r[0][0]+r[1][0]+r[2][2],m,be))
    best.sort(); print('tuned on hard:',best[:4]); _,m,be=best[0]; table(f'OneEuro {m}/{be}',lambda:OneEuro(m,be))
