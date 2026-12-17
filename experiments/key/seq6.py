"""Drive the real run() loop with a fake camera: click key, hand lifts it, puts it at B (or takes it away)."""
import sys,importlib; from sim import *; import time; sys.path.insert(0,"SCRATCH/v6"); [sys.modules.pop(k,None) for k in ("bill","tracker","finder","edges","recover")]; from multiprocessing import Pool
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
def frames(i,keep):
    r=np.random.default_rng(1000+i); art=key_art(i,r.uniform(1.9,2.4)); m=['steel','steel','dark','brass'][i%4]; ba=bases[i%8].astype('f')
    pa,aa=spot(r,art); pb,ab=spot(r,art); ab=aa+((ab-aa+180)%360-180); s=1000+i
    mk=lambda p,a,l:place(ba,art,p,a,lift=l,metal=m); hd=lambda im,p,dy:hand(im,np.random.default_rng(s),to(Hi,[p])[0]+[0,dy])
    A,ea,_=mk(pa,aa,1); B,eb,_=mk(pb,ab,1); out=[]
    for t in range(8): out.append((A,ea))
    for t in range(8): out.append((hd(A,pa,260*(1-(t+1)/8)),ea))
    for t in range(16):
        u=(t+1)/17; p=np.array(pa)*(1-u)+np.array(pb)*u; out.append((hd(mk(p,aa*(1-u)+ab*u,1+.3*np.sin(np.pi*u))[0],p,0),None))
    for t in range(9): out.append((hd(B if keep else ba,pb,260*(t+1)/9),eb if keep else None))
    for t in range(18): out.append((B,eb) if keep else (ba,None))
    return [(sensor(im,r,.01),e) for im,e in out],r
def one(a):
    i,mod,keep=a; cv.setNumThreads(2); F=importlib.import_module(mod); fr,r=frames(i,keep); P0=45; fr=[(sensor(fr[0][0],r,.005),fr[0][1]) for _ in range(P0)]+fr; st={'n':-1,'cb':None}; log=[]
    class Cam:
        def read(s): time.sleep(max(0,st.get('t',0)+.033-time.time())); st['t']=time.time(); st['n']+=1; return (st['n']<len(fr)), fr[min(st['n'],len(fr)-1)][0]
        def release(s): pass
    class C:
        def __getattr__(s,k): return getattr(cv,k)
        VideoCapture=staticmethod(lambda *_:Cam()); namedWindow=imshow=destroyAllWindows=staticmethod(lambda *_:None)
        setMouseCallback=staticmethod(lambda t,f:st.update(cb=f)); getWindowProperty=staticmethod(lambda *_:1)
        @staticmethod
        def waitKey(*_):
            if st['n']==P0+6:
                for q in to(Hi,fr[0][1])+r.normal(0,1.2,(2,2)): st['cb'](cv.EVENT_LBUTTONDOWN,int(round(q[0])),int(round(q[1])),0,None)
            return ord('q') if st['n']>=len(fr)-1 else -1
    old=F.render
    def ren(photo,res,top,clicks,boxes,*ed):
        e=fr[st['n']][1]; v='lost'
        if len(clicks)==2 and res: 
            g=to(Ht,to(np.linalg.inv(res[0]),clicks)); d=9 if e is None else min(np.linalg.norm(q-e,axis=1).max() for q in (g,g[::-1])); v=float(d)
        log.append(v); return old(photo,res,top,clicks,boxes,*ed)
    F.Camera=lambda *_:Cam(); F.cv=C(); F.render=ren; F.run('camera'); F.render=old; F.cv=cv
    return log[P0:]
if __name__=='__main__':
    N=int(sys.argv[1])
    with Pool(1) as p:
        for mod in sys.argv[2:]:
            for keep in (True,False):
                L=p.map(one,[(i,mod,keep) for i in range(N)],chunksize=1); E=[l[-16:] for l in L]
                last=[l[-1] for l in L]; w=lambda v:v!='lost' and v>.4; g=lambda v:v!='lost' and v<=.25
                print(mod,'putback' if keep else 'takenaway','| end: correct',np.mean([g(v) for v in last]).round(2),'wrong',np.mean([w(v) for v in last]).round(2),'lost',np.mean([v=='lost' for v in last]).round(2),'| rest frames wrong',np.mean([w(v) for l in E for v in l]).round(3),'| in-hand frames showing line',np.mean([v!='lost' for l in L for v in l[16:32]]).round(2),'| before lift ok',np.mean([l[7]!='lost' for l in L]).round(2),'err med',np.median([v for v in last if g(v)] or [np.nan]).round(3),
                  'frames to return',np.median([next((k for k,v in enumerate(l[32:]) if g(v)),99) for l in L]),flush=True)
