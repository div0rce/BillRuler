"""Compare matchers as start-up: error of the homography guess and of align() after it, on N noisy frames."""
import sys,time; R='SCRATCH/'
sys.path[:0]=[R+'arena',R+'agent_matcher/dl/xfeat',R+'agent_matcher/dl/lg']
import os; os.environ['TORCH_HOME']=R+'agent_matcher/dl/torch'
import numpy as np,cv2 as cv,torch,arena,baseline_bill as b
torch.set_num_threads(4); torch.set_grad_enabled(False)
N=int(sys.argv[2]) if len(sys.argv)>2 else 40
def starts(n):
    r=np.random.default_rng(7); F=arena.FR[n]
    return [arena.noisy(F[r.integers(len(F))],r,.4,1.1) for _ in range(N)]
S={n:starts(n) for n in arena.TRUTH}
def err(c,n): return np.linalg.norm(np.float32(c)-arena.TRUTH[n],axis=1)
def report(name,match):
    """match(gray photo)-> ref pts in inches, photo pts"""
    for n in S:
        G=[];A=[];K=[];ms=[];lost=0
        for im in S[n]:
            t=time.time(); w,p=match(im); ms.append(time.time()-t)
            H,m=cv.findHomography(np.float32(w),np.float32(p),cv.RANSAC,6) if len(w)>=8 else (None,None)
            if H is None: lost+=1; continue
            K.append(m.sum()); c=cv.perspectiveTransform(b.bill_plane[None],H)[0]; G.append(err(c,n))
            a=b.align(im,c,4) if cv.isContourConvex(c) else None
            if a is None: lost+=1
            else: A.append(err(a[1],n).max())
        G=np.array(G);A=np.array(A)
        print(f"{name:22s}{n:8s} inl {np.median(K):4.0f} guess med {np.median(G,0).round(0)} worst {G.max():5.0f} | align wrong {(A>12).sum()}/{len(A)} lost {lost} max {A.max():.1f} | {np.median(ms)*1000:.0f} ms",flush=True)
gray=lambda im:cv.cvtColor(im,cv.COLOR_BGR2GRAY)
which=sys.argv[1] if __name__=='__main__' else ''
if which=='sift':
    def f(im):
        k,d=b.extract(im); g=[x for x,y in cv.BFMatcher().knnMatch(d,b.features,k=2) if x.distance<.75*y.distance]
        return b.inches[[m.trainIdx for m in g]],[k[m.queryIdx].pt for m in g]
    report('sift',f)
if which.startswith('xfeat'):
    from modules.xfeat import XFeat
    x=XFeat(); 
    for dev in (['cpu','mps'] if 'mps' in which else ['cpu']):
      x.dev=torch.device(dev); x.net.to(dev); x.lighterglue=None
      for W in (480,640,800):
        rs=cv.resize(b.ref,(W,W*17//40),interpolation=cv.INTER_AREA); hs=rs.shape[0]; sc=b.size/[W,hs]
        T=lambda g:torch.tensor(g)[None,None].float()/255
        d0=x.detectAndCompute(T(rs),top_k=2048)[0]; d0['image_size']=(W,hs)
        def mnn(im):
            d1=x.detectAndCompute(T(gray(im)),top_k=2048)[0]
            i,j=x.match(d0['descriptors'],d1['descriptors'],.82); return d0['keypoints'][i].cpu().numpy()*sc,d1['keypoints'][j].cpu().numpy()
        def lgm(im):
            d1=x.detectAndCompute(T(gray(im)),top_k=2048)[0]; d1['image_size']=(800,450)
            if x.lighterglue is None:
                from modules.lighterglue import LighterGlue
                x.lighterglue=LighterGlue(R+'agent_matcher/dl/xfeat/weights/xfeat-lighterglue.pt').to(x.dev)
            p,q,_=x.match_lighterglue(d0,d1); return p*sc,q
        def star(im):
            p,q=x.match_xfeat_star(T(rs),T(gray(im)),top_k=4096); return p*sc,q
        for nm,f in dict(mnn=mnn,lighter=lgm,star=star).items(): 
            try: report(f'{dev} xfeat {nm} {W}',f)
            except Exception as e: print(dev,nm,W,'FAILED',repr(e)[:300])
if which in('aliked','disk'):
    from lightglue import LightGlue,ALIKED,DISK
    for dev in ('cpu','mps'):
      E=(ALIKED if which=='aliked' else DISK)(max_num_keypoints=1024).eval().to(dev); L=LightGlue(features=which).eval().to(dev)
      for W in ((480,800) if dev=='cpu' else (480,)):
        rs=cv.resize(b.ref,(W,W*17//40),interpolation=cv.INTER_AREA); sc=b.size/[W,rs.shape[0]]
        T=lambda g:torch.tensor(cv.cvtColor(g,cv.COLOR_GRAY2RGB)).permute(2,0,1).float().to(dev)/255
        d0=E.extract(T(rs),resize=None)
        def f(im):
            d1=E.extract(T(gray(im)),resize=None); m=L({'image0':d0,'image1':d1})['matches'][0].cpu().numpy()
            return d0['keypoints'][0].cpu().numpy()[m[:,0]]*sc,d1['keypoints'][0].cpu().numpy()[m[:,1]]
        try: report(f'{dev} {which} {W}',f)
        except Exception as e: print(dev,which,W,'FAILED',repr(e)[:300])
