from sim import *; import find as F, sys
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
def lab(w):
    def f(p): q=cv.cvtColor(p,cv.COLOR_BGR2Lab).astype('f'); q[...,0]=q[...,0]*w; return np.clip(q,0,255).astype(np.uint8)
    return f
def logc(w):
    def f(p):
        p=cv.GaussianBlur(p,(3,3),0).astype('f')+12; l=np.log(p); g=l.mean(2)
        return np.clip(np.dstack([128+w*(g*60-280),128+90*(l[...,0]-l[...,1]),128+90*(l[...,2]-l[...,1])]),0,255).astype(np.uint8)
    return f
REP={'lab.3':lab(.3),'lab0':lab(0)}
N=int(sys.argv[1]); SAT=float(sys.argv[2]); noise=float(sys.argv[3]); res={(k,rim):[] for k in REP for rim in (9,13)}
sh=lambda x:cv.resize(x.astype('f'),None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
def otsu(T,half,x=33):
    band=np.zeros(T.shape[:2],np.uint8); cv.line(band,(half-x,half),(half+x,half),255,33)
    e=np.minimum(4*np.linalg.norm(T,axis=2),255).astype(np.uint8); t=cv.threshold(e[band>0],0,255,cv.THRESH_OTSU)[0]
    on=((e>t)&(band>0)).astype(np.uint8); core=np.zeros_like(on); cv.line(core,(half-x,half),(half+x,half),1,5)
    _,lab=cv.connectedComponents(on); return (np.isin(lab,np.unique(lab[(core&on)>0]))&(on>0)).astype(np.uint8)
import collections; tiles=collections.defaultdict(list)
for i in range(N):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r,2*noise,.02*noise),noisyH(r,2*noise,.02*noise)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    for k,f in REP.items():
        T,_,L,half=F.learn(f(A),H0,to(H0,to(Hi,ea)+r.normal(0,1.5,(2,2)))); d,S=F.flatten(f(C),H1,2.2)
        nrm=lambda d:d/np.maximum(np.linalg.norm(d,axis=2,keepdims=True),SAT)
        on=otsu(T,half)
        if i<8: tiles[k].append(cv.resize(np.hstack([np.clip(T*4+128,0,255).astype(np.uint8),np.dstack([on*255]*3)]),(184,92)))
        hf=half-half%2; o=half-hf; T=nrm(T)[o:o+2*hf,o:o+2*hf]; on=on[o:o+2*hf,o:o+2*hf]
        b1=to(H1,to(Hi,eb)); tc=(b1.mean(0)*30+S[:2,2])/2; ang=np.degrees(np.arctan2(*(b1[1]-b1[0])[::-1]))
        D=sh(nrm(d)); P=(D**2).sum(2)
        for rim in (9,13):
            M=sh(cv.dilate(on,cv.getStructuringElement(cv.MORPH_ELLIPSE,(rim,rim)))); tt=sh(T)*M[...,None]; near=far=-1
            for a in range(0,360,10):
                q=F.scores(D,P,tt,M,ang+a,1); x,y=tc-hf/2; x,y=int(round(x)),int(round(y)); w=np.zeros(q.shape,bool); w[max(y-3,0):y+4,max(x-3,0):x+4]=1
                if a in (0,10,350): near=max(near,q[w].max())
                w[:]=0; w[max(y-8,0):y+9,max(x-8,0):x+9]=1; far=max(far,q[~w].max())
            res[k,rim].append((near,far))
for k,v in res.items():
    v=np.array(v); print(k,'top1',(v[:,0]>v[:,1]).mean().round(2),'near p5/25/50',np.percentile(v[:,0],[5,25,50]).round(2),'far p50/95/max',np.percentile(v[:,1],[50,95,100]).round(2),'margin>.05',(v[:,0]>v[:,1]+.05).mean().round(2))
cv.imwrite('rep.png',np.vstack([np.hstack(t) for t in tiles.values()]))
