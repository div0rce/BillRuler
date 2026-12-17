# compare representations at 15 ppi exhaustive: score near truth vs best elsewhere
from sim import *; import find as F, sys
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
def lum(d): return d
n=lambda d:np.linalg.norm(d,axis=2,keepdims=True)
ch=lambda d:np.dstack([d[...,0]-d[...,1],d[...,1]-d[...,2]])
REP={'raw':lambda d:d,
 'sat':lambda d:d/np.maximum(n(d),50),
 'mag':lambda d:np.clip((n(d)-15)/40,0,1),
 'satsoft':lambda d:d/(n(d)+1e-3)*np.clip((n(d)-15)/40,0,1),
 'chroma':lambda d:ch(d)/np.maximum(n(ch(d)),15),
 'mag+chroma':lambda d:np.dstack([np.clip((n(d)-15)/40,0,1),ch(d)/np.maximum(n(ch(d)),20)])}
N=int(sys.argv[1]); res={(k,rim):[] for k in REP for rim in (7,11,15)}
sh=lambda x:cv.resize(x.astype('f'),None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
at=lambda x:x if x.ndim==3 else x[...,None]
for i in range(N):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r),noisyH(r)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    T,on,L,half=F.learn(A,H0,to(H0,to(Hi,ea)+r.normal(0,1.5,(2,2)))); d,S=F.flatten(C,H1,2.2)
    half-=half%2; o=T.shape[0]//2-half; T=T[o:o+2*half,o:o+2*half]; on=on[o:o+2*half,o:o+2*half]
    b1=to(H1,to(Hi,eb)); tc=(b1.mean(0)*30+S[:2,2])/2; ang=np.degrees(np.arctan2(*(b1[1]-b1[0])[::-1]))
    for k,f in REP.items():
        D=at(sh(f(d))); P=(D**2).sum(2); 
        for rim in (7,11,15):
            M=sh(cv.dilate(on,cv.getStructuringElement(cv.MORPH_ELLIPSE,(rim,rim)))); tt=at(sh(f(T)))*M[...,None]
            near=-1; far=-1
            for a in range(0,360,10):
                q=F.scores(D,P,tt,M,ang+a,1) if tt.shape[2]!=2 else F.scores(np.dstack([D,D[...,0]*0]),P,np.dstack([tt,tt[...,0]*0]),M,ang+a,1)
                x,y=tc-half/2; x,y=int(round(x)),int(round(y)); w=np.zeros(q.shape,bool); w[max(y-3,0):y+4,max(x-3,0):x+4]=1
                if a in (0,10,350): near=max(near,q[w].max())
                w=np.zeros(q.shape,bool); w[max(y-8,0):y+9,max(x-8,0):x+9]=1; far=max(far,q[~w].max())
            res[k,rim].append((near,far))
for k,v in res.items():
    v=np.array(v); print(k,'top1',(v[:,0]>v[:,1]).mean().round(2),'near p5/50',np.percentile(v[:,0],[5,25,50]).round(2),'far p50/95/max',np.percentile(v[:,1],[50,95,100]).round(2),'margin>.05',(v[:,0]>v[:,1]+.05).mean().round(2))
