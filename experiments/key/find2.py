import cv2 as cv, numpy as np
size=np.float32([6.14,2.61]); PPI=30; SPAN=20; N=PPI*SPAN; RIM=13; LOCAL=False; WL=.2; ONLY=True
S=np.array([[PPI,0,PPI*(SPAN-size[0])/2],[0,PPI,PPI*(SPAN-size[1])/2],[0,0,1]])
third=lambda x:cv.resize(x,None,fx=1/3,fy=1/3,interpolation=cv.INTER_AREA)
def flatten(photo,H,desk=(0,128,128)):
    return cv.warpPerspective(cv.cvtColor(photo,cv.COLOR_BGR2Lab),S@H,(N,N),borderValue=[float(v) for v in desk]).astype('f')
LO,HI,PERP=.25,.65,1.
def like(lab,model):
    obj,desk,w=model; d=(obj-desk)*w; n=np.linalg.norm(d); v=(lab-desk)*w/n; p=v@(d/n)
    q=np.sqrt(np.maximum((v*v).sum(-1)-p*p,0))
    return np.clip((p-PERP*np.maximum(q-.3,0)-LO)/(HI-LO),0,1).astype('f')
def learn(photo,H,clicks):
    ends=np.float32(clicks); L=cv.norm(ends[1]-ends[0]); lab=flatten(photo,H); half=int(PPI*(L/2+.5))//3*3
    c=S[:2,:2]@ends.mean(0)+S[:2,2]; t=ends[1]-ends[0]
    M=cv.getRotationMatrix2D(tuple(map(float,c)),np.degrees(np.arctan2(t[1],t[0])),1); M[:,2]+=half-.5-c
    T=cv.warpAffine(lab,M,(2*half,2*half)); x=int(PPI*L/2)
    def line(w): z=np.zeros(T.shape[:2],np.uint8); cv.line(z,(half-x,half),(half+x,half),1,w); return z>0
    core,band=line(3),line(int(2*PPI*max(.5,.25*L)))
    obj=np.median(T[core],0); ring=line(int(2*PPI*max(.6,.3*L)))&~line(int(2*PPI*max(.45,.2*L))); desk=np.median(T[ring],0)
    w=np.float32([WL,1,1])
    if np.linalg.norm(((obj-desk)*w))<7: w=np.float32([1,1,1])
    if np.linalg.norm(((obj-desk)*w))<7: return
    model=obj,desk,w; f=like(T,model); on=((f>.5)&band).astype(np.uint8)
    _,ids=cv.connectedComponents(on); on=((on>0)&np.isin(ids,ids[core&(on>0)])).astype(np.uint8)
    if on.sum()<.1*PPI*PPI: return
    rim=cv.dilate(on,cv.getStructuringElement(cv.MORPH_ELLIPSE,(RIM,RIM))).astype('f')
    return f*(on if ONLY else 1),rim,L,model
def score(f,T,M,a):
    n=len(T); R=cv.getRotationMatrix2D((n/2-.5,n/2-.5),-a,1); t,m=(cv.warpAffine(v,R,(n,n)) for v in (T,M))
    k=m.sum(); t=m*(t-(t*m).sum()/k); c=lambda a,b:cv.matchTemplate(a,b,cv.TM_CCORR)
    return 2*c(f,t)/((t*t).sum()+c(f*f,m)-c(f,m)**2/k+1e-3)
def find(mem,photo,H,K=4):
    T,M,L,model=mem; f=like(flatten(photo,H,model[1]),model); T3,M3,f3=third(T),third(M),third(f); n=len(T)
    maps=np.array([score(f3,T3,M3,a) for a in range(0,360,10)]); best,arg=maps.max(0),maps.argmax(0); out=[]
    for _ in range(K):
        _,s,_,(x,y)=cv.minMaxLoc(best); a0=arg[y,x]*10; cv.circle(best,(x,y),int(10*max(.4,L/4)),-1,-1)
        x0,y0=max(0,3*x-6),max(0,3*y-6); part=f[y0:3*y+n+6,x0:3*x+n+6]; r=(-9,0,0,0)
        for step in ((-8,-4,0,4,8),(-2,2),(-1,1)):
            mid=a0 if r[0]<0 else r[1]
            for a in step:
                _,v,_,(u,q)=cv.minMaxLoc(score(part,T,M,mid+a)); r=max(r,(v,mid+a,u+x0,q+y0))
        v,a,u,q=r; c=(np.array([u,q])+n/2-.5-S[:2,2])/PPI; t=np.radians(a); e=np.array([np.cos(t),np.sin(t)])*L/2
        out.append((v,np.float32([c-e,c+e])))
    return sorted(out,key=lambda o:-o[0])
