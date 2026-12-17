import cv2 as cv, numpy as np
size=np.float32([6.14,2.61])
PPI=30; SPAN=20; RIM=13
def flatten(photo,H,length):
    S=np.array([[PPI,0,PPI*(SPAN-size[0])/2],[0,PPI,PPI*(SPAN-size[1])/2],[0,0,1]])
    n=PPI*SPAN
    flat=cv.warpPerspective(photo,S@H,(n,n),borderMode=cv.BORDER_REPLICATE)
    seen=cv.warpPerspective(np.full(photo.shape[:2],255,np.uint8),S@H,(n,n))
    small=cv.resize(flat,None,fx=1/3,fy=1/3,interpolation=cv.INTER_AREA)
    back=cv.medianBlur(small,int(np.clip(10*length,21,99))|1)
    diff=cv.subtract(flat,cv.resize(back,(n,n)),dtype=cv.CV_32F)
    diff[cv.erode(seen,np.ones((5,5)))<255]=0
    return diff,S
def learn(photo,H,clicks):
    ends=np.float32(clicks); L=cv.norm(ends[1]-ends[0]); diff,S=flatten(photo,H,L)
    half=int(PPI*(L/2+.5))
    c=S[:2,:2]@ends.mean(0)+S[:2,2]; t=ends[1]-ends[0]; ang=np.degrees(np.arctan2(t[1],t[0]))
    M=cv.getRotationMatrix2D(tuple(map(float,c)),ang,1); M[:,2]+=half-c
    T=cv.warpAffine(diff,M,(2*half,2*half)); 
    band=np.zeros(T.shape[:2],np.uint8); x=int(PPI*L/2)
    cv.line(band,(half-x,half),(half+x,half),255,int(2*PPI*max(.5,.25*L)))
    e=np.minimum(np.linalg.norm(cv.GaussianBlur(T,(0,0),1),axis=2),255).astype(np.uint8)
    thr=cv.threshold(e[band>0],0,255,cv.THRESH_OTSU)[0]
    on=((e>max(25,thr))&(band>0)).astype(np.uint8)
    core=np.zeros_like(on); cv.line(core,(half-x,half),(half+x,half),1,5)
    _,lab=cv.connectedComponents(on); on=np.isin(lab,np.unique(lab[(core&on)>0])) & (on>0) if (core&on).any() else on*0
    return T,on.astype(np.uint8),L,half
def scores(diff,power,T,M,ang,f):
    n=T.shape[0]; R=cv.getRotationMatrix2D((n/2-.5,n/2-.5),-ang,1)
    t=cv.warpAffine(T,R,(n,n)); m=cv.warpAffine(M,R,(n,n))
    return 2*cv.matchTemplate(diff,t,cv.TM_CCORR)/(float((t*t).sum())+cv.matchTemplate(power,m,cv.TM_CCORR)+1)
def prep(mem):
    T,on,L,half=mem; M=cv.dilate(on,cv.getStructuringElement(cv.MORPH_ELLIPSE,(RIM,RIM))).astype('f'); T=T*M[...,None]
    half3=half//3*3; a=half-half3; T=T[a:a+2*half3,a:a+2*half3]; M=M[a:a+2*half3,a:a+2*half3]
    return T,M
def find(mem,photo,H,K=4,debug=False):
    T,M=prep(mem); L=mem[2]; diff,S=flatten(photo,H,L)
    sh=lambda x:cv.resize(x,None,fx=1/3,fy=1/3,interpolation=cv.INTER_AREA)
    d3,T3,M3=sh(diff),sh(T),sh(M); p=(diff**2).sum(2); p3=(d3**2).sum(2)
    maps=np.array([scores(d3,p3,T3,M3,a,3) for a in range(0,360,10)])
    best=maps.max(0); arg=maps.argmax(0); out=[]
    h=T.shape[0]//2
    for _ in range(K):
        _,s,_,(x,y)=cv.minMaxLoc(best); 
        a0=arg[y,x]*10; cv.circle(best,(x,y),int(10*max(.4,L/4)),-1,-1)
        x0,y0=max(0,3*x-6),max(0,3*y-6); win=slice(y0,3*y+2*h+6),slice(x0,3*x+2*h+6); r=(-9,0,0,0)
        for a in (*range(a0-8,a0+9,4),):
            q=scores(diff[win],p[win],T,M,a,1); _,v,_,(u,w)=cv.minMaxLoc(q); r=max(r,(v,a,u+x0,w+y0))
        for a in (r[1]-2,r[1]+2):
            q=scores(diff[win],p[win],T,M,a,1); _,v,_,(u,w)=cv.minMaxLoc(q); r=max(r,(v,a,u+x0,w+y0))
        v,a,u,w=r; c=(np.array([u,w])+h-S[:2,2])/PPI; t=np.radians(a); e=np.array([np.cos(t),np.sin(t)])*L/2
        out.append((v,np.float32([c-e,c+e])))
    return sorted(out,key=lambda o:-o[0])
