import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'arena'))
import cv2 as cv, numpy as np
import baseline_bill as b
REACH=10; STEPS=np.arange(-REACH-3,REACH+3.1,.5); N=24
STRETCH={'long':(.03,.16),'short':(.08,.45)}; W=3; CLIP=.25
near,far=np.meshgrid(np.arange(len(STEPS)),np.arange(len(STEPS)),indexing='ij')
ok_=(np.abs(near-far)<=10)
tt=np.linspace(0,1,N)[:,None,None]
IDX=np.rint(near+tt*(far-near)).astype(int)
def line(photo,corner,other,outward,stretch):
    t=np.linspace(*stretch,N)[:,None,None]
    grid=corner+t*(other-corner)+STEPS[None,:,None]*outward
    s=cv.remap(photo,np.float32(grid),None,1,borderMode=cv.BORDER_REPLICATE).astype('f')
    s=cv.GaussianBlur(s,(0,0),sigmaX=1.2,sigmaY=1.5)
    ratio=s[...,0]/(s[...,2]+8)
    k=int(2*W); drop=cv.filter2D(ratio,-1,np.float32([[1]*k+[0]+[-1]*k])/k,borderType=cv.BORDER_REPLICATE)
    drop[:,:k]=drop[:,-k:]=0
    drop=np.clip(drop,-.0,CLIP)
    score=drop[np.arange(N)[:,None,None],IDX].mean(0)*ok_
    i,j=np.unravel_index(score.argmax(),score.shape)
    top=score[i,j]
    i0,j0=slice(max(i-2,0),i+3),slice(max(j-2,0),j+3)
    w=np.maximum(score[i0,j0]-.8*top,0)
    a=(w*STEPS[near[i0,j0]]).sum()/w.sum(); c=(w*STEPS[far[i0,j0]]).sum()/w.sum()
    p=grid[0,0]+(a-STEPS[0])*outward; q=grid[-1,0]+(c-STEPS[0])*outward
    return p,q-p,top
def paper_corners(photo,corners,conf=False,th=.05):
    out=np.full((4,2),np.nan);c=np.float64(corners);S=np.zeros((4,2))
    for i in range(4):
        L=[]
        for k,j in enumerate(((i+1)%4,(i-1)%4)):
            d=(c[j]-c[i])/np.linalg.norm(c[j]-c[i]); n=np.array([d[1],-d[0]])*(1 if k==0 else -1)
            L.append(line(photo,c[i],c[j],n,STRETCH['long' if {i,j} in ({0,1},{2,3}) else 'short']))
        (p,u,a),(q,v,e)=L; S[i]=a,e
        if min(a,e)<th: continue
        h=p+u*np.linalg.solve(np.c_[u,-v],q-p)[0]
        if np.linalg.norm(h-c[i])<REACH+2: out[i]=h
    return (out,S) if conf else out
