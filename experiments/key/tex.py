import cv2; cv2.setNumThreads(2)
from sim import *; import bill_t as F
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
scan=cv.imread('dollar.jpg'); h,w=scan.shape[:2]; tile=cv.resize(scan[int(.1*h):int(.9*h),int(.36*w):int(.64*w)],(206,250))  # printed card 1.72x2.08 in
def put(im,p,a):
    t=np.radians(a); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); A=np.eye(3); A[:2,:2]=R/S; A[:2,2]=p-A[:2,:2]@[103,125]
    sz=(1600,900); D=np.diag([2.,2,1]); g=lambda x:cv.resize(cv.warpPerspective(x,D@Hi@A,sz),(800,450),interpolation=cv.INTER_AREA)
    m=g(np.ones((250,206),np.float32)); return im*(1-m[...,None])+g(tile.astype('f')), to(A,[[103,5],[103,245]]), m
def spot2(r):
    while True:
        p=r.uniform((-6,-9),(9,5.5)); a=r.uniform(0,360); _,e,m=put(np.zeros((450,800,3)),p,a); q=to(Hi,to(np.eye(3),e))
        if m.sum()>1500 and (free[m>.3]>0).mean()>.93 and m[[0,-1]].sum()+m[:,[0,-1]].sum()==0: return p,a
old=new=both=0; N=16
for i in range(N):
    r=np.random.default_rng(i); b=bases[i%8].astype('f'); pa,pb=spot2(r),spot2(r); A,ea,_=put(b,*pa); C,eb,_=put(b,*pb); A,C=sensor(A,r),sensor(C,r,.08); H0,H1=noisyH(r,.3),noisyH(r,.3)
    cl=list(to(H0,to(Hi,ea))); m=F.remember(F.extract(A),H0,cl,A.shape); o=F.learn(A,H0,cl)
    ok=lambda e:len(e)==2 and min(np.linalg.norm(q-eb,axis=1).max() for q in (lambda g:(g,g[::-1]))(to(Ht,to(np.linalg.inv(H1),e))))<.25
    x=m is not None and ok(F.relocate(m,F.extract(C),H1)); f=F.recheck(o,C,H1,[]) if o else []; y=ok(f); z=bool(len(f)) and not y
    old+=x; new+=y; both+=z
print('textured card: relocate',old,'/',N,' outline search',new,'/',N,'outline wrong',both)
