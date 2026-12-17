# Carry the corners read in 'earlier' (clean border) to 'hard' (painted border) with SIFT matches of print near each corner.
import sys;sys.path.insert(0,'../arena')
import cv2 as cv,numpy as np,arena,baseline_bill as b
E=np.median(arena.FR['earlier'],0).astype(np.uint8);F=arena.FR['hard']
tE=np.float32([[206,165.5],[558.5,297.5],[472.5,426],[85,257]])
s=cv.SIFT_create(4000,contrastThreshold=.01)
g=lambda x:b.even(cv.cvtColor(x,6))
for nm,G in (('hard0-5',F[:6]),('hard6-17',F[6:])):
    H=np.median(G,0).astype(np.uint8)
    k1,d1=s.detectAndCompute(g(E),None);k2,d2=s.detectAndCompute(g(H),None)
    m=[a for a,c in cv.BFMatcher().knnMatch(d1,d2,k=2) if a.distance<.8*c.distance]
    p=np.float32([k1[a.queryIdx].pt for a in m]);q=np.float32([k2[a.trainIdx].pt for a in m])
    for R in (60,90,130):
        o=[]
        for c in tE:
            n=np.linalg.norm(p-c,axis=1)<R
            M,i=cv.estimateAffine2D(p[n],q[n],ransacReprojThreshold=1.5) if n.sum()>5 else (None,None)
            o.append(None if M is None else (np.round(M@[*c,1],1).tolist(),int(i.sum())))
        print(nm,R,o)
for n in arena.FR:
    r=None
    for f in arena.FR[n][:3]+arena.FR[n][-3:]:
        r=b.locate(f,r); print(n,r[1].round(1).tolist())
