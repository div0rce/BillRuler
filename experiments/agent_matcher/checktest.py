"""Does leftover() separate right locks from wrong ones? Locks come from SIFT starts."""
import sys; sys.path.insert(0,'../arena')
import numpy as np,cv2 as cv,arena; cv.setNumThreads(2); import sift_xfeat as m
R=[];W=[]
for n in arena.TRUTH:
    r=np.random.default_rng(99)
    for _ in range(100):
        im=arena.noisy(arena.FR[n][r.integers(len(arena.FR[n]))],r,.4,1.1); f=m.b.detect(im,strict=True)
        if f: (W if np.linalg.norm(f[1]-arena.TRUTH[n],axis=1).max()>12 else R).append((m.correct(cv.cvtColor(im,cv.COLOR_BGR2GRAY),f[1],40) or (0,999))[1])
print('right locks',len(R),'leftover median/95%/max',np.percentile(R,[50,95,100]).round(1)); print('wrong locks',len(W),np.sort(W).round(1))
