import sys;sys.path.insert(0,'../arena')
import cv2 as cv,numpy as np,arena
P='../lab'
for n,F in arena.FR.items():
    med=np.median(F,0).astype(np.uint8); cv.imwrite(f'med_{n}.png',med)
    print(n,[round(float(np.abs(f.astype(int)-med).mean()),2) for f in F], 'shift',[np.round(cv.phaseCorrelate(np.float64(cv.cvtColor(med,6)),np.float64(cv.cvtColor(f,6)))[0],2).tolist() for f in F])
    tiles=[]
    for i,(x,y) in enumerate(arena.TRUTH[n].astype(int)):
        h=30;c=cv.copyMakeBorder(med,40,40,40,40,cv.BORDER_REPLICATE)[y+40-h:y+40+h,x+40-h:x+40+h]; c=cv.normalize(c,None,0,255,cv.NORM_MINMAX)
        c=cv.resize(c,None,fx=12,fy=12,interpolation=cv.INTER_CUBIC)
        for k in range(0,60,10):
            cv.putText(c,str(x-h+k),(k*12,12),0,.45,(0,255,255),1);cv.putText(c,str(y-h+k),(0,k*12+12),0,.45,(0,255,255),1)
            cv.line(c,(k*12+6,0),(k*12+6,719),(0,255,255),1) if 0 else None
            for q in range(0,60,10): cv.circle(c,(k*12+6,q*12+6),2,(0,255,255),-1)
        cv.drawMarker(c,(h*12+6,h*12+6),(0,0,255),cv.MARKER_CROSS,20,1)
        tiles.append(c)
    cv.imwrite(f'crop_{n}.png',np.vstack([np.hstack(tiles[:2]),np.hstack([tiles[3],tiles[2]])]))
