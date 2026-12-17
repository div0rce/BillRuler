# Which corner set is more like a flat 6.14x2.61 rectangle seen by one camera? Sweep focal length, report PnP misfit.
import cv2 as cv,numpy as np,pickle
from run import NEW
base=pickle.load(open('base.pkl','rb'));W=np.float32([[0,0,0],[6.14,0,0],[6.14,2.61,0],[0,2.61,0]])
for nm,g in (('print',lambda n:base[n][1]),('paper truth',lambda n:NEW[n])):
    for n in NEW:
        o=[]
        for f in (500,600,700,800,1000,1300):
            K=np.float64([[f,0,400],[0,f,225],[0,0,1]]);p=np.float64(g(n));_,r,t=cv.solvePnP(W,p,K,None,flags=cv.SOLVEPNP_IPPE);_,r,t=cv.solvePnP(W,p,K,None,r,t,True)
            o.append(round(float(np.sqrt(((cv.projectPoints(W,r,t,K,None)[0][:,0]-p)**2).sum(1).mean())),1))
        print(nm,n,'rms px for f=500,600,700,800,1000,1300',o)
