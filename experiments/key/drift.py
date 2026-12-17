import cv2; cv2.setNumThreads(2)
from sim import *; import bill_t as F
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
for off in (.1,.3,.5,.8):
    e=[]
    for i in range(10):
        r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]; A,ea,_=place(bases[i%8].astype('f'),art,*spot(r,art),metal=m); A=sensor(A,r)
        o=F.learn(A,Ht,list(ea)); a=r.uniform(0,6.28); g=F.recheck(o,A,Ht,list(np.float32(ea+off*np.array([np.cos(a),np.sin(a)])))); e.append(np.linalg.norm(np.array(g)-ea,axis=1).max() if g else 9)
    print('slip',off,'-> error after recheck',np.round(sorted(e),2))
