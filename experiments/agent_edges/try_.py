import sys;sys.path.insert(0,'../arena')
import cv2 as cv,numpy as np,arena,baseline_bill as b,edges
T={'hard':np.float32([[200.3,161.2],[544.3,292],[454,419],[81,249]]),'earlier':np.float32([[206,165.5],[558.5,297.5],[472.5,426],[85,257]])}
F=b.flat_frame
def ecc(im,c):
    g=cv.cvtColor(im,6);M=cv.getPerspectiveTransform(F,np.float32(c));fl=b.even(cv.warpPerspective(g,M,b.FLAT,flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP));o=c.copy()
    for i,p in enumerate(F):
        x0=int(min(max(p[0]-70,0),b.FLAT[0]-140));y0=int(min(max(p[1]-50,0),b.FLAT[1]-100));sl=np.s_[y0:y0+100,x0:x0+140]
        try: cc,W=cv.findTransformECC(b.flat_ref[sl],fl[sl],np.eye(2,3,dtype='f'),cv.MOTION_AFFINE,(3,50,1e-4),None,5)
        except cv.error: continue
        q=W@[p[0]-x0,p[1]-y0,1]+[x0,y0]; o[i]=cv.perspectiveTransform(np.float32([[q]]),M)[0,0]
    return o
def sub(im,c):
    f=cv.GaussianBlur(im,(0,0),1).astype('f');r=f[...,0]/(f[...,2]+8);r=np.uint8(np.clip(r*200,0,255))
    return cv.cornerSubPix(r,np.float32(c)[:,None].copy(),(9,9),(-1,-1),(3,50,.01))[:,0]
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for n in T:
        res={}
        for lab,lo,hi in (('lit',.8,1.15),('dark',.35,.5)):
            r=None
            for f in arena.FR[n]*2:
                im=arena.noisy(f,rng,lo,hi); r=b.stabilize(r,b.locate(im,r)); c=r[1]
                for m,fn in (('print',lambda i,c:c),('edges',edges.paper_corners),('subpix',sub),('ecc',ecc)): res.setdefault((lab,m),[]).append(fn(im,c))
        for k,v in res.items():
            v=np.array(v);print(n,*k,'err/corner',np.round(np.linalg.norm(np.nanmedian(v,0)-T[n],axis=1),1),'std',np.round(np.nanstd(v,0).max(1),2),'found',(~np.isnan(v[...,0])).mean(0).round(2),'med',np.nanmedian(v,0).round(1).tolist())
