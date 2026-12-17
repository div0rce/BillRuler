"""One pass from the same good start: corner error (px in photo) by motion model, same LK matches."""
import cv2 as cv,numpy as np,flowtrack as f,sys; sys.path.insert(0,f.HERE+'/../arena'); import arena
b=f.b; I=b.flat_frame[None]
def hom(m,th=3): return lambda p,q,w:cv.perspectiveTransform(I,cv.findHomography(p,q,m,th)[0])[0]
def aff(p,q,w): return cv.transform(I,cv.estimateAffine2D(p,q,ransacReprojThreshold=3)[0])[0]
fits={'per corner (baseline)':lambda *a:f.per_corner(*a)[0],'homography RANSAC':hom(cv.RANSAC),'homography MAGSAC':hom(cv.USAC_MAGSAC),'homography LMEDS':hom(cv.LMEDS),'homography soft (mine)':lambda *a:f.one_plane(*a)[0],'affine RANSAC':aff}
for n in arena.TRUTH:
    R={k:[] for k in fits}; inl=[]; c=None
    for im in arena.FR[n]:
        c=c if c is not None else b.detect(im,None,True)[1]; g=cv.cvtColor(im,6)
        M=cv.getPerspectiveTransform(b.flat_frame,np.float32(c)); fl=b.even(cv.warpPerspective(g,M,b.FLAT,flags=17))
        a,w=f.lk(b.flat_ref,fl,None); k=w>0; p,q=f.SPOTS[k].astype('f'),a[k].astype('f')
        H,m=cv.findHomography(p,q,cv.RANSAC,3); inl.append((k.sum(),m.mean()))
        for j,F in fits.items(): R[j].append(cv.perspectiveTransform(np.float32(F(p,q,w[k]))[None],M)[0])
    print(n,'matches, inlier share of one homography:',np.mean(inl,0).round(2))
    for j,r in R.items():
        r=np.array(r); e=np.linalg.norm(r-arena.TRUTH[n],axis=2); print(f'  {j:24s} err median {np.median(e.max(1)):5.1f} max {e.max():6.1f}  wobble {r.std(0).max():5.2f}  per-corner mean err {e.mean(0).round(1)}')
