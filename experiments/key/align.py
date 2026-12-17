from sim import *; import find as F
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
R=[]
for i in range(10):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r),noisyH(r)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    a=F.learn(A,H0,to(H0,to(Hi,ea))); b=F.learn(C,H1,to(H1,to(Hi,eb)))
    p=lambda q:np.hstack([cv.resize(np.clip(x,0,255).astype(np.uint8),(180,180)) for x in (q[0]+128,np.dstack([q[1]*255.]*3))])
    R.append(np.hstack([p(a),p(b)]))
cv.imwrite('align.png',np.vstack([np.hstack(R[i:i+2]) for i in range(0,10,2)]))
