from sim import *; import find as F
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
R=[]
for i in (0,2,3,9):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f')
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    mem=F.learn(A,Ht,ea); T,M=F.prep(mem); d,S=F.flatten(C,Ht,2.2)
    f=F.find(mem,C,Ht); s=F.find(mem,A,Ht); print(i,f[0],eb.tolist(),'self',s[0][0],ea.tolist(),s[0][1].tolist())
    v=np.clip(d/2+128,0,255).astype(np.uint8)
    for e,c in ((eb,(0,255,0)),(f[0][1],(0,0,255))):
        q=np.int32(e*30+S[:2,2]); cv.line(v,tuple(map(int,q[0])),tuple(map(int,q[1])),c,1)
    t=np.full((600,200,3),128,np.uint8); k=np.hstack([T/2+128]); k=np.clip(k,0,255).astype(np.uint8); t[:len(k),:len(k)]=k[:,:200]; t[200:200+len(k),:len(k)]=(M*255)[...,None].astype(np.uint8)
    R.append(np.hstack([v,t]))
cv.imwrite('dbg.png',np.vstack([np.hstack(R[:2]),np.hstack(R[2:])]))
