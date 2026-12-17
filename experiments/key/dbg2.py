import sys; from sim import *; import find2 as F
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
R=[]
for i in map(int,sys.argv[1].split(',')):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r),noisyH(r)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    mem=F.learn(A,H0,to(H0,to(Hi,ea))); lab=F.flatten(C,H1,mem[3][1]); f=F.like(lab,mem[3]); print(i,m,[x.round(0).tolist() for x in mem[3]])
    e=to(H1,to(Hi,eb))*30+F.S[:2,2]; v=cv.cvtColor((f*255).astype(np.uint8),cv.COLOR_GRAY2BGR); cv.line(v,*[tuple(map(int,q)) for q in e],(0,255,0),1)
    b=F.find(mem,C,H1)[0]; print(b[0]); e=b[1]*30+F.S[:2,2]; cv.line(v,*[tuple(map(int,q)) for q in e],(0,0,255),1)
    v=v[:430,:500]; h=cv.warpPerspective(C,F.S@H1,(500,430)); h[:100,:100]=(cv.resize(mem[0]+.4*mem[1],(100,100))*180).astype(np.uint8)[...,None]
    R.append(np.hstack([h,v]))
cv.imwrite('dbg.png',np.vstack(R))
