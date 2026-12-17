import sys; from ev3 import *
def tile(i):
    cv.setNumThreads(1); r=np.random.default_rng(i); art=key_art(i,r.uniform(1.9,2.4)); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r,.3,.02),noisyH(r,.3,.02)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    mem=F.learn(A,H0,list(to(H0,to(Hi,ea)+r.normal(0,1.5,(2,2))))); s,e=F.search(mem,C,H1)[0]
    if s>.6: return i,m,s,None
    V=np.array([[30,0,208],[0,30,261],[0,0,1.]]); V[:2,2]-=0
    def crop(X,H,ends,look=None):
        c=(np.float32(to(H,to(Hi,ends))).mean(0))*60; W=np.array([[60,0,100-c[0]],[0,60,100-c[1]],[0,0,1.]])
        if look is None: return cv.warpPerspective(X,W@H,(200,200))
        l=cv.warpPerspective(cv.cvtColor(X,cv.COLOR_BGR2Lab),W@H,(200,200),borderValue=look[1].tolist()); return cv.cvtColor(np.uint8(F.likeness(l,look)*255),cv.COLOR_GRAY2BGR)
    z=np.zeros((200,200,3),np.uint8); q=np.uint8(np.clip(mem[0]*155+mem[1]*100,0,255)); q=cv.resize(q,(200,200)); z[:]=q[...,None]
    t=np.hstack([crop(A,H0,ea),z,crop(C,H1,eb),crop(C,H1,eb,mem[2])]); cv.putText(t,f'{i} {m} {s:.2f}',(4,14),0,.45,(0,255,255),1); return i,m,s,t
if __name__=='__main__':
    with Pool(6) as p: o=p.map(tile,range(72))
    T=[x[3] for x in o if x[3] is not None][:14]; T+= [T[0]*0]*(len(T)%2); print([(x[0],x[1],round(float(x[2]),2)) for x in o if x[3] is not None])
    cv.imwrite('fail.png',np.vstack([np.hstack(T[i:i+2]) for i in range(0,len(T),2)]))
