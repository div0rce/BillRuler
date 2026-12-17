import sys; from sim import *; import bill_orig as B
N=40; st=[]; gone=[]; hnd=[]; prox=[]
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
for i in range(N):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r),noisyH(r)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    E=sensor(ba,r,.08); h=sensor(hand(place(ba,art,np.array(pa)+[0,-.3],aa+8,lift=1.15,metal=m)[0],r,to(Hi,[pa])[0]),r,.08)
    px=to(Hi,ea)+r.normal(0,1.5,(2,2)); clicks=list(to(H0,px))
    fa,fc=B.extract(A),B.extract(C); mem=B.remember(fa,H0,clicks,A.shape)
    n=0 if mem is None else len(mem[1]); g=0; ok=False
    if mem is not None:
        g=sum(a.distance<.75*b.distance for a,b in cv.BFMatcher().knnMatch(mem[1],fc[1],k=2))
        out=B.relocate(mem,fc,H1); ok=bool(len(out)) and np.linalg.norm(to(Ht,to(np.linalg.inv(H1),out))-eb,axis=1).max()<.25
    bx=list(B.objects(A,(H0,PX))); cover=any(all(cv.pointPolygonTest(b,tuple(p),True)>=-.1 for p in clicks) for b,_,_ in bx)
    f=lambda X,H:len(B.follow(A,X,(H0,),(H,),[],clicks)[1])==2
    st.append((n,g,ok,cover)); gone.append(f(E,H0)); hnd.append(f(h,H0)); prox.append(f(C,H1))
s=np.array(st); print('features median',np.median(s[:,0]),'good matches median',np.median(s[:,1]),'frames>=4 good',(s[:,1]>=4).mean(),'relocate ok',s[:,2].mean(),'rectangle seen',s[:,3].mean())
print('follow() claims tracked: key gone',np.mean(gone),'hand',np.mean(hnd),'key elsewhere',np.mean(prox))
