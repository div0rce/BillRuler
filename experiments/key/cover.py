from tex import *
def stat(A,C,H0,H1,cl,eb):
    o=F.learn(A,H0,cl)
    if o is None: return None
    n=len(o[0]); x=int(15*o[3]); core=np.zeros((n,n),np.uint8); cv.line(core,(n//2-x,n//2),(n//2+x,n//2),1,3); c=o[0][core>0].mean()
    return round(float(c),2), round(float(F.search(o,C,H1,list(to(H1,to(Hi,eb))))[0][0]),2)
K=[];T=[]
for i in range(24):
    r=np.random.default_rng(i); b=bases[i%8].astype('f'); H0,H1=noisyH(r,.3),noisyH(r,.3)
    art=key_art(i); m=['steel','steel','dark','brass'][i%4]; A,ea,_=place(b,art,*spot(r,art),metal=m); C,eb,_=place(b,art,*spot(r,art),metal=m); K.append(stat(sensor(A,r),sensor(C,r,.08),H0,H1,list(to(H0,to(Hi,ea)+r.normal(0,1.5,(2,2)))),eb))
    if i<16: A,ea,_=put(b,*spot2(r)); C,eb,_=put(b,*spot2(r)); T.append(stat(sensor(A,r),sensor(C,r,.08),H0,H1,list(to(H0,to(Hi,ea))),eb))
print('key (cover, near score)',K); print('card',T)
