import sys,time; from sim import *; import bill as F; from multiprocessing import Pool
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
def one(a):
    i,px,sc,opt=a; cv.setNumThreads(2); exec(opt,globals())
    r=np.random.default_rng(i); art=key_art(i,r.uniform(1.9,2.4)); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r,px,sc),noisyH(r,px,sc)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    E=sensor(ba,r,.08); h=sensor(hand(place(ba,art,pb+np.array([0,-.3]),ab+8,lift=r.uniform(1.1,1.4),metal=m)[0],r,to(Hi,[pb])[0]),r,.08)
    O=sensor(place(ba,key_art(i+1),pb,ab,metal=['dark','brass','steel','steel'][i%4])[0],r,.08)
    mem=F.learn(A,H0,list(to(H0,to(Hi,ea)+r.normal(0,1.5,(2,2)))))
    if mem is None: return i,m,None
    F.search(mem,C,H1); t=time.perf_counter(); f=F.search(mem,C,H1); t=time.perf_counter()-t
    t2=time.perf_counter(); n=F.search(mem,C,H1,list(to(H1,to(Hi,eb)))); t2=time.perf_counter()-t2
    g=to(Ht,to(np.linalg.inv(H1),f[0][1])); e=np.linalg.norm(g-eb,axis=1).max(); e2=np.linalg.norm(g[::-1]-eb,axis=1).max()
    s=[[q[0] for q in F.search(mem,X,H1)[:2]] for X in (E,h,O)]
    return i,m,[f[0][0],f[1][0],min(e,e2),e2<e,*sum(s,[]),t,t2,n[0][0]]
if __name__=='__main__':
    N,px,sc=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); opt=sys.argv[4] if len(sys.argv)>4 else 'pass'
    with Pool(1) as p: out=p.map(one,[(i,px,sc,opt) for i in range(N)],chunksize=4)
    none=[o for o in out if o[2] is None]; ok=[o for o in out if o[2]]; a=np.array([o[2] for o in ok],float); met=np.array([o[1] for o in ok])
    print('N',N,'noise',px,sc,opt,'no template',len(none),[o[1] for o in none],'ms',(np.median(a[:,10:12],0)*1e3).round(),'flip',a[:,3].mean().round(3))
    pc=[0,5,10,25,50,90,95,99,100]; print('pct',pc)
    for n,c in (('present',0),('absent',4),('hand',6),('other',8)): print(n,np.percentile(a[:,c],pc).round(2),'margin',np.percentile(a[:,c]-a[:,c+1],[0,5,10,50,95,100]).round(2))
    good=a[:,2]<.25
    print('near at truth pct',np.percentile(a[:,12],pc).round(2),'flip if accepted',a[(a[:,0]>.6),3].mean().round(3))
    for th in (.55,.58,.6,.63):
      for mg in (.03,.06):
        acc=lambda c:(a[:,c]>th)&(a[:,c]-a[:,c+1]>mg)
        print(th,mg,'success',(acc(0)&good).sum()/N,{k:((acc(0)&good)[met==k]).mean().round(2) for k in ('steel','dark','brass')},'wrong',(acc(0)&~good).mean().round(3),'absent',acc(4).mean().round(3),'hand',acc(6).mean().round(3),'other',acc(8).mean().round(3),'err med/95',np.percentile(a[acc(0)&good][:,2],[50,95]).round(3))
