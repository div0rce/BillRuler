import sys,time,importlib; from sim import *; import find2 as F
to=lambda H,p: cv.perspectiveTransform(np.float32([p]),H)[0]
N=int(sys.argv[1]); px=float(sys.argv[2]); sc=float(sys.argv[3]); ms=[]
if len(sys.argv)>4: exec(sys.argv[4])
print('i metal fg | present: s1 s2 err flip | absent s1 s2 | hand s1 s2 | otherkey s1 s2')
rows=[]
for i in range(N):
    r=np.random.default_rng(i); art=key_art(i); m=['steel','steel','dark','brass'][i%4]
    pa,aa=spot(r,art); pb,ab=spot(r,art); ba=bases[i%8].astype('f'); H0,H1=noisyH(r,px,sc),noisyH(r,px,sc)
    A,ea,_=place(ba,art,pa,aa,metal=m); A=sensor(A,r); C,eb,_=place(ba,art,pb,ab,metal=m); C=sensor(C,r,.08)
    E=sensor(ba,r,.08); h=sensor(hand(place(ba,art,pb+np.array([0,-.3]),ab+8,lift=1.2,metal=m)[0],r,to(Hi,[pb])[0]),r,.08)
    O=sensor(place(ba,key_art(i+1),pb,ab,metal=['dark','brass','steel','steel'][i%4])[0],r,.08)
    clicks=to(H0,to(Hi,ea)+r.normal(0,1.5,(2,2))); mem=F.learn(A,H0,clicks)
    if mem is None: print(i,m,'no template'); continue
    if i==0: F.find(mem,C,H1)
    t=time.perf_counter(); f=F.find(mem,C,H1); ms.append(time.perf_counter()-t)
    g=to(Ht,to(np.linalg.inv(H1),f[0][1])); e=np.linalg.norm(g-eb,axis=1).max(); e2=np.linalg.norm(g[::-1]-eb,axis=1).max()
    s=[[q[0] for q in F.find(mem,X,H1)[:2]] for X in (E,h,O)]
    rows.append([f[0][0],f[1][0],min(e,e2),e2<e,*sum(s,[])])
    if min(e,e2)>.25: print(i,m,int(mem[1].sum()),'|',*(f'{v:.2f}' for v in rows[-1]))
a=np.array(rows,float); print('ms',np.median(ms)*1e3,'err<.25',(a[:,2]<.25).mean(),'flip',a[:,3].mean(),'median err',np.median(a[:,2]))
for n,c in (('present',0),('absent',4),('hand',6),('other',8)): print(n,'s1 pct 5/25/50/75/95/100',np.percentile(a[:,c],[0,5,25,50,75,95,100]).round(2),'margin',np.percentile(a[:,c]-a[:,c+1],[0,5,50,95,100]).round(2))
