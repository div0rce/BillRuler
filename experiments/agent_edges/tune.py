from clean import *
import itertools
sigs={'ratio':lambda s:s[...,0]/(s[...,2]+8),'blue':lambda s:s[...,0]/120,'logB':lambda s:np.log(s[...,0]+8)/2,'mix':lambda s:s[...,0]/(s[...,2]+8)+s[...,0]/400}
src=open('edges2.py').read().replace('ratio=s[...,0]/(s[...,2]+8)','ratio=SIG(s)')
open('edges3.py','w').write(src)
import edges3 as e3
data={}
for n in T:
    G=arena.FR[n][6:] if n=='hard' else arena.FR[n]; r=None
    for f in G: r=b.stabilize(r,b.locate(f,r))
    data[n]=(np.mean(G,0).round().astype(np.uint8),r[1])
R=[]
for (sn,s),lo,sh,W,C in itertools.product(sigs.items(),[(.02,.10),(.03,.14),(.05,.16)],[(.04,.2),(.04,.3),(.08,.45)],[1,2,3],[.15,.3,.6]):
    e3.SIG=s;e3.STRETCH={'long':lo,'short':sh};e3.W=W;e3.CLIP=C
    er={n:np.linalg.norm(e3.paper_corners(*data[n],False,0)-T[n],axis=1) for n in T}
    q=np.r_[er['earlier'],er['hard'][2]]
    R.append((np.nan_to_num(q,nan=12).mean(),sn,lo,sh,W,C,er['earlier'].round(1).tolist(),er['hard'].round(1).tolist()))
R.sort(key=lambda x:x[0])
for x in R[:25]: print(round(x[0],2),*x[1:])
for sn in sigs: print(sn,np.median([x[0] for x in R if x[1]==sn]).round(2),[ (str(v),np.median([x[0] for x in R if x[1]==sn and x[k]==v]).round(2)) for k in (2,3,4,5) for v in sorted({x[k] for x in R})])
