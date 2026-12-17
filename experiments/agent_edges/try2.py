import sys;from try_ import *
import edges2 as e2,itertools,warnings;warnings.filterwarnings('ignore')
def data(k=14):
    rng=np.random.default_rng(0);D=[]
    for n in T:
        for lab,lo,hi in (('lit',.8,1.15),('dark',.35,.5)):
            r=None;L=[]
            for q in range(k):
                im=arena.noisy(arena.FR[n][q%len(arena.FR[n])],rng,lo,hi); r=b.stabilize(r,b.locate(im,r)); L.append((im,r[1]))
            D.append((n,lab,L))
    return D
if __name__=='__main__':
    import pickle,os
    if not os.path.exists('d.pkl'): pickle.dump(data(),open('d.pkl','wb'))
    D=pickle.load(open('d.pkl','rb'))
    for lo_,sh,W,C in itertools.product([(.03,.16),(.02,.10)],[(.08,.45),(.1,.8)],[2,3],[.15,.3]):
        e2.STRETCH={'long':lo_,'short':sh};e2.W=W;e2.CLIP=C;print(lo_,sh,W,C)
        for n,lab,L in D:
            v,s=zip(*[e2.paper_corners(i,c,True,.0) for i,c in L]);v=np.array(v)
            print('  ',n,lab,'err',np.round(np.linalg.norm(np.nanmedian(v,0)-T[n],axis=1),1),'std',np.round(np.nanstd(v,0).max(1),2),'found',(~np.isnan(v[...,0])).mean(0).round(2),'score',np.median(s,0).round(2).tolist())
