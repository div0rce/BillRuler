from try_ import *
import edges2 as e2,edges as e1
def view(im,T_,sets,name,h=26,z=14):
    out=[]
    for i in range(4):
        x,y=T_[i].astype(int); c=cv.copyMakeBorder(im,50,50,50,50,cv.BORDER_REPLICATE)[y+50-h:y+50+h,x+50-h:x+50+h].astype('f')
        c=np.uint8(np.clip((c-c.min())*255/np.ptp(c),0,255)); c=cv.resize(c,None,fx=z,fy=z,interpolation=cv.INTER_CUBIC)
        for P,L,col in sets:
            f=lambda p:tuple(int(v) for v in ((np.array(p)-(x-h,y-h)+.5)*z))
            if L: 
                for p,u in L[i]: cv.line(c,f(p),f(p+u),col,1,cv.LINE_AA)
            if not np.isnan(P[i,0]): cv.drawMarker(c,f(P[i]),col,cv.MARKER_CROSS,26,2)
        out.append(c)
    cv.imwrite(name,np.vstack([np.hstack(out[:2]),np.hstack([out[3],out[2]])]))
def lines(im,c,m=e2):
    c=np.float64(c);R=[]
    for i in range(4):
        L=[]
        for k,j in enumerate(((i+1)%4,(i-1)%4)):
            d=(c[j]-c[i])/np.linalg.norm(c[j]-c[i]); n=np.array([d[1],-d[0]])*(1 if k==0 else -1)
            L.append(m.line(im,c[i],c[j],n,m.STRETCH['long' if {i,j} in ({0,1},{2,3}) else 'short'])[:2])
        R.append(L)
    return R
if __name__=='__main__':
    e2.STRETCH={'long':(.03,.14),'short':(.08,.45)};e2.W=2;e2.CLIP=.3
    for n in T:
        G=arena.FR[n][6:] if n=='hard' else arena.FR[n]
        im=np.mean(G,0).round().astype(np.uint8); r=None
        for f in G: r=b.stabilize(r,b.locate(f,r))
        P,S=e2.paper_corners(im,r[1],True,0);print(n,'err',np.linalg.norm(P-T[n],axis=1).round(1),'print',np.linalg.norm(r[1]-T[n],axis=1).round(1),P.round(1).tolist(),S.round(2).tolist())
        view(im,T[n],[(T[n],None,(0,0,255)),(r[1],None,(0,200,0)),(P,lines(im,r[1]),(255,120,0))],f'view_{n}.png')
