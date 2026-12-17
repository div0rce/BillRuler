import cv2 as cv, glob, numpy as np
bases=[cv.imread(f)[28:478] for f in sorted(glob.glob('SCRATCH/real/*.jpg'))]
# the screenshots carry the app's drawn outline, the live camera does not: paint it out
def unline(b):
    h=cv.cvtColor(b,cv.COLOR_BGR2HSV); m=cv.inRange(h,(48,110,130),(72,255,255))
    return cv.inpaint(b,cv.dilate(m,np.ones((3,3)),iterations=2),4,cv.INPAINT_TELEA)
bases=[unline(b) for b in bases]
PX=np.float32([[207,167],[563,300],[472,427],[89,262]]); IN=np.float32([[0,0],[6.14,0],[6.14,2.61],[0,2.61]])
Ht=cv.getPerspectiveTransform(PX,IN); Hi=np.linalg.inv(Ht)
S=120                                    # key art pixels per inch
free=np.zeros((450,800),np.uint8)
for p in ([(410,205),(480,232),(590,235),(690,260),(700,340),(770,425),(730,446),(490,446),(575,300)],[(105,300),(240,348),(455,438),(440,446),(40,446)],[(10,190),(80,160),(130,120),(290,150),(400,165),(480,175),(484,222),(400,200),(215,155),(85,245),(5,285)]):
    cv.fillPoly(free,[np.int32(p)],255)

def key_art(seed=0, length=2.2):
    """height map, alpha; key lies along +x, tip..bow; centre at art centre"""
    r=np.random.default_rng(seed); n=int(3.4*S); a=np.zeros((n,n),np.uint8); c=n//2
    L=int(length*S); x0=c-L//2; bow=int(r.uniform(.40,.48)*S); bl=int(r.uniform(.13,.17)*S)
    cx=x0+bow
    kind=seed%3
    if kind==0: cv.circle(a,(cx,c),bow,255,-1)
    elif kind==1: cv.ellipse(a,(cx,c),(bow,int(bow*.85)),0,0,360,255,-1); cv.rectangle(a,(cx-int(.2*S),c-int(bow*.95)),(cx+int(.2*S),c+int(bow*.95)),255,-1)
    else: cv.fillPoly(a,[np.int32([[cx+bow*np.cos(t),c+bow*np.sin(t)] for t in np.arange(6)*np.pi/3])],255)
    cv.rectangle(a,(cx,c-bl),(x0+L-int(.1*S),c+bl),255,-1)
    cv.fillPoly(a,[np.int32([[x0+L-int(.1*S),c-bl],[x0+L,c],[x0+L-int(.1*S),c+bl]])],255)
    cv.circle(a,(x0+int(.17*S),c),int(.1*S),0,-1)
    x=cx+bow+int(.2*S)
    while x<x0+L-int(.15*S):                                # teeth
        d=int(r.uniform(.05,.16)*S); w=int(.09*S)
        cv.fillPoly(a,[np.int32([[x-w,c+bl+1],[x,c+bl-d],[x+w,c+bl+1]])],0); x+=int(.16*S)
    alpha=cv.GaussianBlur(a,(0,0),1.5).astype('f')/255
    h=cv.GaussianBlur(np.minimum(cv.distanceTransform((a>127).astype(np.uint8),cv.DIST_L2,5),6),(0,0),1.5)
    cv.line(g:=np.zeros((n,n),np.float32),(cx+bow,c-bl//3),(x0+L-int(.1*S),c-bl//3),3.,int(.05*S)) # groove
    tx=np.zeros((n,n),np.uint8); cv.putText(tx,'KW1',(cx-int(.12*S),c+int(.1*S)),0,.7,255,2); g+=tx*(1.5/255)
    h=h-cv.GaussianBlur(g,(0,0),1.2)*(a>127)
    return h,alpha,np.float32([[x0,c],[x0+L-1,c]])

COL={'steel':(188,192,196),'dark':(110,114,118),'brass':(95,160,190)}
def place(img,art,pos,ang,Hinv=Hi,metal='steel',lift=1.,shadow=.45,lightdir=(-.6,-.8)):
    """composite; returns image, ends in true inches, alpha in picture"""
    h,alpha,e=art; n=len(h); t=np.radians(ang); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    A=np.eye(3); A[:2,:2]=R*lift/S; A[:2,2]=np.array(pos)-A[:2,:2]@[n/2,n/2]
    P=Hinv@A
    gy,gx=np.gradient(h); lx,ly=np.array(lightdir)@R          # light fixed on desk, so shading turns
    s=gx*lx+gy*ly
    lum=np.clip(.78-.9*s+1.2*np.clip(-s-.25,0,1),.12,1.7)
    # broad sheen from a window, depends on orientation of the key
    yy,xx=np.mgrid[:n,:n]/S; lum*=1+.22*np.sin((xx*lx+yy*ly)*2.2+t*2)
    col=np.clip(lum[...,None]*np.float32(COL[metal]),0,255).astype('f')
    sz=(img.shape[1]*2,img.shape[0]*2); D=np.diag([2.,2.,1.]); D[0,2]=D[1,2]=.5
    M=D@P
    w=lambda x: cv.resize(cv.warpPerspective(cv.GaussianBlur(x,(0,0),.8),M,sz,flags=cv.INTER_LINEAR),img.shape[1::-1],interpolation=cv.INTER_AREA)
    al=w(alpha); co=w(col*alpha[...,None])
    sh=A.copy(); sh[:2,2]+=np.array([.05,.06])*(1+6*(lift-1))
    M=D@Hinv@sh; s2=cv.GaussianBlur(w(alpha),(0,0),2.5+25*(lift-1))
    out=img.astype('f')*(1-shadow*s2)[...,None]
    out=out*(1-al[...,None])+co
    ends=cv.transform(e[None],A[:2])[0].astype('f')
    return np.clip(out,0,255),ends,al

def sensor(img,r,bright=0):
    g=1+r.uniform(-bright,bright); o=img*g+r.uniform(-60,60)*bright
    return np.clip(o+r.normal(0,2.5,img.shape),0,255).astype(np.uint8)

def noisyH(r,px=2.,scale=.02):
    c=PX+r.normal(0,px,(4,2)); m=c.mean(0); c=(c-m)*(1+r.uniform(-scale,scale))+m
    return cv.getPerspectiveTransform(np.float32(c),IN)

def spot(r,art,tries=500,region=None):
    """random position/angle with the whole key on free desk"""
    region=free if region is None else region
    while True:
        p=r.uniform((-6,-9),(9,5.5)); a=r.uniform(0,360)
        q=cv.perspectiveTransform(np.float32([[p]]),Hi)[0,0]
        if not(0<q[0]<800 and 0<q[1]<450 and region[int(q[1]),int(q[0])]): continue
        q=cv.perspectiveTransform(cv.transform(art[2][None],cv.getRotationMatrix2D((len(art[0])/2,)*2,-a,1/S)+np.array([[0,0,p[0]-len(art[0])/2],[0,0,p[1]-len(art[0])/2]])).astype('f'),Hi)[0]
        if q.min()<14 or (q>[786,436]).any(): continue
        _,_,al=place(np.zeros((450,800,3),np.float32),art,p,a)
        if al.sum()>250 and (region[al>.2]>0).mean()>.97: return p,a

def hand(img,r,center):
    """skin coloured fingers + palm coming from the bottom edge to center (px)"""
    m=np.zeros(img.shape[:2],np.uint8); c=np.array(center,float); base=c+[r.uniform(-90,90),230]
    for k in range(4):
        tip=c+[(k-1.5)*26+r.uniform(-6,6),r.uniform(-12,22)]; cv.line(m,tuple(np.int32(tip)),tuple(np.int32(base+[(k-1.5)*22,0])),255,26,cv.LINE_AA)
    cv.ellipse(m,tuple(np.int32(base)),(75,130),0,0,360,255,-1)
    a=cv.GaussianBlur(m,(0,0),1.5).astype('f')/255
    d=cv.GaussianBlur(np.minimum(cv.distanceTransform(m,cv.DIST_L2,5),14),(0,0),3)/14
    col=np.float32([125,150,205])*(.55+.45*d)[...,None]
    sh=cv.GaussianBlur(np.roll(a,(6,8),(0,1)),(0,0),8)
    out=img*(1-.4*sh)[...,None]
    return out*(1-a[...,None])+col*a[...,None]
if __name__=='__main__':
    r=np.random.default_rng(1); rows=[]
    for i in range(6):
        art=key_art(i); p,a=spot(r,art); im,e,_=place(bases[i].astype('f'),art,p,a,metal=list(COL)[i%3] )
        if i==5: im=hand(place(bases[0].astype('f'),art,p,a,lift=1.3)[0],r,cv.perspectiveTransform(np.float32([[p]]),Hi)[0,0])
        rows.append(sensor(im,r,.08))
    cv.imwrite('demo.png',np.vstack([np.hstack(rows[i:i+2]) for i in (0,2,4)]))
