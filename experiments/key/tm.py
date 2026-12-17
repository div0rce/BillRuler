import time,cv2; cv2.setNumThreads(2); from sim import *; import bill_t as F
def mn(f,n=25):
    t=[]; 
    for _ in range(n): a=time.perf_counter(); f(); t.append(time.perf_counter()-a)
    return f'min {min(t)*1e3:.1f} med {np.median(t)*1e3:.1f}'
if __name__=='__main__':
    r=np.random.default_rng(0); art=key_art(0); p,a=spot(r,art); A,e,_=place(bases[0].astype('f'),art,p,a); A=sensor(A,r); m=F.learn(A,Ht,list(e))
    print('search',mn(lambda:F.search(m,A,Ht)),'| near',mn(lambda:F.search(m,A,Ht,list(e))),'| learn',mn(lambda:F.learn(A,Ht,list(e))),'| SIFT extract',mn(lambda:F.extract(A)))
    lab=cv.warpPerspective(cv.cvtColor(A,cv.COLOR_BGR2Lab),Ht,(600,600)); print('like',mn(lambda:F.likeness(lab,m[2])))
    s=F.likeness(lab,m[2]); th=[cv.resize(v,None,fx=1/3,fy=1/3,interpolation=cv.INTER_AREA) for v in (s,m[0],m[1])]
    print('coarse one',mn(lambda:F.compare_shape(*th,20)),'fine one',mn(lambda:F.compare_shape(s[:108,:108],m[0],m[1],20)),m[0].shape)
