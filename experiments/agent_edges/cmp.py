import sys;sys.path.insert(0,'../arena')
import cv2 as cv,numpy as np,arena
def crop(im,x,y,h=22,z=15):
    c=cv.copyMakeBorder(im,50,50,50,50,cv.BORDER_REPLICATE)[y+50-h:y+50+h,x+50-h:x+50+h]
    c=np.uint8(np.clip((c.astype('f')-c.min())*255/(np.ptp(c)+1),0,255))
    c=cv.resize(c,None,fx=z,fy=z,interpolation=cv.INTER_NEAREST)
    for X in range(x-h,x+h):
        for Y in range(y-h,y+h):
            if X%10==0 and Y%10==0:
                p=((X-x+h)*z+z//2,(Y-y+h)*z+z//2); cv.circle(c,p,2,(0,0,255),-1); cv.putText(c,f'{X},{Y}',p,0,.32,(0,0,255),1)
    return c
if __name__=='__main__':
    H,E=arena.FR['hard'],arena.FR['earlier']
    for i,nm in enumerate(['TL','TR','BR','BL']):
        row=[crop(np.mean(G,0).astype(np.uint8),*arena.TRUTH[n][i].astype(int)) for n,G in (('hard',H[:6]),('hard',H[6:]),('earlier',E))]
        cv.imwrite(f'cmp_{nm}.png',np.hstack(row))
