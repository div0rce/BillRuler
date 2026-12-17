import cv2 as cv,glob,numpy as np
fs=sorted(glob.glob('../real/*.jpg'))
ims=[cv.imread(f)[28:478] for f in fs]
for f in ims: print(f.shape, f.mean())
for i in (0,4): cv.imwrite(f'v{i}.png',np.vstack([np.hstack(ims[i:i+2]),np.hstack(ims[i+2:i+4])]))
H=cv.getPerspectiveTransform(np.float32([[207,167],[563,300],[472,427],[89,262]]),np.float32([[0,0],[6.14,0],[6.14,2.61],[0,2.61]]))
print(H, cv.perspectiveTransform(np.float32([[[0,0],[800,0],[800,450],[0,450]]]),H))
