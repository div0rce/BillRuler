import cv2;cv2.setNumThreads(2)
from clean import *
import onnxruntime as o,time,pickle
from run import NEW
op=o.SessionOptions();op.intra_op_num_threads=2
s=o.InferenceSession('dl/vitt.onnx',op,providers=['CPUExecutionProvider'])
base=pickle.load(open('base.pkl','rb'))
for n,(im,c) in base.items():
    for how,(pts,lab) in {'box':(np.float32([c.min(0),c.max(0)]),[2,3]),'points':(np.float32([c.mean(0)+(p-c.mean(0))*.6 for p in c]),[1]*4)}.items():
        x=np.float32(im[:,:,::-1].transpose(2,0,1)[None]/255);t=time.time()
        L,iou,_=s.run(None,{'batched_images':x,'batched_point_coords':pts[None,None],'batched_point_labels':np.float32(lab)[None,None]});ms=(time.time()-t)*1000
        m=np.uint8(L[0,0,iou[0,0].argmax()]>=0);k=max(cv.findContours(m,0,2)[0],key=cv.contourArea);q=cv.approxPolyN(k,4,None,-1,True).reshape(-1,2).astype('f')
        near=np.array([k[:,0][np.linalg.norm(k[:,0]-p,axis=1).argmin()] for p in c])
        print(n,how,'quad err',[float(np.linalg.norm(q-p,axis=1).min().round(1)) for p in NEW[n]],'nearest mask point err',np.linalg.norm(near-NEW[n],axis=1).round(1),'area ratio',round(float(m.sum()/cv.contourArea(np.float32(NEW[n]))),2),'ms',round(ms))
