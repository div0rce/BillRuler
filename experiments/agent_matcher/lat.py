import sys,time; sys.path.insert(0,'../arena')
import numpy as np,cv2 as cv,arena; cv.setNumThreads(2)
import sift_xfeat as m; b=m.b
F=[arena.noisy(arena.FR['hard'][i%len(arena.FR['hard'])],np.random.default_rng(i),.4,1.1) for i in range(15)]
def med(nm,f):
    t=[]
    for im in F: s=time.time(); f(im); t.append((time.time()-s)*1000)
    print(nm,'median',round(np.median(t)),'min',round(min(t)),'max',round(max(t)))
T=arena.TRUTH['hard']; g=lambda i:cv.cvtColor(i,cv.COLOR_BGR2GRAY)
med('old detect',lambda i:b.detect(i,strict=True)); med('new find',m.find); med(' sift extract',b.extract); med(' one correct()',lambda i:m.correct(g(i),T,40)); med(' align x4',lambda i:b.align(i,T,4))
import torch; sys.path.insert(0,'dl/xfeat'); from modules.model import XFeatModel
torch.set_num_threads(2); torch.set_grad_enabled(False)
n=XFeatModel().eval(); n.load_state_dict(torch.load('dl/xfeat/weights/xfeat.pt',map_location='cpu')); x=torch.rand(1,1,224,480)
med('net ort cpu',lambda i:m.net.run(None,{'gray':x.numpy()})); med('net torch cpu',lambda i:n(x))
n=n.to('mps'); y=x.to('mps'); n(y)[0].cpu(); med('net torch mps',lambda i:n(y)[0].cpu())
