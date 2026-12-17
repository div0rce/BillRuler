"""Follow-step cost only, 2 threads. python timing.py module..."""
import sys,time,importlib,numpy as np,cv2 as cv,os
import flowtrack as f
try:
    import torch; torch.set_num_threads(2)
except ImportError: pass
im=[cv.imread(f.HERE+f'/../arena/frames/hard_{i:02d}.png') for i in range(8)]
for n in sys.argv[1:]:
    m=importlib.import_module(n); t=m.Tracker(); t.update(im[0]); W=[];P=[]
    for i in range(int(os.getenv('REPS',40))):
        a,c=time.perf_counter(),time.process_time(); t.update(im[i%8]); W.append(time.perf_counter()-a); P.append(time.process_time()-c)
    print(f'{n:16s} wall min {min(W)*1e3:6.1f}  median {np.median(W)*1e3:6.1f}  cpu-time median {np.median(P)*1e3:6.1f} ms',flush=True)
