import sys,time,cProfile,pstats; sys.path.insert(0,'../arena')
import numpy as np,cv2 as cv,arena; cv.setNumThreads(2); import matcher as m
im=arena.FR['hard'][0]; m.find(im)
g=cv.cvtColor(im,cv.COLOR_BGR2GRAY); x=np.zeros((1,1,480,800),'f')
for nm,x in dict(full=np.float32(g[:448]).reshape(1,1,448,800)/255,bill=np.zeros((1,1,224,480),'f')).items():
    t=[]; 
    for _ in range(9): s=time.time(); m.net.run(None,{'gray':x}); t.append(time.time()-s)
    print(nm,'net ms',round(np.median(t)*1000),round(min(t)*1000))
p=cProfile.Profile(); p.enable(); [m.find(im) for _ in range(5)]; p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(9)
