import sys,cProfile,pstats; sys.path.insert(0,'../arena')
import cv2 as cv,arena; cv.setNumThreads(2); import sift_xfeat as m
g=cv.cvtColor(arena.FR['hard'][0],cv.COLOR_BGR2GRAY); T=arena.TRUTH['hard']
print('keypoints',len(m.scan[0])); m.correct(g,T,40)
p=cProfile.Profile(); p.enable(); [m.correct(g,T,40) for _ in range(10)]; p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(8)
