import sys; S='SCRATCH'; sys.path.insert(0,S)
from why import load, cv; import bench
for n,F in (('hard',load()),('earlier',bench.frames())):
    for i,f in enumerate(F): cv.imwrite(f'{S}/arena/frames/{n}_{i:02d}.png',f)
