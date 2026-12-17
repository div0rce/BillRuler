import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import baseline_bill as b
class Tracker:
    r=None; miss=10
    def update(s,im):
        f=b.locate(im,s.r); s.miss=0 if f and f[2]>=.32 else s.miss+1
        if not s.miss or s.miss>10: s.r=b.stabilize(s.r,f)
        return s.r and s.r[1]
