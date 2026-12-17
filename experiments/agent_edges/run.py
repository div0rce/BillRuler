"""python run.py module.py ... : one tracking run per module, scored under the original and the corrected truth."""
import sys, types, importlib.util; sys.path.insert(0, '../arena')
import cv2, numpy as np, arena
cv2.setNumThreads(2)
NEW = {'hard': np.float32([[200.3,161.2],[544.3,292],[454,419.5],[81,249]]), 'earlier': np.float32([[206,165.5],[558.5,297.5],[472.5,426],[85,257]])}
if __name__ == '__main__':
    load = importlib.util.spec_from_file_location
    for p in sys.argv[1:]:
        sp = load('cand', p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); log = []
        class Rec(m.Tracker):
            def update(s, im): c = super().update(im); log.append(c); return c
        class Play:
            def update(s, im): return log.pop(0)
        old = arena.TRUTH
        for nm, t, T in (('ORIGINAL truth', old, Rec), ('CORRECTED truth (ms column is a replay, ignore)', NEW, Play)):
            arena.TRUTH = t
            arena.importlib = types.SimpleNamespace(util=types.SimpleNamespace(spec_from_file_location=lambda *a: types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda x: None)), module_from_spec=lambda s, T=T: types.SimpleNamespace(Tracker=T)))
            print('\n##', p, nm, flush=True); arena.main(p)
        arena.TRUTH = old
