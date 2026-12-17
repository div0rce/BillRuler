"""The baseline's align() with two swappable parts: MATCH (how spots are followed from the
scan to the flattened frame) and FIT (one homography for the whole bill, or one fit per corner).
Everything else (SIFT start, lighting normalisation, accept rules, stabilize) is the baseline's own."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + '/../arena')
import cv2 as cv, numpy as np, baseline_bill as b
cv.setNumThreads(2)
W, H = b.FLAT
SPOTS = b.spots[:, 0]

def sample(field):
    """Read a dense H x W x C field at the scan's spots, bilinearly."""
    s = SPOTS.astype('f')
    return cv.remap(field, s[:, :1], s[:, 1:], cv.INTER_LINEAR).reshape(len(s), -1)

def lk(ref, flat, colour):
    moved, ok, _ = cv.calcOpticalFlowPyrLK(ref, flat, b.spots, None, winSize=(25, 25))
    back, ret, _ = cv.calcOpticalFlowPyrLK(flat, ref, moved, None, winSize=(25, 25))
    good = ((ok & ret).ravel() > 0) & (np.linalg.norm((back - b.spots)[:, 0], axis=1) < 1)
    return moved[:, 0], good.astype('f')

def per_corner(before, after, trust):
    whole, _ = b.soft_affine(before, after, trust)
    guess = b.flat_frame @ whole[:2] + whole[2]
    corners, used = guess.copy(), np.zeros(len(before), bool)
    for i, corner in enumerate(b.flat_frame):
        off = np.abs(before - corner) / b.FLAT
        near = np.exp(-((off / (.35, .64)) ** 2).sum(1)) * trust
        fit, miss = b.soft_affine(np.r_[before, b.flat_frame], np.r_[after, guess], np.r_[near, np.full(4, .3)])
        corners[i] = corner @ fit[:2] + fit[2]
        used |= (off < .5).all(1) & (miss[:-4] < 3)
    return corners, used

def one_plane(before, after, trust):
    """A single robust homography for the whole bill: what planar trackers assume."""
    G, _ = cv.findHomography(before, after, cv.USAC_MAGSAC, 3)
    if G is None: return None, None
    for spread in (4, 2, 2, 2):   # same soft weighting as the baseline, so only the model differs
        miss = np.linalg.norm(cv.perspectiveTransform(before[None], G)[0] - after, axis=1)
        w = trust / (1 + (miss / spread) ** 2) ** 2
        G = dlt(before, after, w)
    miss = np.linalg.norm(cv.perspectiveTransform(before[None], G)[0] - after, axis=1)
    return cv.perspectiveTransform(b.flat_frame[None], G)[0], miss < 3

def dlt(p, q, w):
    s = np.array([W, H]); x, y = (p / s).T; u, v = (q / s).T; o, z = np.ones_like(x), np.zeros_like(x)
    A = np.r_[np.c_[x, y, o, z, z, z, -u*x, -u*y], np.c_[z, z, z, x, y, o, -v*x, -v*y]]
    r = np.sqrt(np.r_[w, w])
    h = np.linalg.lstsq(A * r[:, None], np.r_[u, v] * r, rcond=None)[0]
    S = np.diag([1 / W, 1 / H, 1])
    return np.linalg.inv(S) @ np.r_[h, 1].reshape(3, 3) @ S

def align(photo, corners, passes, match, fit):
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    for _ in range(passes):
        M = cv.getPerspectiveTransform(b.flat_frame, np.float32(corners))
        flag = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        flat = b.even(cv.warpPerspective(gray, M, b.FLAT, flags=flag))
        after, trust = match(b.flat_ref, flat, lambda: cv.warpPerspective(photo, M, b.FLAT, flags=flag))
        good = trust > .05
        if good.sum() < 40: return
        out, used = fit(SPOTS[good].astype('f'), after[good].astype('f'), trust[good].astype('f'))
        if out is None: return
        corners = cv.perspectiveTransform(np.float32(out)[None], M)[0]
    if used.sum() < max(40, .5 * len(used)) or not cv.isContourConvex(corners) or cv.contourArea(corners) < 3500: return
    support = cv.contourArea(cv.convexHull(SPOTS[good][used].astype('f'))) / (W * H)
    return cv.getPerspectiveTransform(corners, b.bill_plane), corners, support

class Tracker:
    match, fit, passes = staticmethod(lk), staticmethod(per_corner), 2
    r = raw = None; miss = 10
    from_raw = False   # search from last measured corners, not from the smoothed ones we show
    def smooth(s, old, new): return b.stabilize(old, new)
    def update(s, im):
        at = s.raw if s.from_raw else s.r
        f = align(im, at[1], s.passes, s.match, s.fit) if at else None
        if not (f and f[2] >= .32): f = b.detect(im, None, strict=True)
        s.miss = 0 if f and f[2] >= .32 else s.miss + 1
        if not s.miss or s.miss > 10: s.raw, s.r = f, s.smooth(s.r, f)
        return s.r and s.r[1]
