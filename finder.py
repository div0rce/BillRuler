"""Find the bill anywhere in a photo with XFeat, a small open-source network (Apache 2.0).

Three steps: 1. match the photo to the scan and get a rough outline. 2. flatten the bill with that
outline and match again. Now each spot may only match nearby, so repeated engraving cannot fool it.
3. After align(), match once more. If the print is still shifted, the lock is wrong, so return None.
XFeat: Potje et al., CVPR 2024, github.com/verlab/accelerated_features
"""
import threading
from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort
from tracker import align, carry, detect_sift, flat_frame, scans, soft_affine

options = ort.SessionOptions()
options.intra_op_num_threads = 2
net = ort.InferenceSession(str(Path(__file__).with_name("models") / "xfeat.onnx"), options, providers=['CPUExecutionProvider'])
W, H = 608, 608          # room for the scan at any angle
BILL = 480, 204          # size of the bill when flattened, same as align()


def describe(gray):
    """Gray image -> up to 1500 keypoints and a 64-number descriptor for each."""
    h, w = gray.shape
    # The network needs sides that divide by 32. Pad by repeating the edge.
    canvas = np.float32(cv.copyMakeBorder(gray, 0, -h % 32, 0, -w % 32, cv.BORDER_REPLICATE)) / 255
    desc, heat, trust = (x[0] for x in net.run(None, {'gray': canvas[None, None]}))
    # A keypoint is a local peak of the heat map.
    heat = heat[0]
    ys, xs = np.where((heat == cv.dilate(heat, np.ones((5, 5)))) & (heat > .05))
    inside = (xs < w - 4) & (ys < h - 4)
    xs, ys = xs[inside], ys[inside]
    # cv.remap takes at most 32767 spots, and a big sharp photo has more peaks. Keep the strongest.
    strong = np.argsort(-heat[ys, xs])[:30000]
    xs, ys = xs[strong], ys[strong]
    if not len(xs):
        return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32)  # a blank picture
    # Descriptors exist once per 8x8 cell, so read between cells.
    u, v = ((xs + .5) / 8 - .5).astype('f')[None], ((ys + .5) / 8 - .5).astype('f')[None]
    read = lambda grid: np.stack([cv.remap(c, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[0] for c in grid], 1)
    best = np.argsort(-heat[ys, xs] * read(trust)[:, 0])[:1500]
    d = read(desc)[best]
    return np.float32(np.c_[xs, ys][best]), d / np.linalg.norm(d, axis=1, keepdims=True)


def match(a, c, reach=None):
    """Pairs that pick each other as best match. reach limits how far a spot may move."""
    if not len(a[0]) or not len(c[0]):
        return a[0][:0], c[0][:0]
    alike = a[1] @ c[1].T
    if reach:
        alike[np.linalg.norm(a[0][:, None] - c[0][None], axis=2) > reach] = -1
    to, back = alike.argmax(1), alike.argmax(0)
    i = np.where((back[to] == np.arange(len(to))) & (alike.max(1) > .7))[0]
    return a[0][i], c[0][to[i]]


# The network does not understand rotation, so describe every scan at 8 angles, once.
turns, upright = {}, {}
for side, scan in scans.items():
    turns[side] = []
    for angle in range(0, 360, 45):
        M = cv.getRotationMatrix2D((240, 102), angle, .85)
        M[:, 2] += [W/2 - 240, H/2 - 102]
        points, d = describe(cv.warpAffine(scan, M, (W, H), borderValue=128))
        turns[side].append((cv.transform(points[None], cv.invertAffineTransform(M))[0], d))
    upright[side] = describe(scan)


def flatten(gray, corners):
    M = cv.getPerspectiveTransform(flat_frame, np.float32(corners))
    return M, cv.warpPerspective(gray, M, BILL, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def corner_shift(before, after):
    """How far the print near each corner moved. Each corner gets its own fit, as in align()."""
    out = []
    for corner in flat_frame:
        near = np.exp(-(((before - corner) / BILL / (.35, .64)) ** 2).sum(1))
        fit, _ = soft_affine(before, after, near)
        out.append(corner @ fit[:2] + fit[2])
    return np.float32(out)


def find(photo, sides=tuple(scans)):
    """Photo -> (pixel-to-mm homography, corners, support, side), or None if not sure."""
    seen = describe(cv.cvtColor(photo, cv.COLOR_BGR2GRAY))
    # Rough outline. Try the three sides and turns with the most matches.
    rough, most = None, 11
    pairs = sorted(((*match(turn, seen), name) for name in sides for turn in turns[name]), key=lambda p: -len(p[0]))
    for a, c, name in pairs[:3]:
        if len(a) < 12:
            continue
        M, mask = cv.findHomography(a, c, cv.RANSAC, 8, maxIters=500)
        if M is not None and mask.sum() > most:
            rough, most, side = M, mask.sum(), name
    if rough is not None:
        return lock(photo, cv.perspectiveTransform(flat_frame[None], rough)[0], side)


def lock(photo, corners, side):
    """Rough outline -> exact result, or None if the print does not confirm it."""
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    for reach in (80, 40):
        if not cv.isContourConvex(corners) or cv.contourArea(corners) < 3500:
            return
        # Flatten the bill, match nearby, move each corner.
        M, flat = flatten(gray, corners)
        a, c = match(upright[side], describe(flat), reach)
        if len(a) < 40:
            return
        corners = cv.perspectiveTransform(corner_shift(a, c)[None], M)[0]
    found = align(photo, corners, 4, side)
    # Still shifted after align()? Then it locked on to the wrong print.
    if found and leftover(gray, found[1], side) < 12:
        return found


def leftover(gray, corners, side):
    """Biggest shift still left at a corner, out of 480 pixels of bill length."""
    a, c = match(upright[side], describe(flatten(gray, corners)[1]), 40)
    return np.linalg.norm(corner_shift(a, c) - flat_frame, axis=1).max() if len(a) >= 40 else np.inf


def detect(photo):
    """For single photos: XFeat first, then SIFT if XFeat is not sure."""
    return find(photo) or detect_sift(photo)


class Search:
    """Runs XFeat in the background, because it is too slow to run on every frame."""

    def __init__(self):
        self.thread = self.found = None
        self.empty = 0  # searches in a row that found nothing
        self.photos = []  # every frame since the search began

    def start(self, photo, known=None):
        """Begin a search, unless one is still running. known is the result to double-check."""
        if self.thread is None:
            self.photos = [photo]
            self.thread = threading.Thread(target=self.work, args=[photo, known], daemon=True)
            self.thread.start()

    def work(self, photo, known):
        if known:
            # Check only the bill we follow, so two bills on the desk cannot fight.
            corners, side = known[1], known[3]
            self.found = lock(photo, corners, side) or find(photo, [side])
        else:
            self.found = find(photo)

    def result(self, photo):
        """The finished search moved onto the newest frame, or None."""
        if self.thread is None:
            return
        self.photos.append(photo)
        if self.thread.is_alive():
            return
        self.thread = None
        self.empty = 0 if self.found else self.empty + 1
        if self.found:
            corners, side = self.found[1], self.found[3]
            for before, after in zip(self.photos, self.photos[1:]):
                corners = carry(before, after, corners, side)
                if corners is None:
                    return
            return align(photo, corners, 2, side)

    def wait(self):
        """Let a running search end. Quitting in the middle of one prints errors."""
        if self.thread:
            self.thread.join()
