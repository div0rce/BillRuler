"""Start-up detection: SIFT finds the bill roughly, XFeat corrects it, align() makes it exact, XFeat checks it.

XFeat is a small open-source network (Apache 2.0, 2.7 MB) that runs on onnxruntime. Once the bill is
flattened, each spot may only match a nearby spot, so similar engraving elsewhere cannot fool it.
"""
import os, sys
import cv2 as cv, numpy as np, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'arena'))
import baseline_bill as b

options = ort.SessionOptions()
options.intra_op_num_threads = 2
net = ort.InferenceSession(os.path.join(HERE, 'xfeat.onnx'), options, providers=['CPUExecutionProvider'])


def describe(flat):
    """Flattened bill -> keypoints and a 64-number descriptor for each."""
    h, w = flat.shape
    # The network needs sides that divide by 32. Pad by repeating the edge.
    image = np.float32(cv.copyMakeBorder(flat, 0, -h % 32, 0, -w % 32, cv.BORDER_REPLICATE)) / 255
    desc, heat, _ = net.run(None, {'gray': image[None, None]})
    # A keypoint is a local peak of the heat map.
    heat = heat[0,0]
    y, x = np.where((heat == cv.dilate(heat, np.ones((5, 5)))) & (heat > .05))
    inside = (x < w) & (y < h)
    x, y = x[inside], y[inside]
    strongest = np.argsort(-heat[y, x])[:800]
    x, y = np.float32(x[strongest]), np.float32(y[strongest])
    # Descriptors exist once per 8x8 cell, so read between the cells.
    d = np.stack([cv.remap(layer, (x[None] + .5) / 8 - .5, (y[None] + .5) / 8 - .5, cv.INTER_LINEAR,
                           borderMode=cv.BORDER_REPLICATE)[0] for layer in desc[0]], 1)
    return np.c_[x, y], d / np.linalg.norm(d, axis=1, keepdims=True)


scan = describe(cv.resize(b.ref, b.FLAT, interpolation=cv.INTER_AREA))


def correct(gray, corners, reach):
    """Match the flattened bill to the scan. Returns (better corners, biggest shift), or None.

    reach is how far a spot may move. Shifts are out of 480 pixels of bill length.
    """
    if not cv.isContourConvex(corners) or cv.contourArea(corners) < 3500:
        return
    M = cv.getPerspectiveTransform(b.flat_frame, np.float32(corners))
    spots, desc = describe(cv.warpPerspective(gray, M, b.FLAT, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP))
    if not len(spots):
        return
    alike = scan[1] @ desc.T
    alike[np.linalg.norm(scan[0][:,None] - spots[None], axis=2) > reach] = -1
    # Keep pairs that choose each other as their best match.
    to, back = alike.argmax(1), alike.argmax(0)
    good = (back[to] == np.arange(len(to))) & (alike.max(1) > .7)
    if good.sum() < 40:
        return
    before, after = scan[0][good], spots[to[good]]
    moved = []
    for corner in b.flat_frame:  # each corner trusts the print near it, as in align()
        near = np.exp(-(((before - corner) / b.FLAT / (.35, .64)) ** 2).sum(1))
        fit, _ = b.soft_affine(before, after, near)
        moved.append(corner @ fit[:2] + fit[2])
    shift = np.linalg.norm(moved - b.flat_frame, axis=1).max()
    return cv.perspectiveTransform(np.float32(moved)[None], M)[0], shift


def rough(photo, frame=None):
    """The SIFT + RANSAC part of detect(), unchanged. Returns corners or None."""
    points, desc = frame or b.extract(photo)
    if len(points) < 8:
        return
    pairs = cv.BFMatcher().knnMatch(desc, b.features, k=2)
    good = [p for p, q in pairs if p.distance < 0.75 * q.distance]
    if len(good) < 8:
        return
    pixels = np.float32([points[m.queryIdx].pt for m in good])
    H, mask = cv.findHomography(b.inches[[m.trainIdx for m in good]], pixels, cv.RANSAC, 4)
    if H is not None and mask.sum() >= 8:
        return cv.perspectiveTransform(b.bill_plane[None], H)[0]


def find(photo, frame=None):
    """Photo -> same result as detect(strict=True), or None if the position is not confirmed."""
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    corners = rough(photo, frame)
    if corners is None:
        return
    for reach in (80, 40):
        better = correct(gray, corners, reach)
        if not better:
            return
        corners = better[0]
    found = b.align(photo, corners, 4)
    # Right locks leave under 5 pixels of shift, wrong ones over 35.
    check = found and correct(gray, found[1], 40)
    if check and check[1] < 12:
        return found


class Tracker:
    """Same as the baseline, with find() in place of detect()."""
    r = None; miss = 10
    def update(s, im):
        f = b.align(im, s.r[1], 2) if s.r else None
        if not f or f[2] < .32: f = find(im)
        s.miss = 0 if f and f[2] >= .32 else s.miss + 1
        if not s.miss or s.miss > 10: s.r = b.stabilize(s.r, f)
        return s.r and s.r[1]
