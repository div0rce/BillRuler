"""Move each print-based corner onto the paper: find the two paper edges beside it and intersect them."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'arena'))
import cv2 as cv, numpy as np
import baseline_bill as b

REACH = 12                                         # search this many pixels either side of the predicted border
STEPS = np.arange(-REACH, REACH + .1, .5)          # positions across the border, inside (-) to outside (+)
STRETCH = {0: (.03, .16), 1: (.06, .45)}           # part of a long / short side used, measured from the corner


def edge_line(photo, corner, other, outward, stretch):
    """Find the paper edge near the predicted line corner->other. Returns (point, direction) or None."""
    along = np.linspace(*stretch, 24)[:, None, None]
    grid = corner + along * (other - corner) + STEPS[None, :, None] * outward
    strip = cv.remap(photo, np.float32(grid), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype('f')
    strip = cv.GaussianBlur(strip, (0, 0), sigmaX=1.5, sigmaY=2)
    # Paper is gray and wood is orange, so blue/red is high on paper even in shadow, and ignores brightness.
    ratio = strip[..., 0] / (strip[..., 2] + 8)
    # Step score: average of 3 px inside minus average of 3 px outside.
    drop = cv.filter2D(ratio, -1, np.float32([[1]*6 + [0] + [-1]*6]) / 6, borderType=cv.BORDER_REPLICATE)
    drop[:, :6] = drop[:, -6:] = 0
    best = drop.argmax(1)
    rows = np.arange(len(best))
    good = drop[rows, best] > .08
    if good.sum() < 14:
        return
    # A parabola through the best score and its two neighbours gives the subpixel peak.
    l, m, r = (drop[rows, best + k] for k in (-1, 0, 1))
    across = STEPS[best] + .25 * (l - r) / (l - 2*m + r - 1e-6)
    points = corner + along[:, 0] * (other - corner) + across[:, None] * outward
    vx, vy, x, y = cv.fitLine(np.float32(points[good]), cv.DIST_HUBER, 0, .01, .01).ravel()
    miss = np.abs((points - (x, y)) @ (-vy, vx))
    if (good & (miss < 1.5)).sum() < 14:
        return                                     # the points do not form one straight edge
    return np.float64([x, y]), np.float64([vx, vy])


def paper_corners(photo, corners):
    """Four paper corners; a corner whose edges cannot both be seen is NaN."""
    out = np.full((4, 2), np.nan)
    c = np.float64(corners)
    for i in range(4):
        lines = []
        for j in ((i + 1) % 4, (i - 1) % 4):
            d = (c[j] - c[i]) / np.linalg.norm(c[j] - c[i])
            n = np.array([d[1], -d[0]]) * (1 if j == (i + 1) % 4 else -1)
            lines.append(edge_line(photo, c[i], c[j], n, STRETCH[min(i, j) % 2 if {i, j} != {0, 3} else 1]))
        if None in lines:
            continue
        (p, u), (q, v) = lines
        hit = p + u * np.linalg.solve(np.c_[u, -v], q - p)[0]
        if np.linalg.norm(hit - c[i]) < REACH:
            out[i] = hit
    return out
