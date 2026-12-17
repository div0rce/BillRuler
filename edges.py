"""Move the print-based bill corners onto the real paper corners.

Each corner has two paper edges beside it. We cut a thin strip of the photo across each
edge, average the strips over time, find the straight line where gray paper turns into
orange wood, and cross the two lines. The result is kept as a small shift in inches that
rides on the steady print corners, so when an edge is hidden the last shift still holds.
"""
import cv2 as cv
import numpy as np
from tracker import bill_plane

across = np.arange(-13, 13.1, .5)         # pixels from the predicted border, + is off the bill
rows = 24                                 # places along the border where we look
# Every straight line through a strip: where it starts and where it ends (as column numbers).
start, end = np.mgrid[:len(across), :len(across)].reshape(2, -1)
start, end = np.array([start, end])[:, np.abs(end - start) <= 10]     # at most 5 pixels of tilt
columns = np.rint(start + np.linspace(0, 1, rows)[:, None] * (end - start)).astype(int)
WEAK, CLEAR = .03, .07                    # paper-to-wood contrast: ignore below, trust fully above


def cut_strips(photo, corners):
    """Returns the 8 strips of pixels and where their rows begin. Two strips per corner."""
    grids = []
    for i in range(4):
        for j, sign in (((i + 1) % 4, 1), ((i + 3) % 4, -1)):
            side = corners[j] - corners[i]
            outward = sign * np.array([side[1], -side[0]]) / np.linalg.norm(side)
            # Stay near the corner because the long edges curve. Sides 0-1 and 2-3 are long.
            part = (.02, .10) if {i, j} in ({0, 1}, {2, 3}) else (.02, .12)
            along = np.linspace(*part, rows)[:, None, None]
            grids.append(corners[i] + along * side + across[:, None] * outward)
    grids = np.float32(grids)
    strips = cv.remap(photo, grids.reshape(-1, len(across), 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return strips.reshape(8, rows, len(across), 3).astype("f"), grids


def find_edge(strip, grid):
    """Best straight paper edge in one strip. Returns (two points on it, contrast)."""
    strip = cv.GaussianBlur(strip, (0, 0), 1.2)
    # Blue / red is high for gray paper and low for orange wood. Shadow darkens both the same.
    ratio = strip[..., 0] / (strip[..., 2] + 8)
    # Average of 2 pixels inside minus 2 pixels outside. The cap stops one black shadow from winning.
    drop = cv.filter2D(ratio, -1, np.float32([[1, 1, 1, 1, 0, -1, -1, -1, -1]]) / 4)
    drop[:, :4] = drop[:, -4:] = 0
    drop = np.clip(drop, 0, .15)
    # Score of a line = average drop along it. Try them all.
    score = drop[np.arange(rows)[:, None], columns].mean(0)
    best = score.max()
    # Average the lines that are nearly as good as the best one: this gives a subpixel answer.
    weight = np.maximum(score - .9 * best, 0) + 1e-12
    a, b = ((weight * across[c]).sum() / weight.sum() for c in (start, end))
    step = grid[0, 1] - grid[0, 0]        # half a pixel outward
    return (grid[0, 0] + 2 * (a - across[0]) * step, grid[-1, 0] + 2 * (b - across[0]) * step), best


def cross(first, second):
    """Where the line through two points meets the line through two others."""
    line = lambda p, q: np.cross([*p, 1], [*q, 1])
    x, y, w = np.cross(line(*first), line(*second))
    return np.array([x, y]) / w


class PaperCorners:
    """Remembers how far the paper corners sit from the printed ones, in inches."""

    def __init__(self):
        self.turn = 0                     # which corner to measure next
        self.average = np.zeros((8, rows, len(across), 3), "f")
        self.seen = np.zeros(8)           # frames inside each average
        self.refused = np.zeros(8)        # frames in a row that did not look like the average
        self.shift = np.zeros((4, 2), "f")

    def update(self, photo, result):
        """Frame and bill -> the four paper corners in inches."""
        to_inches, corners = result[:2]
        strips, grids = cut_strips(photo, np.float64(corners))
        for k in range(8):
            # A hand over the edge does not look like the average, so it is left out.
            same = self.seen[k] == 0 or np.corrcoef(strips[k].ravel(), self.average[k].ravel())[0, 1] > .7
            self.refused[k] = 0 if same else self.refused[k] + 1
            if self.refused[k] > 30:
                self.seen[k] = self.refused[k] = 0
                same = True               # different for a second, so this is a new background
            if same:
                self.seen[k] += 1
                self.average[k] += (strips[k] - self.average[k]) / min(self.seen[k], 30)
        # One corner per frame is enough: the shift barely changes, and it keeps this cheap.
        i = self.turn = (self.turn + 1) % 4
        (first, a), (second, b) = (find_edge(self.average[k], grids[k]) for k in (2*i, 2*i+1))
        paper = cross(first, second)
        target = np.zeros(2)
        if np.linalg.norm(paper - corners[i]) < 12:
            trust = np.clip((min(a, b) - WEAK) / (CLEAR - WEAK), 0, 1)
            target = trust * (cv.perspectiveTransform(np.float32([[paper]]), to_inches)[0, 0] - bill_plane[i])
        # Glide toward the new value, so nothing can hop.
        self.shift[i] += .25 * (target - self.shift[i])
        return bill_plane + self.shift
