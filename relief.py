"""Give the live 3D view real shape: Depth Anything 3 guesses how high things stand.

The network runs in the background on one frame at a time. Lines never use it: they
come from the table matrix. Only the size of a whole object that stands up does (solid).
"""
import threading
import time
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from card import CARD
from table import pose
from tracker import size

STEP = 5  # one corner of the surface for every 5th photo pixel
FAR = 450  # mm from the ruler


def depths(photo, result):
    """Ask the network how far every pixel is, in mm."""
    from recon import da3  # loaded late, because the network takes a second to open
    # The ruler turns the network's units into mm.
    return da3([photo], 392).align(result[0], CARD if result[3] == "card" else size)


def stand(pixels, high, shape, result):
    """Follow the line of sight of every pixel from the phone down to its height. Up is negative z."""
    R, t, K = pose(shape, result[0])
    eye = -R.T @ t
    sight = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T @ R
    down = sight[:, 2] > 1e-3  # the others go over the horizon
    high = np.minimum(high, .8 * -eye[2])
    return eye + sight * ((-high - eye[2]) / np.where(down, sight[:, 2], 1))[:, None], down


def solid(photo, mask, result):
    """Something that stands up from the table -> (rectangle it covers, height) in mm. None if it is flat."""
    # Leave out the rim, where the network blends the object into the table.
    y, x = np.nonzero(cv.erode(mask, np.ones((7, 7)), borderValue=0))
    if len(x) < 50:
        return
    pick = np.linspace(0, len(x) - 1, min(len(x), 4000)).astype(int)
    pixels = np.c_[x, y][pick]
    high = depths(photo, result).mm(pixels)[:, 2]
    # The top is everything close to the highest part. Its middle value ignores single bad spots.
    height = np.median(high[high >= .8 * np.percentile(high, 95)])
    if height < 10:
        return  # within the noise of the network, so call it flat
    points, _ = stand(pixels, np.clip(high, 0, height), photo.shape, result)
    (_, _), _, turn = cv.minAreaRect(np.float32(points[:, :2]))
    # Turn the rectangle upright and leave out the last 1% on each side.
    M = cv.getRotationMatrix2D((0, 0), turn, 1)[:, :2]
    low, top = np.percentile(points[:, :2] @ M.T, [1, 99], axis=0)
    return fit_box(mask, result, [*(low + top) / 2 @ M, *(top - low), turn, height])


def fit_box(mask, result, guess):
    """Nudge a box until its outline in the photo matches the object's. The network gives the first guess.

    A box is six numbers: middle x and y, length, width, turn and height. Change them all a little at
    random, keep the change if the overlap grows, and make the changes smaller and smaller.
    """
    R, t, K = pose(mask.shape, result[0])
    hull = cv.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32))
    goal = cv.fillConvexPoly(np.zeros_like(mask), hull, 1)

    def overlap(box):
        x, y, length, width, turn, height = box
        if min(length, width, height) < 3:
            return 0
        floor = cv.boxPoints(((x, y), (length, width), turn))
        corners = np.r_[np.c_[floor, np.zeros(4)], np.c_[floor, np.full(4, -height)]]
        seen = (corners @ R.T + t) @ K.T
        if seen[:, 2].min() < 1:
            return 0
        shape = cv.convexHull(np.int32(np.round(seen[:, :2] / seen[:, 2:] * 16)))  # in 1/16 pixel
        drawn = cv.fillConvexPoly(np.zeros_like(mask), shape, 1, cv.LINE_8, 4)
        both = cv.countNonZero(cv.bitwise_and(goal, drawn))
        return both / (cv.countNonZero(goal) + cv.countNonZero(drawn) - both)

    best, most = np.float64(guess), overlap(guess)
    chance = np.random.default_rng(0)
    for step in np.geomspace(15, .2, 2500):  # mm, and degrees for the turn
        change = best + step * chance.normal(size=6)
        score = overlap(change)
        if score > most:
            best, most = change, score
    if most < .85:  # not shaped like a box, so keep the first guess
        best = guess
    return (tuple(best[:2]), tuple(best[2:4]), best[4]), best[5]


def build(photo, result, version):
    """One frame -> points in mm on the table and the triangles between them."""
    scene = depths(photo, result)
    h, w = photo.shape[:2]
    u, v = np.meshgrid(np.linspace(0, w - 1, w // STEP), np.linspace(0, h - 1, h // STEP))
    pixels = np.c_[u.ravel(), v.ravel()]
    # The first few mm of height are noise. Fade them out, so the table and the bill are truly flat.
    high = cv.medianBlur(np.float32(scene.mm(pixels)[:, 2]).reshape(u.shape), 5).ravel()
    high = np.maximum(high, 0) * np.clip((high - 6) / 8, 0, 1)
    points, down = stand(pixels, high, photo.shape, result)
    home = cv.perspectiveTransform(result[1].mean(0)[None, None], result[0])[0, 0]
    good = down & (np.abs(points[:, :2] - home).max(1) < FAR)
    # Two triangles in every square of the grid. Leave out squares that bridge a gap in depth.
    n = np.arange(len(pixels)).reshape(u.shape)
    a, b, c, d = n[:-1, :-1].ravel(), n[:-1, 1:].ravel(), n[1:, :-1].ravel(), n[1:, 1:].ravel()
    four = np.stack([a, b, c, d])
    R, t, _ = pose(photo.shape, result[0])
    ahead = (points @ R.T + t)[:, 2]
    whole = good[four].all(0) & (ahead[four].max(0) / ahead[four].min(0) < 1.12)
    faces = np.int32(np.r_[np.c_[a, b, c][whole], np.c_[b, d, c][whole]])
    return SimpleNamespace(points=np.float32(points), faces=faces, version=version)


def paint(view, shape, photo, result, K, R, t):
    """Draw the surface on the view, seen by the camera K, R, t, with the newest photo on it."""
    h, w = view.shape[:2]
    # Where each point is in this photo. The renderer blends these places across the triangles
    # like colors, and then the photo itself is looked up there, so the print stays sharp.
    R1, t1, K1 = pose(photo.shape, result[0])
    spots = (shape.points @ R1.T + t1) @ K1.T
    spots = np.float32(np.c_[spots[:, :2] / spots[:, 2:], 0 * spots[:, 0]])
    look = np.eye(4, dtype="f")
    look[:3] = np.diag([1, -1, -1]) @ np.c_[R, t]  # the renderer's y and z axes point the other way
    half = h // 2, w // 2  # half the size is enough for places
    place, depth = np.full((*half, 3), -1e5, np.float32), np.full(half, 1e5, np.float32)
    settings = cv.TriangleRasterizeSettings()
    settings.setShadingType(cv.RASTERIZE_SHADING_SHADED)
    settings.setCullingMode(cv.RASTERIZE_CULLING_NONE)
    cv.triangleRasterize(shape.points, shape.faces, spots, place, depth, look, 2 * np.arctan(h / 2 / K[1, 1]), 10, 1e5, settings)
    x, y, _ = cv.split(cv.resize(place, (w, h)))
    top = cv.remap(photo, x, y, cv.INTER_LINEAR)
    keep = cv.bitwise_and(cv.inRange(x, 0, photo.shape[1] - 1), cv.inRange(y, 0, photo.shape[0] - 1))
    keep = cv.cvtColor(cv.blur(cv.erode(keep, None), (3, 3)), cv.COLOR_GRAY2BGR)
    return cv.add(cv.multiply(top, keep, scale=1 / 255), cv.multiply(view, 255 - keep, scale=1 / 255))


class Relief:
    """Runs build() in the background and keeps the newest surface."""

    def __init__(self):
        self.shape = self.thread = self.seen = None
        self.last = -1e9
        self.working = True  # False when the network is missing

    def update(self, photo, result, version, big):
        """Look again when the picture has changed. More often while the 3D view is the big one."""
        if self.shape and self.shape.version != version:
            self.shape = None  # the table was measured again, so the mm start somewhere else
        wait = 1 if self.shape is None else 3 if big else 15
        if not self.working or self.thread and self.thread.is_alive() or time.time() - self.last < wait:
            return
        tiny = cv.resize(photo, (32, 24), interpolation=cv.INTER_AREA)
        if self.shape is None or cv.absdiff(tiny, self.seen).max() > 40:
            self.last, self.seen = time.time(), tiny
            self.thread = threading.Thread(target=self.work, args=(photo, result, version), daemon=True)
            self.thread.start()

    def work(self, photo, result, version):
        try:
            self.shape = build(photo, result, version)
        except Exception as problem:  # without the network the 3D view is just flat
            print("No 3D shape:", problem, flush=True)
            self.working = False
