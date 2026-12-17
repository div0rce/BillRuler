"""Show what the computer is working out: four small live charts, one for each step of the method.

1. Find the ruler: which print was recognized, or how well four edges fit a card.
2. Homography: how many mm one pixel is worth, everywhere in the photo.
3. Camera pose: the tilt of the phone, from K^-1 H^-1 = [r1 r2 t].
4. Result: the measured length over time, next to the simple method without tilt correction.
compare.py uses the other four, at the end of this file.
"""
import time
from collections import deque

import cv2 as cv
import numpy as np

from card import FOCALS, misfit
from lines import measure
from table import pose
from tracker import FLAT, all_spots, flats, size

HIGH = 130  # height of the row of charts
BACK, WHITE, GRAY, DIM, GREEN = (14, 12, 11), (245, 245, 245), (165, 165, 165), (85, 80, 76), (110, 230, 90)
ORANGE, RED, BLUE = (50, 140, 255), (90, 90, 240), (235, 190, 120)
FONT = cv.FontFace("sans")


def write(view, text, at, color=GRAY, size=12, weight=400, right=False):
    """Draw text. With right, it ends at this spot instead of starting there."""
    x, y = int(at[0]), int(at[1])
    if right:
        x -= cv.getTextSize((0, 0), text, (0, 0), FONT, size, weight)[2]
    cv.putText(view, text, (x, y), color, FONT, size, weight)


def panel(view, title, theory, value=""):
    """The frame of one chart: what it is, the formula behind it, and today's number."""
    view[:] = BACK
    write(view, title, (8, 16), WHITE, 13, 700)
    write(view, value, (view.shape[1] - 8, 16), GREEN, 13, 700, right=True)
    write(view, theory, (8, HIGH - 6), GRAY, 12)
    return view[24:HIGH - 22, 8:-8]


def curve(area, xs, ys, across, up, color, thick=2):
    """Draw a line. across and up are the (lowest, highest) values that fit in the area."""
    h, w = area.shape[:2]
    x = (np.asarray(xs, float) - across[0]) / max(across[1] - across[0], 1e-9) * (w - 1)
    y = (h - 1) * (1 - (np.asarray(ys, float) - up[0]) / max(up[1] - up[0], 1e-9))
    points = np.int32(np.clip(np.c_[x, y], -1000, 5000))
    cv.polylines(area, [points], False, color, thick, cv.LINE_AA)
    return points


# ---------- The live window ----------

def matches(view, now):
    """The bill made flat. Green print was found in the photo, red print was covered or did not agree."""
    _, corners, _, side, _, places = now.bill
    spots = all_spots[side][:, 0]
    M = cv.getPerspectiveTransform(np.float32([[0, 0], [FLAT[0], 0], FLAT, [0, FLAT[1]]]), np.float32(corners))
    miss = np.linalg.norm(cv.perspectiveTransform(spots[None], M)[0] - places, axis=1)  # in pixels
    good = np.nan_to_num(miss, nan=99) < 5
    area = panel(view, "1  Feature matching", f"median miss {np.median(miss[good]) if good.any() else 0:.1f} px",
                 f"{good.sum()} of {len(good)} spots")
    h = area.shape[0]
    w = round(h * FLAT[0] / FLAT[1])
    left = (area.shape[1] - w) // 2
    small = cv.resize(flats[side], (w, h), interpolation=cv.INTER_AREA)
    area[:, left:left+w] = cv.cvtColor(small // 4, cv.COLOR_GRAY2BGR)
    for (x, y), ok in zip(spots * h / FLAT[1], good):
        cv.circle(area, (int(x) + left, int(y)), 1, GREEN if ok else RED, -1)


def card_fit(view, now):
    """A real card has one focal length where its sides have the right shape."""
    h, w = now.photo.shape[:2]
    miss = np.array([misfit(now.bill[1], focal * w, w, h) for focal in FOCALS]) * 100
    area = panel(view, "1  Card shape test", "are its sides equal and square? (by focal length)", f"{miss.min():.1f}% off")
    top = max(12, miss.max())
    curve(area, FOCALS[[0, -1]], [7, 7], FOCALS[[0, -1]], (0, top), DIM, 1)
    points = curve(area, FOCALS, miss, FOCALS[[0, -1]], (0, top), GREEN)
    cv.circle(area, points[miss.argmin()].tolist(), 4, WHITE, -1, cv.LINE_AA)


def mm_per_pixel(view, now):
    """A homography gives every pixel its own size. One scale for the whole photo cannot."""
    h, w = now.photo.shape[:2]
    H = now.result[0]
    tall = HIGH - 46
    wide = round(tall * w / h)
    x, y = np.meshgrid(np.linspace(0, w, wide), np.linspace(0, h, tall))
    X, Y, depth = np.einsum("ij,jkl->ikl", H, np.stack([x, y, 1 + 0 * x]))
    # How much a small square around each pixel grows on the table: det(H) / depth^3.
    worth = np.sqrt(np.abs(np.linalg.det(H) / depth ** 3))
    here = depth * (H @ [*now.result[1].mean(0), 1])[2] > 0  # the rest is past the horizon
    low, high = np.percentile(worth[here], [1, 90])
    area = panel(view, "2  Homography", "mm per pixel at each spot,  x_mm ~ H x_px", f"{low:.2f} to {high:.2f}")
    heat = cv.applyColorMap(np.uint8(255 * np.clip((worth - low) / (high - low + 1e-9), 0, 1)), cv.COLORMAP_VIRIDIS)
    heat[~here] = BACK
    corners = np.int32(now.bill[1] * tall / h) if now.bill else np.int32(now.result[1] * tall / h)
    cv.polylines(heat, [corners], True, WHITE, 1, cv.LINE_AA)
    area[:, 2:2+wide] = heat
    for i, row in enumerate(H / H[2, 2]):
        write(area, "  ".join(f"{n:8.3g}" for n in row), (area.shape[1], 28 + 20 * i), GRAY, 12, right=True)


def tilt_now(now):
    """Degrees between the camera's line of sight and straight down."""
    R, _, _ = pose(now.photo.shape, now.result[0])
    return np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1)))


class Charts:
    """The row under the live views. It remembers the last 10 seconds."""

    def __init__(self):
        self.tilts, self.lengths = deque(), deque()  # (time, value)
        self.line = None

    def draw(self, wide, now):
        row = np.full((HIGH, wide, 3), (40, 36, 34), np.uint8)
        views = [row[1:, round(i * wide / 4) + (i > 0):round((i + 1) * wide / 4)] for i in range(4)]
        views = [view[:HIGH - 1] for view in views]
        clock = time.time()
        if not now.result:
            self.tilts.clear()
            for view, title in zip(views, ("1  Feature matching", "2  Homography", "3  Camera pose", "4  Result")):
                panel(view, title, "waiting for a ruler")
            return row
        if now.bill and now.side == "card":
            card_fit(views[0], now)
        elif now.bill and len(now.bill) > 5:
            matches(views[0], now)
        else:
            panel(views[0], "1  Feature matching", "ruler covered, the table is remembered")
        mm_per_pixel(views[1], now)
        self.tilt(views[2], now, clock)
        self.length(views[3], now, clock)
        return row

    def tilt(self, view, now, clock):
        self.tilts.append((clock, tilt_now(now)))
        while clock - self.tilts[0][0] > 10:
            self.tilts.popleft()
        area = panel(view, "3  Camera pose", "tilt, last 10 s.  K^-1 H^-1 = [r1 r2 t]", f"{self.tilts[-1][1]:.0f} degrees")
        times, values = np.transpose(self.tilts)
        curve(area, [0, 1], [45, 45], (0, 1), (0, 70), DIM, 1)
        write(area, "goal: works up to 45", (2, area.shape[0] * 25 / 70 + 14), DIM, 11)
        curve(area, times - clock, values, (-10, 0), (0, 70), BLUE)

    def length(self, view, now, clock):
        if len(now.clicks) < 2 or now.lost is not None:
            self.lengths.clear()
            panel(view, "4  Result", "click two points to see homography against one scale")
            return
        pixels = cv.perspectiveTransform(np.float32([now.clicks]), np.linalg.inv(now.result[0]))[0]
        length, simple = measure(now.result, pixels)
        if self.lengths and abs(self.lengths[-1][1] - length) > .2 * length:
            self.lengths.clear()  # another line was clicked
        self.lengths.append((clock, length, simple))
        while clock - self.lengths[0][0] > 10:
            self.lengths.popleft()
        times, good, plain = np.transpose(self.lengths)
        area = panel(view, "4  Result, last 10 s", f"green: homography    orange: one scale, {plain[-1] / length - 1:+.0%}",
                     f"{length:.1f} mm, varies {good.std():.2f}")
        middle, room = length, max(.12 * length, 1.2 * abs(plain - length).max())
        for side in (-1, 1):  # the goal of the project: within 5%
            curve(area, [0, 1], [length * (1 + .05 * side)] * 2, (0, 1), (middle - room, middle + room), DIM, 1)
        for values, color in ((plain, ORANGE), (good, GREEN)):
            curve(area, times - clock, values, (-10, 0), (middle - room, middle + room), color)


# ---------- The comparison window ----------

COLORS = {"Homography": WHITE, "DA3": GREEN, "DA3 multi-view": BLUE, "VGGT": (230, 130, 220), "COLMAP": ORANGE}


def depth_map(view, scene, photo):
    """What the method thinks: near is yellow, far is purple."""
    area = panel(view, "1  Depth", "near is yellow, far is purple", scene.name if scene else "")
    if scene is None:
        return
    h, w = photo.shape[:2]
    tall = area.shape[0]
    wide = round(tall * w / h)
    left = (area.shape[1] - wide) // 2
    if scene.distortion is None:
        x, y = np.meshgrid(np.linspace(1, w - 2, wide), np.linspace(1, h - 2, tall))
        near = 1 / np.maximum(scene.depth_at(np.c_[x.ravel(), y.ravel()]).reshape(x.shape), 1e-6)
        low, high = np.percentile(near, [2, 98])
        area[:, left:left+wide] = cv.applyColorMap(np.uint8(255 * np.clip((near - low) / (high - low + 1e-9), 0, 1)), cv.COLORMAP_INFERNO)
        return
    # COLMAP only knows the depth of the points it could match.
    near = 1 / np.maximum(scene.depth_at(scene.pixels), 1e-6)
    low, high = np.percentile(near, [2, 98])
    colors = cv.applyColorMap(np.uint8(255 * np.clip((near - low) / (high - low + 1e-9), 0, 1)), cv.COLORMAP_INFERNO)[:, 0]
    for (x, y), color in zip(scene.pixels * tall / h, colors):
        cv.circle(area, (int(x) + left, int(y)), 1, color.tolist(), -1)


def ruler_test(view, bill, scenes, ruler):
    """Each method measures the ruler itself. We know the true answer, so this is its real error."""
    area = panel(view, "2  Test on the ruler", f"error on its true length, {ruler[0]:.2f} mm")
    ends = cv.perspectiveTransform(np.float32([[[.1 * ruler[0], .5 * ruler[1]], [.9 * ruler[0], .5 * ruler[1]]]]), np.linalg.inv(bill[0]))[0]
    for i, (method, scene) in enumerate(scenes.items()):
        error = abs(scene.length(ends) / (.8 * ruler[0]) - 1) * 100
        y = 14 + 20 * i
        write(area, method, (0, y), COLORS[method], 12, 600)
        cv.line(area, (112, y - 4), (112 + int(min(error, 10) * 11), y - 4), COLORS[method], 7)
        write(area, f"{error:.1f}%", (area.shape[1], y), WHITE, 12, right=True)


def cross_section(view, scenes, clicks):
    """Walk along the clicked line and draw how high the surface is."""
    if len(clicks) < 2:
        panel(view, "3  Height along your line", "click two points")
        return
    steps = np.linspace(0, 1, 60)
    along = np.float64(clicks[0]) + steps[:, None] * (np.float64(clicks[1]) - clicks[0])
    heights = {method: scene.mm(along)[:, 2] for method, scene in scenes.items()}
    top = max([20, *(np.percentile(h, 95) * 1.2 for h in heights.values())])
    area = panel(view, "3  Height along your line", "white: the homography says 0 everywhere", f"up to {top / 1.2:.0f} mm")
    curve(area, [0, 1], [0, 0], (0, 1), (-.1 * top, top), WHITE, 1)
    for method, height in heights.items():
        curve(area, steps, height, (0, 1), (-.1 * top, top), COLORS[method])


def flat_error(view, scenes, clicks):
    """The theory behind the self-check: a point at height h looks c / (c - h) times too big."""
    if not scenes:
        panel(view, "4  When does flat fail?", "waiting for a 3D method")
        return
    best = min(scenes.values(), key=lambda scene: scene.error)
    camera = -best.t[2]
    points = {method: max(0, scene.mm(clicks)[:, 2].max()) for method, scene in scenes.items()} if len(clicks) == 2 else {}
    far = max(.25 * camera, 1.2 * max(points.values(), default=0))
    far = min(far, .8 * camera)
    heights = np.linspace(0, far, 60)
    errors = heights / (camera - heights) * 100  # error in % = h / (c - h)
    area = panel(view, "4  When does flat fail?", f"error = h / (c - h),  camera c = {camera:.0f} mm",
                 f"{best.flat_error(clicks):.0%} off" if points else "")
    up = 0, errors.max()
    curve(area, [0, far], [5, 5], (0, far), up, DIM, 1)
    write(area, "5%: switch to 3D above this", (2, (area.shape[0] - 1) * (1 - 5 / up[1]) - 4), DIM, 11)
    curve(area, heights, errors, (0, far), up, GRAY)
    for method, height in points.items():
        h, w = area.shape[:2]
        x, y = height / far * (w - 1), (h - 1) * (1 - height / max(camera - height, 1e-6) * 100 / up[1])
        cv.circle(area, (int(np.clip(x, 4, w - 5)), int(np.clip(y, 4, h - 5))), 5, COLORS[method], -1, cv.LINE_AA)


def compare_row(wide, photo, bill, scenes, shown, clicks, ruler):
    """The four charts under the comparison."""
    row = np.full((HIGH, wide, 3), (40, 36, 34), np.uint8)
    views = [row[1:, round(i * wide / 4) + (i > 0):round((i + 1) * wide / 4)] for i in range(4)]
    depth_map(views[0], scenes.get(shown) or next(iter(scenes.values()), None), photo)
    if bill:
        ruler_test(views[1], bill, scenes, ruler)
        cross_section(views[2], scenes, clicks)
        flat_error(views[3], scenes, clicks)
    else:
        for view, title in zip(views[1:], ("2  Test on the ruler", "3  Height along your line", "4  When does flat fail?")):
            panel(view, title, "looking for the ruler")
    return row
