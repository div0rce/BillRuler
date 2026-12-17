"""Measure one line with every method at once and look at the scene in 3D.

    python compare.py photo.jpg          one photo: homography and DA3
    python compare.py folder_of_photos   about 8 photos of one scene: adds COLMAP
"""
import argparse
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import cv2 as cv
import numpy as np

from card import CARD
from charts import HIGH, compare_row
from recon import Scene, choose, da3_session, reconstruct, vggt
from tracker import size
from screen import BACK, FONT, GAP, GRAY, GREEN, ORANGE, WHITE, line, write

TITLE = "BillRuler: compare methods"
PANEL = (800, 600)  # width and height of the 3D picture
SIDE, BAR = 470, 76  # width of the right column, height of the bottom bar
ROW = 43  # height of one method in the list
AMBER, DIM = (0, 190, 255), (120, 120, 120)
FOCAL = 1000  # of the orbit camera, in pixels
REACH = 400  # show the table this many mm around the ruler
STEP = 8  # one corner of the 3D surface every 8 photo pixels
# vggt_colab.ipynb in Google Drive. Only its owner can open this link.
COLAB = "https://colab.research.google.com/"
DOWNLOADS = Path.home() / "Downloads"
METHODS = {"Single scale": "Baseline: every pixel is worth the same",
           "Homography": "Treats everything as flat on the table",
           "DA3": "AI guess of depth from one photo",
           "DA3 multi-view": "Same AI, looking at all photos together",
           "VGGT": "Bigger AI, made on Google Colab",
           "COLMAP": "Matches points between many photos"}
HELP = [("Click photo or 3D", "measure between two points"), ("Click a method", "show its 3D result"),
        ("Drag / scroll in 3D", "turn / zoom"), ("S", "spin"), ("R", "clear the line"), ("Q", "quit")]


def find_ruler(photo):
    """The bill, or else a card."""
    from card import find_card  # slow to load, so load it in the background while the window is open
    from finder import detect
    bill = detect(photo)
    if bill and bill[2] >= .32:  # same confidence rule as the live view
        return bill
    card = find_card(photo)
    return card and (*card, 1, "card")


def load(path, longest=1200):
    """Read a photo, or a folder of them. Returns the photos and their file names."""
    path = Path(path)
    files = sorted(f for f in path.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"No photos in {path}")
    photos = list(ThreadPoolExecutor(4).map(cv.imread, map(str, files)))
    for i, photo in enumerate(photos):
        if photo is None:
            sys.exit(f"Cannot read {files[i]}. Use JPG or PNG")
        scale = min(1, longest / max(photo.shape[:2]))
        photos[i] = cv.resize(photo, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if len({p.shape for p in photos}) > 1:
        sys.exit("Photos must all have the same size and orientation")
    return photos, [f.name for f in files]


def readings(bill, found, clicks):
    """Method -> (length, height of both ends, ruler fit error), for every method that worked."""
    from bill import measure
    homography, baseline = measure(bill, clicks)
    rows = {"Single scale": (baseline, None, None), "Homography": (homography, None, None)}
    for method, scene in found.items():
        if isinstance(scene, Scene):
            rows[method] = scene.length(clicks), scene.mm(clicks)[:, 2], scene.error
    return rows


def verdict(source, miss):
    """Say in words why this number was chosen."""
    if miss is None:
        return "Homography. No 3D result yet to check if the points are flat"
    if source == "Homography":
        return f"Homography. 3D agrees the points lie on the table (about {miss:.0%} error)"
    return f"{source}. The points are above the table, so the homography is about {miss:.0%} off"


def see(camera, points):
    """3D mm -> pixels of the 3D picture, and how far in front of the camera each point is."""
    focal, R, eye = camera
    x, y, ahead = R @ (np.float64(points) - eye).T
    far = np.maximum(ahead, 1)  # a point behind the camera has no pixel, so ahead tells the caller to skip it
    spots = np.c_[focal * x / far + PANEL[0] / 2, focal * y / far + PANEL[1] / 2]
    return np.clip(spots, -9999, 9999), ahead


class View:
    """The window: one 3D picture, the photo, the list of methods and the answer."""

    def __init__(self, photos):
        self.photos, self.photo, self.bill = photos, photos[0], None
        h, w = self.photo.shape[:2]
        self.found, self.clouds, self.cameras = {}, {}, {}  # method -> Scene or problem, 3D shape, photo's camera
        self.clicks, self.shown = [], None
        self.yaw, self.pitch, self.zoom, self.intro = .5, .85, 1., 0.
        self.spin, self.help, self.drag, self.moved, self.touched = False, False, None, False, False
        self.busy, self.problem, self.since = True, "", time.time()
        self.path = self.name = self.asked = None  # VGGT: its file, our photo's name, when Colab was opened
        self.changed, self.stale, self.spots = True, True, None
        self.empty = np.full((PANEL[1], PANEL[0], 3), (20, 18, 16), np.uint8)
        # The photo tile shares the right column with the small photos and the list.
        self.thumbs = 0 if len(photos) < 2 else round(min(SIDE / len(photos), 80) * h / w) + 4
        room = PANEL[1] - 22 - ROW * len(METHODS) - self.thumbs - GAP
        self.fit = min(SIDE / w, room / h)  # photo pixels -> pixels of the tile
        self.big = min(PANEL[0] / w, PANEL[1] / h)  # the same for the 3D picture
        self.tile = round(w * self.fit), round(h * self.fit)
        self.top = self.tile[1] + self.thumbs + GAP + 22  # where the list starts

    # ---------- Results coming in from the background ----------

    def start(self, photos, bill):
        """The ruler was found. The first photo is the one being measured."""
        self.photos, self.photo, self.since = photos, photos[0], time.time()
        h, w = self.photo.shape[:2]
        # The 3D surface: photo pixels on a grid, with two triangles in every square.
        u, v = np.meshgrid(np.linspace(0, w - 1, w // STEP), np.linspace(0, h - 1, h // STEP))
        self.pixels, self.grid = np.c_[u.ravel(), v.ravel()], u.shape
        n = np.arange(u.size).reshape(u.shape)
        a, b, c, d = n[:-1, :-1], n[:-1, 1:], n[1:, :-1], n[1:, 1:]
        self.faces = np.int32(np.r_[np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
        # The homography puts every pixel on the table, z = 0. Skip what is past the horizon.
        x, y, depth = bill[0] @ np.c_[self.pixels, np.ones(len(self.pixels))].T
        self.home = np.float64([*cv.perspectiveTransform(bill[1].mean(0)[None, None], bill[0])[0, 0], 0])
        good = depth * (bill[0] @ [*bill[1].mean(0), 1])[2] > 1e-9
        flat = np.where(good, [x, y], 1e5).T / np.where(good, depth, 1)[:, None]
        flat = np.c_[np.clip(flat, -1e4, 1e4), 0 * x]
        self.surface("Homography", flat)
        # Aim the orbit camera at the middle of what the photo shows.
        near = flat[np.linalg.norm(flat - self.home, axis=1) < REACH]
        self.target = (near.min(0) + near.max(0)) / 2
        self.away = 2.6 * np.linalg.norm(near - self.target, axis=1).max()  # far enough to fit it all
        # Keep right in the photo as right in 3D.
        middle = bill[1].mean(0)
        a, b = cv.perspectiveTransform(np.float64([[middle, middle + [1, 0]]]), bill[0])[0]
        self.turn = np.arctan2(*(b - a)[::-1])
        self.bill = bill  # last, because the window thread checks this
        self.refresh()

    def surface(self, method, points):
        """Store a 3D surface and the photo to paint on it, which fades out far from the ruler."""
        far = np.linalg.norm(points - self.home, axis=1).reshape(self.grid)
        fade = np.float32(np.clip((REACH + 100 - far) / 100, 0, 1))
        h, w = self.photo.shape[:2]
        keep = np.uint8(255 * cv.resize(fade, (w, h)))
        self.clouds[method] = np.float32(points), np.dstack([self.photo, keep])

    def add(self, method, found):
        """One method finished, with a Scene or with the reason it failed."""
        self.since = time.time()
        if method == "COLMAP" and len(self.photos) < 3:
            found = "Needs photos from several places"
        self.found[method] = found
        if isinstance(found, Scene):
            self.cameras[method] = found.K[0, 0] * self.big, found.R.T, found.t
            # mm() has z up. Here z points into the table, like the axes of a camera.
            if found.distortion is None:  # a network knows the depth of every pixel
                self.surface(method, found.mm(self.pixels) * [1, 1, -1])
            else:  # COLMAP only knows separate points
                at = np.clip(found.pixels.round().astype(int), 0, np.array(self.photo.shape[1::-1]) - 1)
                points = found.mm(found.pixels) * [1, 1, -1]
                near = np.linalg.norm(points - self.home, axis=1) < REACH + 100
                self.clouds[method] = points[near], self.photo[at[:, 1], at[:, 0]][near]
        self.refresh()

    def refresh(self):
        """Something besides the 3D camera changed, so draw the text and the photo again too."""
        self.stale = self.changed = True

    # ---------- The 3D picture ----------

    def showing(self):
        """The method in the 3D picture: the clicked one, else the first 3D result."""
        ready = [m for m in METHODS if m in self.clouds and m != "Homography"]
        return self.shown or (ready[0] if ready else None if self.busy or not self.bill else "Homography")

    def camera(self):
        """Focal length, rotation and place of the camera that circles the table."""
        R = cv.Rodrigues(np.array([-self.pitch, 0, 0]))[0] @ cv.Rodrigues(np.array([0, 0, self.yaw - self.turn]))[0]
        focal, eye = FOCAL * self.zoom, self.target - R.T @ [0, 0, self.away]
        if self.intro < 1 and self.showing() in self.cameras:
            # Start where the photo was taken and glide to the orbit.
            focal0, R0, eye0 = self.cameras[self.showing()]
            s = self.intro ** 2 * (3 - 2 * self.intro)  # slow start, slow end
            focal, eye = focal0 + s * (focal - focal0), eye0 + s * (eye - eye0)
            R = cv.Rodrigues(s * cv.Rodrigues(R @ R0.T)[0])[0] @ R0
        return focal, R, eye

    def draw_3d(self):
        method = self.showing()
        view = self.empty.copy()  # copying is much faster than filling with a color
        if method is None:
            # Nothing in 3D yet. Show the photo, which is also where the intro begins.
            small = cv.resize(self.photo, None, fx=self.big, fy=self.big, interpolation=cv.INTER_AREA)
            y, x = (PANEL[1] - small.shape[0]) // 2, (PANEL[0] - small.shape[1]) // 2
            view[y:y+small.shape[0], x:x+small.shape[1]] = small // 2
            tag(view, "No ruler" if self.problem else "Building the 3D view", (PANEL[0] / 2, PANEL[1] / 2))
            return view
        camera = self.camera()
        self.floor(view, camera)
        points, paint = self.clouds[method]
        self.spots = None
        if paint.ndim == 3:
            view = self.draw_surface(view, camera, points, paint)
        else:
            self.draw_dots(view, camera, points, paint)
        corners = cv.perspectiveTransform(self.bill[1][None], self.bill[0])[0]
        self.trace(view, camera, np.c_[corners, 0 * corners[:, 0]], GREEN, 2, True)
        self.draw_line(view, camera, method)
        write(view, method, (15, 29), (0, 0, 0), 18, 700)
        write(view, method, (14, 28), WHITE, 18, 700)
        if method == "Homography":
            write(view, "Flat on purpose: this method thinks tall things lie on the table, so they smear", (14, 50), GRAY, 15)
        if not self.touched:
            write(view, "Drag to turn, scroll to zoom", (14, PANEL[1] - 16), GRAY, 15)
        return view

    def trace(self, view, camera, points, color, thick=1, closed=False):
        spots, ahead = see(camera, points)
        if ahead.min() > 10:
            line(view, spots, color, thick, closed)

    def floor(self, view, camera):
        """A grid on the table with a line every 50 mm."""
        x, y = np.meshgrid(np.arange(-600, 601, 50), np.arange(-600, 601, 50))
        spots, ahead = see(camera, np.c_[x.ravel() + self.home[0], y.ravel() + self.home[1], 0 * x.ravel()])
        spots, ok = spots.round().astype(np.int32).reshape(*x.shape, 2), (ahead > 10).reshape(x.shape)
        # Draw the sides of every square, and leave out the ones behind the camera.
        across = np.stack([spots[:, :-1], spots[:, 1:]], 2)[ok[:, :-1] & ok[:, 1:]]
        down = np.stack([spots[:-1], spots[1:]], 2)[ok[:-1] & ok[1:]]
        cv.polylines(view, np.r_[across, down], False, (44, 40, 36), 1, cv.LINE_AA)

    def draw_surface(self, view, camera, points, paint):
        """Find which photo pixel is visible at each screen pixel, then copy the photo from there."""
        focal, R, eye = camera
        # triangleRasterize keeps the nearest triangle. Its y and z axes point the other way.
        pose = np.eye(4, dtype="f")
        pose[:3] = np.diag([1, -1, -1]) @ np.c_[R, -R @ eye]
        # The "color" of each corner is its place in the photo, so colors blend into photo positions.
        place = np.float32(np.c_[self.pixels, 0 * self.pixels[:, 0]])
        half = PANEL[1] // 2, PANEL[0] // 2  # half size is enough, the photo itself is read at full size
        spots, depth = np.full((*half, 3), -1e5, np.float32), np.full(half, 1e5, np.float32)
        settings = cv.TriangleRasterizeSettings()
        settings.setShadingType(cv.RASTERIZE_SHADING_SHADED)
        settings.setCullingMode(cv.RASTERIZE_CULLING_NONE)
        cv.triangleRasterize(points, self.faces, place, spots, depth, pose, 2 * np.arctan(PANEL[1] / 2 / focal), 10, 1e5, settings)
        self.spots = cv.resize(spots, PANEL)
        x, y, _ = cv.split(self.spots)
        top = cv.remap(paint, x, y, cv.INTER_LINEAR)
        # Blur the rim and keep the upper half of the blur. This turns its stairs into a smooth edge.
        rim = cv.blur(cv.extractChannel(top, 3), (5, 5))
        keep = cv.cvtColor(cv.convertScaleAbs(cv.max(rim, 128), alpha=2, beta=-256), cv.COLOR_GRAY2BGR)
        top = cv.cvtColor(top, cv.COLOR_BGRA2BGR)
        return cv.add(cv.multiply(top, keep, scale=1 / 255), cv.multiply(view, 255 - keep, scale=1 / 255))

    def draw_dots(self, view, camera, points, colors):
        spots, ahead = see(camera, points)
        order = np.argsort(-ahead)  # far points first, so near ones cover them
        order = order[ahead[order] > 10]
        (x, y), colors = spots[order].round().astype(int).T, colors[order]
        for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]:
            ok = (x + dx >= 0) & (x + dx < PANEL[0]) & (y + dy >= 0) & (y + dy < PANEL[1])
            view[y[ok] + dy, x[ok] + dx] = colors[ok]

    def draw_line(self, view, camera, method):
        if not self.clicks:
            return
        scene = self.found.get(method)
        if scene:
            ends = scene.mm(self.clicks) * [1, 1, -1]
        else:
            ends = np.c_[cv.perspectiveTransform(np.float64([self.clicks]), self.bill[0])[0], np.zeros(len(self.clicks))]
        for end in ends:
            if end[2] < -5:  # above the table: a thin line straight down shows the height
                self.trace(view, camera, [end, end * [1, 1, 0]], GRAY)
        spots, ahead = see(camera, ends)
        if ahead.min() > 10:
            mark(view, spots)
            if len(ends) == 2:
                tag(view, f"{np.linalg.norm(ends[1] - ends[0]):.1f} mm", spots.mean(0) - [0, 32])

    # ---------- Everything around it ----------

    def draw(self):
        if self.stale:  # text is slow to draw, so keep it until something changes
            self.stale = False
            self.rest = self.draw_rest()
        canvas = self.rest.copy()
        canvas[:PANEL[1], :PANEL[0]] = self.draw_3d()
        if self.help:
            panel = canvas[PANEL[1]//2-130:PANEL[1]//2+130, PANEL[0]//2-260:PANEL[0]//2+260]
            panel[:] = panel // 8 + 18
            for i, (key, text) in enumerate(HELP):
                write(panel, key, (28, 46 + 36 * i), WHITE, 17, 600)
                write(panel, text, (225, 46 + 36 * i), (190, 190, 190), 17)
        return canvas

    def draw_rest(self):
        canvas = np.full((PANEL[1] + BAR + HIGH, PANEL[0] + GAP + SIDE, 3), BACK, np.uint8)
        side = canvas[:PANEL[1], PANEL[0] + GAP:]
        photo = cv.resize(self.photo, self.tile, interpolation=cv.INTER_AREA)
        if self.bill:
            line(photo, self.bill[1] * self.fit, GREEN, 2, True)
        if self.clicks:
            mark(photo, np.array(self.clicks) * self.fit)
        side[:self.tile[1], :self.tile[0]] = photo
        if self.thumbs:
            wide = min(SIDE // len(self.photos), 80)
            for i, other in enumerate(self.photos):
                small = cv.resize(other, (wide - 4, self.thumbs - 4), interpolation=cv.INTER_AREA)
                side[self.tile[1]+4:self.tile[1]+self.thumbs, i*wide:i*wide+wide-4] = small
        rows, length, source, miss = {}, None, "", None
        if self.bill and len(self.clicks) == 2:
            rows = readings(self.bill, dict(self.found), self.clicks)
            scenes = [s for s in list(self.found.values()) if isinstance(s, Scene)]
            length, source, miss = choose(rows["Homography"][0], scenes, self.clicks)
        self.draw_list(side, rows, source)
        self.draw_bar(canvas[PANEL[1]:PANEL[1]+BAR], length, source, miss)
        ready = {m: s for m, s in list(self.found.items()) if isinstance(s, Scene)}
        ruler = CARD if self.bill and self.bill[3:4] == ("card",) else size
        canvas[PANEL[1]+BAR:] = compare_row(canvas.shape[1], self.photo, self.bill, ready, self.showing(), self.clicks, ruler)
        return canvas

    def draw_list(self, side, rows, source):
        for text, right in (("height mm", 288), ("ruler fit mm", 374), ("length", SIDE - 10)):
            write_right(side, text, (right, self.top - 7), DIM, 12)
        longest = max([row[0] for row in rows.values()], default=1)
        for i, (method, about) in enumerate(METHODS.items()):
            y = self.top + ROW * i
            found = self.found.get(method)
            ready = method in self.clouds or method == "Single scale" and self.bill
            if method == self.showing():
                side[y:y+ROW-3] = (46, 40, 34)
                side[y:y+ROW-3, :3] = GREEN
            write(side, method, (12, y + 17), WHITE if ready else DIM, 15, 600)
            if isinstance(found, str):
                about = found[:62]
            elif method == self.working():
                about = "Working..."
            write(side, about, (12, y + 33), AMBER if about == "Working..." else GRAY if ready else DIM, 12)
            if method not in rows:
                continue
            length, height, fit = rows[method]
            chosen = source == (found.name if found else method)
            write_right(side, f"{length:.1f} mm", (SIDE - 10, y + 17), GREEN if chosen else WHITE, 15, 600)
            cv.line(side, (SIDE - 78, y + 28), (SIDE - 78 + int(66 * length / longest), y + 28), ORANGE, 3)
            if height is not None:
                write_right(side, f"{height[0]:.0f}, {height[1]:.0f}", (288, y + 17), GRAY, 13)
                write_right(side, f"{fit:.1f}", (374, y + 17), GRAY, 13)

    def working(self):
        """The method running now: the first one without a result."""
        waiting = [m for m in list(METHODS)[2:] if m not in self.found]
        return waiting[0] if self.busy and self.bill and waiting else None

    def draw_bar(self, bar, length, source, miss):
        if self.problem:
            write(bar, self.problem, (14, 46), GRAY, 20)
        elif length:
            end = write(bar, f"{length:.1f} mm", (14, 50), WHITE, 40, 700)[0]
            write(bar, verdict(source, miss), (end + 20, 46), GRAY, 16)
        elif self.bill:
            write(bar, "Click the other end" if self.clicks else "Click two points on the photo to compare the methods", (14, 46), GRAY, 20)
        else:
            write(bar, "Looking for the bill or card", (14, 46), GRAY, 20)
        w = bar.shape[1]
        if self.busy:
            text = f"{self.working() or 'Getting ready'}  {time.time() - self.since:.0f} s"
        else:
            text = "Stopped" if self.problem else "Done"
        cv.circle(bar, (w - 262, 40), 6, AMBER if self.busy or self.problem else GREEN, -1, cv.LINE_AA)
        write(bar, text, (w - 248, 46), WHITE, 16, 600)
        write(bar, "H  help", (w - 66, 46), GRAY, 16)

    # ---------- Mouse, keys and time ----------

    def mouse(self, event, x, y, flags, data=None):
        in_3d = x < PANEL[0] and y < PANEL[1]
        if event == cv.EVENT_MOUSEWHEEL and in_3d:
            self.zoom = float(np.clip(self.zoom * (1.1 if flags > 0 else 1 / 1.1), .5, 4))
            self.touched = self.changed = True
        elif event == cv.EVENT_LBUTTONDOWN and in_3d:
            self.drag, self.moved = (x, y), False
        elif event == cv.EVENT_LBUTTONDOWN:
            x -= PANEL[0] + GAP
            row = (y - self.top) // ROW
            if 0 <= x < self.tile[0] and 0 <= y < self.tile[1]:
                self.click(np.array([x, y]) / self.fit)
            elif x >= 0 and 0 <= row < len(METHODS) and list(METHODS)[row] == "VGGT" and "VGGT" not in self.clouds:
                self.colab()
            elif x >= 0 and 0 <= row < len(METHODS) and list(METHODS)[row] in self.clouds:
                self.shown = list(METHODS)[row]
                self.refresh()
        elif event == cv.EVENT_MOUSEMOVE and self.drag:
            if self.moved or np.hypot(x - self.drag[0], y - self.drag[1]) > 4:
                self.yaw -= (x - self.drag[0]) * .008
                self.pitch = float(np.clip(self.pitch - (y - self.drag[1]) * .006, 0, 1.3))
                self.drag, self.moved, self.spin = (x, y), True, False
                self.touched = self.changed = True
        elif event == cv.EVENT_LBUTTONUP and self.drag:
            self.drag = None
            # A press without a drag is a click on the surface. spots says which photo pixel is there.
            if not self.moved and in_3d and self.spots is not None and self.spots[y, x].min() >= 0:
                self.click(self.spots[y, x, :2].astype(float))

    def colab(self):
        """Open the notebook and the folder with the photos. fetch() waits for the result."""
        if not self.path or self.asked or not self.bill:
            return
        self.asked = time.time()
        webbrowser.open(COLAB)
        if sys.platform == "darwin":
            subprocess.run(["open", str(self.path.parent)])
        self.found["VGGT"] = "Run all in Colab, pick the photos. It loads by itself"
        self.refresh()

    def fetch(self):
        """Import VGGT's result from Downloads: the newest one made from these photos."""
        if not self.path or "VGGT" in self.clouds:
            return
        taken = (self.path.parent / self.name).stat().st_mtime
        ready = [f for f in DOWNLOADS.glob("vggt*.npz") if f.stat().st_mtime > taken]
        for file in sorted(ready, key=lambda f: -f.stat().st_mtime):
            try:
                scene = vggt(file, self.photo, self.name).align(self.bill[0], CARD if self.bill[3:4] == ("card",) else size)
            except Exception:  # still downloading, or made from other photos
                continue
            shutil.copyfile(file, self.path)  # next time it opens at once
            self.asked = None
            self.add("VGGT", scene)
            return

    def click(self, pixel):
        if self.bill:
            self.clicks = [pixel] if len(self.clicks) == 2 else self.clicks + [pixel]
            self.refresh()

    def key(self, key):
        if key == ord("s"):
            self.spin = not self.spin
        elif key == ord("h"):
            self.help, self.changed = not self.help, True
        elif key == ord("r"):
            self.clicks = []
            self.refresh()

    def tick(self, seconds):
        """Move the intro and the spin forward. Returns True if the picture changed."""
        if self.intro < 1 and self.showing():
            self.intro, self.changed = min(1, self.intro + seconds / 2), True
        if self.spin:
            self.yaw, self.changed = self.yaw + .5 * seconds, True
        changed, self.changed = self.changed, False
        return changed


def mark(view, ends):
    """The orange line with white-rimmed dots."""
    line(view, ends, ORANGE, 3)
    for end in ends.round().astype(int):
        cv.circle(view, end, 6, WHITE, -1, cv.LINE_AA)
        cv.circle(view, end, 4, ORANGE, -1, cv.LINE_AA)


def width(text, size, weight):
    return cv.getTextSize((0, 0), text, (0, 0), FONT, size, weight)[2]


def tag(view, text, at):
    """A label on a dark pill, kept inside the picture."""
    half = width(text, 16, 600) / 2
    x, y = np.clip(at, [half + 16, 16], [view.shape[1] - half - 16, view.shape[0] - 16])
    cv.line(view, (int(x - half), int(y)), (int(x + half), int(y)), (25, 25, 25), 26, cv.LINE_AA)
    write(view, text, (x - half, y + 6), WHITE, 16, 600)


def write_right(view, text, at, color, size, weight=400):
    """Draw text that ends at this spot."""
    wide = width(text, size, weight)
    write(view, text, (at[0] - wide, at[1]), color, size, weight)


def solve(view, names, path):
    """Find the ruler, then add each method to the view as soon as it finishes."""
    try:
        # Load the DA3 network while we look for the ruler. If that fails, reconstruct() says why.
        network = ThreadPoolExecutor(1).submit(da3_session)
        photos = view.photos
        for i, photo in enumerate(photos):
            bill = find_ruler(photo)
            if bill:
                break
        else:
            view.problem = "No ruler found. Lay a $1 bill, a $100 bill or a bank card flat in view"
            return
        view.start([photo] + photos[:i] + photos[i+1:], bill)  # the photo with the ruler goes first
        vggt_path = path / "vggt.npz" if path.is_dir() else path.with_suffix(".vggt.npz")
        if len(photos) < 2:
            view.found["DA3 multi-view"] = "Needs photos from several places"
        view.path, view.name = vggt_path, names[i]
        if not vggt_path.exists():
            view.found["VGGT"] = "Too big for this Mac. Click to run it on Colab"
            view.fetch()
        wait([network])
        for method, found in reconstruct(view.photos, bill, vggt_path, names[i]):
            view.add(method, found)
    finally:
        view.busy = False
        view.refresh()


def show(view, names, path):
    # Work in the background so the window keeps moving.
    threading.Thread(target=solve, args=(view, names, path), daemon=True).start()
    cv.namedWindow(TITLE, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(TITLE, view.mouse)
    before = second = looked = time.time()
    while True:
        now = time.time()
        if view.busy and now - second > 1:  # count the seconds while a method runs
            second = now
            view.refresh()
        if now - looked > 1:
            looked = now
            view.fetch()
        moving = view.tick(min(now - before, .05))
        before = now
        if moving:
            cv.imshow(TITLE, view.draw())
        key = cv.waitKey(1 if moving else 15)
        if key in (27, ord("q")) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
            break
        view.key(key)
    cv.destroyWindow(TITLE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=str(Path(__file__).with_name("ruler.jpg")))
    parser.add_argument("--points", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="line to measure, in pixels of the photo after it is shrunk to 1200")
    parser.add_argument("--save", help="write the finished view to an image and exit")
    args = parser.parse_args()
    path = Path(args.path)
    photos, names = load(path)
    view = View(photos)
    if args.points:
        view.clicks = list(np.reshape(args.points, (2, 2)))
    if not args.save:
        return show(view, names, path)
    solve(view, names, path)
    if view.problem:
        sys.exit(view.problem)
    view.intro = 1
    if len(view.clicks) == 2:
        rows = readings(view.bill, view.found, view.clicks)
        length, source, miss = choose(rows["Homography"][0], [s for s in view.found.values() if isinstance(s, Scene)], view.clicks)
        print(f"Answer: {length:.1f} mm. {verdict(source, miss)}")
        for method, row in rows.items():
            print(f"{method:24} {row[0]:6.1f} mm")
    for method, found in view.found.items():
        if isinstance(found, str):
            print(f"{method}: {found}")
    if not cv.imwrite(args.save, view.draw()):
        sys.exit(f"Cannot write {args.save}")


if __name__ == "__main__":
    main()
