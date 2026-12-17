"""Measure one line with every method at once and explore the scene in 3D.

    python compare.py photo.jpg          one photo: homography and DA3
    python compare.py folder_of_photos   several photos of one scene: adds COLMAP
"""
import argparse
import sys
import threading
from pathlib import Path

import cv2 as cv
import numpy as np

from bill import measure
from card import find_card
from finder import detect
from recon import Scene, choose, reconstruct
from screen import BACK, GREEN, ORANGE, WHITE, write

TITLE = "BillRuler 3D"
PANEL = (660, 560)  # width and height of the photo panel and of the 3D panel
KEYS = "Click 2 points   Drag: orbit   1-9: cloud   S: spin   +/-: zoom   R: reset   Q: quit"
COLORS = [(170, 170, 170), GREEN, (0, 190, 255), (255, 150, 60), (200, 110, 255), (80, 110, 255)]


def find_ruler(photo):
    """The bill, or else a card."""
    bill = detect(photo)
    if bill and bill[2] >= .32:  # same confidence rule as the live view
        return bill
    card = find_card(photo)
    return card and (*card, 1, "card")


def load(path, longest=1200):
    """Read a photo, or a folder of them. The first one showing the bill goes first."""
    path = Path(path)
    files = sorted(f for f in path.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")) if path.is_dir() else [path]
    photos, names = [], []
    for file in files:
        photo = cv.imread(str(file))
        if photo is None:
            sys.exit(f"Cannot read {file}. Use JPG or PNG")
        scale = min(1, longest / max(photo.shape[:2]))
        photos.append(cv.resize(photo, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA))
        names.append(file.name)
    if len({p.shape for p in photos}) > 1:
        sys.exit("Photos must all have the same size and orientation")
    for i, photo in enumerate(photos):
        bill = find_ruler(photo)
        if bill:
            order = [i] + [j for j in range(len(photos)) if j != i]
            return [photos[j] for j in order], names[i], bill
    sys.exit("No ruler found. Lay a $1 bill, a $100 bill or a bank card flat in view")


def readings(bill, scenes, clicks):
    """One row per method: name, inches, height of both ends, bill fit error."""
    homography, baseline = measure(bill, clicks)
    rows = [("Single scale", baseline, None, None), ("Homography", homography, None, None)]
    for scene in scenes:
        rows.append((scene.name, scene.length(clicks), scene.inches(clicks)[:, 2], scene.error))
    return rows


class View:
    """Everything on screen. draw() has no side effects, so it can be saved to a file."""

    def __init__(self, photo, bill):
        self.photo, self.bill = photo, bill
        self.scenes, self.notes, self.clouds = [], {}, {}
        self.clicks, self.shown = [], 0
        self.spin, self.busy = False, True
        self.yaw, self.pitch, self.zoom, self.drag = -.5, .9, 1., None
        self.fit = min(PANEL[0] / photo.shape[1], PANEL[1] / photo.shape[0])

    def add(self, method, found):
        if not isinstance(found, Scene):
            self.notes[method] = found
            return
        # Sample each 3D point's color from the photo once.
        at = np.clip(found.pixels.round().astype(int), 0, np.array(self.photo.shape[1::-1]) - 1)
        self.clouds[found] = found.inches(found.pixels), self.photo[at[:, 1], at[:, 0]]
        self.scenes.append(found)  # last, because the window thread reads this list

    def project(self, points, center, span):
        """Orbit camera: turn by yaw, tilt by pitch, then drop the depth axis."""
        x, y, z = ((points - center) * [1, -1, 1]).T  # y up on screen instead of down
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x, y = c * x - s * y, s * x + c * y
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        up, near = s * y + c * z, s * z - c * y
        size = self.zoom * .85 * min(PANEL) / span
        return np.c_[x * size + PANEL[0] / 2, PANEL[1] / 2 - up * size], near

    def draw_cloud(self):
        panel = np.full((PANEL[1], PANEL[0], 3), BACK, np.uint8)
        if not self.scenes:
            return panel
        scene = self.scenes[min(self.shown, len(self.scenes) - 1)]
        points, colors = self.clouds[scene]
        center = np.median(points, axis=0)
        span = max(4, np.percentile(np.linalg.norm(points - center, axis=1), 90) * 2)
        spots, near = self.project(points, center, span)
        order = np.argsort(near)  # far points first, so near ones cover them
        spots = spots[order].round().astype(int)
        colors = colors[order]
        drawn = np.zeros(panel.shape[:2], np.uint8)
        for dx in (0, 1):
            for dy in (0, 1):
                x, y = spots[:, 0] + dx, spots[:, 1] + dy
                ok = (x >= 0) & (x < PANEL[0]) & (y >= 0) & (y < PANEL[1])
                panel[y[ok], x[ok]] = colors[ok]
                drawn[y[ok], x[ok]] = 1
        # Points spread apart when seen from the side or zoomed. Grow them into the small gaps.
        for _ in range(int(np.ceil(2 * self.zoom))):
            gaps = (cv.boxFilter(drawn, cv.CV_16S, (3, 3), normalize=False) >= 3) & (drawn == 0)
            count = np.maximum(cv.boxFilter(drawn, cv.CV_32F, (3, 3), normalize=False), 1)
            total = cv.boxFilter(np.float32(panel * drawn[:, :, None]), -1, (3, 3), normalize=False)
            panel[gaps] = (total[gaps] / count[gaps][:, None]).astype(np.uint8)
            drawn[gaps] = 1
        if self.clicks:
            ends = self.project(scene.inches(self.clicks), center, span)[0].round().astype(int)
            cv.line(panel, ends[0], ends[-1], ORANGE, 3, cv.LINE_AA)
            for end in ends:
                cv.circle(panel, end, 6, (255, 255, 255), -1, cv.LINE_AA)
        write(panel, scene.name, (12, 24))
        return panel

    def draw_photo(self):
        panel = np.full((PANEL[1], PANEL[0], 3), BACK, np.uint8)
        small = cv.resize(self.photo, None, fx=self.fit, fy=self.fit, interpolation=cv.INTER_AREA)
        cv.polylines(small, [(self.bill[1] * self.fit).round().astype(np.int32)], True, GREEN, 2, cv.LINE_AA)
        if self.clicks:
            ends = (np.array(self.clicks) * self.fit).round().astype(int)
            cv.line(small, ends[0], ends[-1], ORANGE, 3, cv.LINE_AA)
            for end in ends:
                cv.circle(small, end, 6, (255, 255, 255), -1, cv.LINE_AA)
        panel[:small.shape[0], :small.shape[1]] = small[:PANEL[1], :PANEL[0]]
        return panel

    def draw(self):
        view = np.hstack([self.draw_photo(), self.draw_cloud()])
        table = np.full((268, view.shape[1], 3), BACK, np.uint8)
        y = 28
        if len(self.clicks) == 2:
            rows = readings(self.bill, self.scenes, self.clicks)
            inches, source, miss = choose(rows[1][1], self.scenes, self.clicks)
            write(table, f"{inches:.2f} in", (14, 38), WHITE, 34, 700)
            write(table, verdict(source, miss), (270, 32), (255, 255, 255))
            y = 68
            longest = max(row[1] for row in rows)
            for i, (name, inches, height, error) in enumerate(rows):
                color = COLORS[i % len(COLORS)]
                write(table, name, (14, y), color)
                write(table, f"{inches:6.2f} in   {inches * 2.54:6.2f} cm", (270, y), (255, 255, 255))
                cv.rectangle(table, (530, y - 12), (530 + int(260 * inches / longest), y), color, -1)
                if height is None:
                    write(table, "assumes flat", (830, y), (120, 120, 120))
                else:
                    write(table, f"above table {height[0]:.1f}, {height[1]:.1f} in    bill fit {error:.2f} in", (830, y), (190, 190, 190))
                y += 26
        else:
            write(table, "Click two points on the photo", (14, y), (255, 255, 255))
            y += 26
        for method, note in self.notes.items():
            write(table, note if note.startswith(method) else f"{method}: {note}", (14, y), (120, 120, 120))
            y += 26
        status = "Reconstructing...   " if self.busy else ""
        write(table, status + KEYS, (14, 258), (0, 200, 255) if self.busy else (150, 150, 150))
        return np.vstack([view, table])

    def mouse(self, event, x, y, flags, data):
        if event == cv.EVENT_LBUTTONDOWN:
            point = np.array([x, y]) / self.fit
            if x >= PANEL[0] and y < PANEL[1]:
                self.drag = x, y
            elif point[0] < self.photo.shape[1] and point[1] < self.photo.shape[0] and y < PANEL[1]:
                if len(self.clicks) == 2:
                    self.clicks = []
                self.clicks = self.clicks + [point]
        elif event == cv.EVENT_MOUSEMOVE and self.drag:
            self.yaw += (x - self.drag[0]) * .008
            self.pitch = np.clip(self.pitch + (y - self.drag[1]) * .008, 0, np.pi / 2)
            self.drag = x, y
        elif event == cv.EVENT_LBUTTONUP:
            self.drag = None


def verdict(source, miss):
    """Say in words why this number was chosen."""
    if miss is None:
        return "Homography. Flatness not checked yet"
    if source == "Homography":
        return f"Homography. Points look flat (expected error from height {miss:.0%})"
    return f"{source}. Points are off the table, so the homography would be about {miss:.0%} off"


def solve(view, photos, name, vggt_path):
    """Add each method to the view as soon as it finishes."""
    try:
        for method, found in reconstruct(photos, view.bill, vggt_path, name):
            view.add(method, found)
    finally:
        view.busy = False


def show(view, photos, name="", vggt_path=None):
    # Work in the background so the window responds while COLMAP runs.
    threading.Thread(target=solve, args=(view, photos, name, vggt_path), daemon=True).start()
    cv.namedWindow(TITLE, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(TITLE, view.mouse)
    while True:
        if view.spin:
            view.yaw += .02
        cv.imshow(TITLE, view.draw())
        key = cv.waitKey(15)
        if key in (27, ord("q")) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
            break
        if ord("1") <= key <= ord("9"):
            view.shown = key - ord("1")
        if key == ord("s"):
            view.spin = not view.spin
        if key == ord("r"):
            view.clicks = []
        if key in (ord("="), ord("-")):
            view.zoom *= 1.1 if key == ord("=") else 1 / 1.1
    cv.destroyWindow(TITLE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=str(Path(__file__).with_name("ruler.jpg")))
    parser.add_argument("--points", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="line to measure, in pixels of the photo after it is shrunk to 1200")
    parser.add_argument("--save", help="write the finished view to an image and exit")
    args = parser.parse_args()
    photos, name, bill = load(args.path)
    path = Path(args.path)
    vggt_path = path / "vggt.npz" if path.is_dir() else path.with_suffix(".vggt.npz")
    view = View(photos[0], bill)
    if args.points:
        view.clicks = list(np.reshape(args.points, (2, 2)))
    if not args.save:
        return show(view, photos, name, vggt_path)
    solve(view, photos, name, vggt_path)
    if len(view.clicks) == 2:
        inches, source, miss = choose(measure(bill, view.clicks)[0], view.scenes, view.clicks)
        print(f"Answer: {inches:.2f} in. {verdict(source, miss)}")
        for method, inches, height, error in readings(bill, view.scenes, view.clicks):
            print(f"{method:24} {inches:6.2f} in")
    for method, note in view.notes.items():
        print(f"{method}: {note}")
    if not cv.imwrite(args.save, view.draw()):
        sys.exit(f"Cannot write {args.save}")


if __name__ == "__main__":
    main()
