"""Everything you see: one window with the camera, an overhead view and a 3D view.

All three are the same table seen through a different 3x3 matrix (inches -> pixels).
No depth is guessed. The 3D view only needs the ruler, so it runs live.
"""
import cv2 as cv
import numpy as np

from tracker import bill_plane

FONT = cv.FontFace("sans")
BACK = (8, 8, 8)
GREEN, ORANGE, WHITE, GRAY = (110, 225, 90), (50, 140, 255), (245, 245, 245), (150, 150, 150)
GAP, BAR = 6, 76  # pixels between the pictures, and the height of the bottom bar
FOCAL = 1.2  # focal length of the phone in picture widths, measured from the card
REACH = 13  # show the table this many inches around the ruler
NAMES = {"dollar": "$1 bill", "dollar_back": "$1 bill (back)", "hundred": "$100 bill",
         "hundred_back": "$100 bill (back)", "card": "Card"}
VIEWS = {"camera": "Camera", "overhead": "Overhead", "table": "3D"}
HELP = [("Click", "measure between two points"), ("Click a small view", "make it the big one"),
        ("Drag / scroll in 3D", "turn / zoom"), ("1  2  3", "camera, overhead, 3D"), ("S", "spin the 3D view"),
        ("C", "use the bill or the card"), ("R", "clear the line"), ("Space", "pause"),
        ("A", "find boxes by itself"), ("V", "save a photo"), ("M", "compare with COLMAP, DA3 and VGGT"), ("Q", "quit")]


def write(image, text, at, color=WHITE, size=16, weight=400):
    """Draw text and return where it ends."""
    return cv.putText(image, text, (int(at[0]), int(at[1])), color, FONT, size, weight)[0]


def framing(shape, result):
    """Which part of the table to show: middle x, middle y, inches across, turn."""
    H, corners = result[:2]
    h, w = shape[:2]
    middle = corners.mean(0)
    # Spread points over the photo and find them on the table. Skip any past the horizon.
    x, y = np.meshgrid(np.linspace(0, w, 25), np.linspace(0, h, 25))
    spots = H @ np.array([x.ravel(), y.ravel(), np.ones(625)])
    home = H @ [*middle, 1]
    spots = (spots[:2] / spots[2])[:, spots[2] * home[2] > 0].T
    home = home[:2] / home[2]
    spots = spots[np.linalg.norm(spots - home, axis=1) < REACH]
    # Keep right in the photo as right on the table.
    side = H @ [middle[0] + 1, middle[1], 1]
    side = side[:2] / side[2] - home
    turn = np.arctan2(side[1], side[0])
    c, s = np.cos(turn), np.sin(turn)
    level = spots @ [[c, -s], [s, c]]
    low, high = level.min(0), level.max(0)
    across = max(high[0] - low[0], (high[1] - low[1]) * w / h)
    return np.array([*([[c, -s], [s, c]] @ (low + high) / 2), across, turn])


def glide(old, new):
    """Move the framing smoothly, and not at all for tiny changes."""
    if old is None:
        return new
    change = new - old
    change[3] = (change[3] + np.pi) % (2 * np.pi) - np.pi  # turn the short way around
    if np.abs(change[:3]).max() < .03 * old[2] and abs(change[3]) < .05:
        return old
    return old + .15 * change


def overhead(frame, size):
    """Inches -> pixels, looking straight down."""
    x, y, across, turn = frame
    c, s = np.cos(turn), np.sin(turn)
    scale = size[0] / across
    R = scale * np.array([[c, s], [-s, c]])
    return np.array([[*R[0], size[0] / 2 - R[0] @ [x, y]], [*R[1], size[1] / 2 - R[1] @ [x, y]], [0, 0, 1]])


def orbit(frame, size, yaw, pitch, zoom):
    """3x4 camera matrix K[R|t] of a pretend camera circling the table. z points into the table."""
    x, y, across, turn = frame
    R = cv.Rodrigues(np.array([-pitch, 0, 0]))[0] @ cv.Rodrigues(np.array([0, 0, yaw - turn]))[0]
    away = 2.5 * across
    focal = zoom * .95 * away * size[0] / across
    K = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] * .56], [0, 0, 1]])
    return K @ np.c_[R, R @ [-x, -y, 0] + [0, 0, away]]


def phone(shape, H):
    """Where the phone is, in inches on the table, and the four corners of its picture."""
    h, w = shape[:2]
    K = np.array([[FOCAL * w, 0, w / 2], [0, FOCAL * w, h / 2], [0, 0, 1]])
    # A flat table seen by a camera is K [r1 r2 t]. Undo K and the scale to get the pose.
    pose = np.linalg.inv(K) @ np.linalg.inv(H)
    pose /= np.linalg.norm(pose[:, :2], axis=0).mean() * np.sign(pose[2, 2])
    U, _, Vt = np.linalg.svd(np.c_[pose[:, :2], np.cross(pose[:, 0], pose[:, 1])])
    R = U @ Vt
    spot = -R.T @ pose[:, 2]
    rays = np.linalg.inv(K) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]])
    return spot, (spot[:, None] + R.T @ rays * abs(spot[2]) * .22).T


def project(P, points):
    """3D inches -> pixels."""
    spots = P @ np.c_[np.float64(points), np.ones(len(points))].T
    return (spots[:2] / spots[2]).T


def line(view, points, color, thick=1, closed=False):
    cv.polylines(view, [np.round(points).astype(np.int32)], closed, color, thick, cv.LINE_AA)


def flat_view(photo, result, matrix, size, fade=False, view=None):
    """The photo laid on the table and seen through another matrix."""
    H, corners = result[:2]
    h, w = photo.shape[:2]
    # Leave out what is past the horizon or far away. A quarter of the size is enough for this.
    x, y = np.meshgrid(np.arange(0, w, 4), np.arange(0, h, 4))
    X, Y, depth = (H[:, :1] * x.ravel() + H[:, 1:2] * y.ravel() + H[:, 2:]).astype(np.float32)
    home = H @ [*corners.mean(0), 1]
    far = np.hypot(X / depth - home[0] / home[2], Y / depth - home[1] / home[2])
    keep = np.where(depth * home[2] > 0, np.clip((REACH + 3 - far) / (4 if fade else .1), 0, 1), 0)
    keep = cv.resize(np.uint8(keep * 255).reshape(x.shape), (w, h))
    move = matrix @ H
    top = cv.warpPerspective(photo, move, size, flags=cv.INTER_AREA if size[0] < w else cv.INTER_LINEAR)
    keep = cv.cvtColor(cv.warpPerspective(keep, move, size), cv.COLOR_GRAY2BGR)
    if view is None:
        view = np.full_like(top, BACK)
    return cv.add(cv.multiply(top, keep, scale=1 / 255), cv.multiply(view, 255 - keep, scale=1 / 255))


def render(photo, result, matrix, clicks, boxes, outline=bill_plane, view=None):
    """Draw the ruler, boxes and line on one view. matrix None means the camera itself."""
    if not result:
        return (photo.copy() if matrix is None else np.full_like(photo, BACK)), None
    if matrix is None:
        matrix = np.linalg.inv(result[0])
        view = photo.copy()
    elif view is None:
        view = flat_view(photo, result, matrix, photo.shape[1::-1])
    place = lambda points: cv.perspectiveTransform(np.float32([points]), matrix)[0]
    line(view, place(outline), GREEN, 2, True)
    for box, length, width in boxes:
        line(view, place(box), (0, 220, 255), 2, True)
        tag(view, f"{length:.2f} x {width:.2f}", place(box).mean(0))
    if not clicks:
        return view, None
    ends = place(clicks)
    line(view, ends, ORANGE, 3)
    for end in ends:
        cv.circle(view, end.round().astype(int), 6, WHITE, -1, cv.LINE_AA)
        cv.circle(view, end.round().astype(int), 4, ORANGE, -1, cv.LINE_AA)
    if len(clicks) < 2:
        return view, None
    inches = cv.norm(clicks[1] - clicks[0])
    tag(view, f"{inches:.2f} in", ends.mean(0) - [0, 22])
    return view, inches


def tag(view, text, at):
    """A label on a dark pill so it can be read on any background."""
    half = 5 + 4.4 * len(text)
    x, y = np.clip(at, [half + 4, 16], [view.shape[1] - half - 4, view.shape[0] - 16])
    for end in (8, 0):  # two widths of the same thick line make round ends
        cv.line(view, (int(x - half + 12), int(y)), (int(x + half - 12), int(y)), (25, 25, 25), 24 - end, cv.LINE_AA)
    write(view, text, (x - half + 5, y + 5), WHITE, 16, 600)


class Screen:
    """One big view, two small ones and a bar with the answer."""

    def __init__(self):
        self.order = ["camera", "overhead", "table"]  # the first one is big
        self.frame = None  # part of the table being shown
        self.yaw, self.pitch, self.zoom = .5, .95, 1.
        self.spin, self.help, self.drag, self.moved = True, False, None, False
        self.places, self.matrices, self.last, self.count = {}, {}, {}, 0

    def enlarge(self, name):
        i = self.order.index(name)
        self.order[0], self.order[i] = self.order[i], self.order[0]

    def layout(self, shape):
        h, w = shape[:2]
        small = (h - GAP) // 2
        wide = round(small * w / h)
        self.places = {self.order[0]: (0, 0, w, h), self.order[1]: (w + GAP, 0, wide, small),
                       self.order[2]: (w + GAP, h - small, wide, small)}
        return np.full((h + BAR, w + GAP + wide, 3), BACK, np.uint8)

    def draw(self, photo, result, clicks, boxes, outline, lost, status):
        canvas = self.layout(photo.shape)
        if result:
            self.frame = glide(self.frame, framing(photo.shape, result))
        if self.spin and not self.drag:
            self.yaw += .008
        shown = clicks if lost is None else []
        camera, inches = render(photo, result, None, shown, boxes, outline)
        if lost is not None:
            # A lost line stays gray where it was last seen.
            line(camera, cv.perspectiveTransform(np.float32([clicks]), np.linalg.inv(lost))[0], (170, 170, 170), 3)
        self.matrices = {}
        self.count += 1
        for i, (name, (x, y, w, h)) in enumerate(self.places.items()):
            if i and (i + self.count) % 2 and self.last.get(name) is not None and self.last[name].shape == (h, w, 3):
                # The two small views take turns, so each frame draws only one of them.
                canvas[y:y+h, x:x+w] = self.last[name]
                continue
            if name == "camera":
                view = camera if x == 0 else cv.resize(camera, (w, h), interpolation=cv.INTER_AREA)
                if result:
                    self.matrices[name] = np.diag([w / photo.shape[1], h / photo.shape[0], 1]) @ np.linalg.inv(result[0])
            elif not result:
                view = np.full((h, w, 3), (20, 20, 20), np.uint8)
                write(view, "Waiting for a ruler", (w / 2 - 62, h / 2), GRAY, 15)
            elif name == "overhead":
                matrix = self.matrices[name] = overhead(self.frame, (w, h))
                view, _ = render(photo, result, matrix, shown, boxes, outline, flat_view(photo, result, matrix, (w, h)))
            else:
                view = self.table(photo, result, shown, boxes, outline, (w, h))
            write(view, VIEWS[name], (12, 24), (0, 0, 0), 15, 700)
            write(view, VIEWS[name], (11, 23), WHITE, 15, 700)
            canvas[y:y+h, x:x+w] = self.last[name] = view
        self.bar(canvas[photo.shape[0]:], result, inches, clicks, lost, status)
        if self.help:
            self.keys(canvas)
        return canvas

    def table(self, photo, result, clicks, boxes, outline, size):
        """The table in 3D with a grid under it and the phone above it."""
        P = orbit(self.frame, size, self.yaw, self.pitch, self.zoom)
        matrix = self.matrices["table"] = P[:, [0, 1, 3]]  # the table is z = 0, so that column drops out
        view = np.full((size[1], size[0], 3), (20, 18, 16), np.uint8)
        x, y = self.frame[:2].round()
        for i in range(-20, 21, 2):
            line(view, project(P, [[x + i, y - 20, 0], [x + i, y + 20, 0]]), (44, 40, 36))
            line(view, project(P, [[x - 20, y + i, 0], [x + 20, y + i, 0]]), (44, 40, 36))
        view = flat_view(photo, result, matrix, size, True, view)
        view, _ = render(photo, result, matrix, clicks, boxes, outline, view)
        spot, corners = phone(photo.shape, result[0])
        tip, base = project(P, [spot])[0], project(P, corners)
        for corner in base:
            line(view, [tip, corner], (235, 190, 120))
        line(view, base, (235, 190, 120), 2, True)
        ruler = cv.perspectiveTransform(result[1].mean(0)[None, None], result[0])[0, 0]
        line(view, [tip, project(P, [[*ruler, 0]])[0]], (110, 90, 60))
        away = np.linalg.norm(spot - [*ruler, 0])
        write(view, f"Phone {away:.0f} in away", (11, size[1] - 12), (235, 190, 120), 14, 600)
        return view

    def bar(self, bar, result, inches, clicks, lost, status):
        if inches:
            end = write(bar, f"{inches:.2f} in", (14, 50), WHITE, 40, 700)[0]
            write(bar, f"{inches * 2.54:.2f} cm", (end + 16, 49), GRAY, 22)
        elif lost is not None:
            write(bar, "Line lost. Put the object back or press R", (14, 46), GRAY, 22)
        elif result:
            write(bar, "Click the other end" if clicks else "Click two points to measure", (14, 46), GRAY, 22)
        else:
            write(bar, "Lay a $1 bill, a $100 bill or a bank card flat in view", (14, 46), GRAY, 22)
        w = bar.shape[1]
        text = status or (NAMES.get(result[3], "Bill") if result else "Looking...")
        cv.circle(bar, (w - 250, 40), 6, GREEN if result and not status else (0, 190, 255), -1, cv.LINE_AA)
        write(bar, text, (w - 236, 46), WHITE, 18, 600)
        write(bar, "H  help", (w - 70, 46), GRAY, 16)

    def keys(self, canvas):
        h, w = canvas.shape[:2]
        x, y = w // 2 - 270, h // 2 - 215
        panel = canvas[y:y+430, x:x+540]
        panel[:] = panel // 8 + 18
        for i, (key, text) in enumerate(HELP):
            write(panel, key, (28, 48 + 31 * i), WHITE, 17, 600)
            write(panel, text, (230, 48 + 31 * i), (190, 190, 190), 17)

    def find(self, x, y):
        """Which view is under the mouse, and the spot inside it."""
        for name, (left, top, w, h) in self.places.items():
            if left <= x < left + w and top <= y < top + h:
                return name, (x - left, y - top)
        return None, None

    def mouse(self, event, x, y, flags):
        """Handle turning and switching views. Returns the clicked spot in inches, if any."""
        name, spot = self.find(x, y)
        big = name == self.order[0]
        if event == cv.EVENT_MOUSEWHEEL and name == "table":
            self.zoom = float(np.clip(self.zoom * (1.1 if flags > 0 else 1 / 1.1), .5, 4))
        elif event == cv.EVENT_LBUTTONDOWN and name == "table":
            self.drag, self.moved = (x, y), False
        elif event == cv.EVENT_LBUTTONDOWN and name and not big:
            self.enlarge(name)
        elif event == cv.EVENT_LBUTTONDOWN and big and name in self.matrices:
            return self.inches(name, spot)
        elif event == cv.EVENT_MOUSEMOVE and self.drag:
            if self.moved or np.hypot(x - self.drag[0], y - self.drag[1]) > 4:
                self.yaw += (x - self.drag[0]) * -.008
                self.pitch = float(np.clip(self.pitch - (y - self.drag[1]) * .006, 0, 1.2))
                self.drag, self.moved, self.spin = (x, y), True, False
        elif event == cv.EVENT_LBUTTONUP and self.drag:
            self.drag = None
            # A press without a drag is a normal click.
            if not self.moved and name == "table":
                if big and name in self.matrices:
                    return self.inches(name, spot)
                self.enlarge(name)

    def inches(self, name, spot):
        return cv.perspectiveTransform(np.float32([[spot]]), np.linalg.inv(self.matrices[name]))[0, 0]
