"""Everything you see: one window with the camera, an overhead view and a 3D view.

All three are the same table seen through a different 3x3 matrix (mm -> pixels).
No depth is guessed. The 3D view only needs the ruler, so it runs live.
"""
import time

import cv2 as cv
import numpy as np

from charts import HIGH, Charts
from relief import Relief, paint
from table import FOCAL, pose
from tracker import bill_plane

FONT = cv.FontFace("sans")
BACK = (8, 8, 8)
YELLOW = (0, 220, 255)
GREEN, ORANGE, WHITE, GRAY = (110, 225, 90), (50, 140, 255), (245, 245, 245), (150, 150, 150)
GAP, BAR = 6, 76  # pixels between the pictures, and the height of the bottom bar
FLY, HINT = 1.8, 2.6  # seconds for the opening flight, and for the wiggle that shows you can turn it
REACH = 330  # show the table this many mm around the ruler
NAMES = {"dollar": "$1 bill", "dollar_back": "$1 bill (back)", "hundred": "$100 bill",
         "hundred_back": "$100 bill (back)", "card": "Card"}
VIEWS = {"camera": "Camera", "overhead": "Overhead", "table": "3D"}
MODES = {"line": "Line", "lines": "Connect", "object": "Object", "paint": "Paint"}  # the buttons in the bar
BUTTON = 84  # width of a button
HELP = [("Click", "measure between two points"), ("L, then click", "connected lines (Backspace: undo)"),
        ("O, then click", "size of a whole object, also 3D"), ("P, then drag", "paint over an object to size it"),
        ("Click a small view", "make it the big one"), ("1  2  3", "camera, overhead, 3D"),
        ("Drag / scroll in 3D", "turn / zoom"), ("S", "spin the 3D view"),
        ("D", "show or hide the charts"), ("C", "use the bill or the card"), ("R", "start over"), ("Space", "pause"), ("V", "save a photo"),
        ("G", "guided demo (arrows: back, skip)"), ("M", "compare COLMAP, DA3, VGGT"), ("Q", "quit")]


def write(image, text, at, color=WHITE, size=16, weight=400):
    """Draw text and return where it ends."""
    return cv.putText(image, text, (int(at[0]), int(at[1])), color, FONT, size, weight)[0]


def framing(shape, result):
    """Which part of the table to show: middle x, middle y, mm across, turn."""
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
    """Millimeters -> pixels, looking straight down."""
    x, y, across, turn = frame
    c, s = np.cos(turn), np.sin(turn)
    scale = size[0] / across
    R = scale * np.array([[c, s], [-s, c]])
    return np.array([[*R[0], size[0] / 2 - R[0] @ [x, y]], [*R[1], size[1] / 2 - R[1] @ [x, y]], [0, 0, 1]])


def orbit(frame, size, yaw, pitch, zoom):
    """A pretend camera circling the table: its K, rotation and shift. z points into the table."""
    x, y, across, turn = frame
    R = cv.Rodrigues(np.array([-pitch, 0, 0]))[0] @ cv.Rodrigues(np.array([0, 0, yaw - turn]))[0]
    away = 2.5 * across
    focal = zoom * .95 * away * size[0] / across
    K = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    return K, R, R @ [-x, -y, 0] + [0, 0, away]


def fly(shape, H, end, size, part):
    """A camera part of the way from the phone (0) to the orbit view (1)."""
    R, t, K = pose(shape, H)
    K = np.diag([size[0] / shape[1], size[1] / shape[0], 1]) @ K
    K2, R2, t2 = end
    part = part * part * (3 - 2 * part)  # start and stop gently
    R = cv.Rodrigues(cv.Rodrigues(R2 @ R.T)[0] * part)[0] @ R
    # Distance and zoom grow together, so the table keeps its size on the way.
    away = t[2] ** (1 - part) * t2[2] ** part
    zoom = (K[0, 0] / t[2]) * (1 - part) + (K2[0, 0] / t2[2]) * part
    K = (1 - part) * K + part * K2
    K[0, 0] = K[1, 1] = zoom * away
    side = (t / t[2]) * (1 - part) + (t2 / t2[2]) * part
    return K, R, side * away


def phone(shape, H):
    """Where the phone is, in mm on the table, and the four corners of its picture."""
    h, w = shape[:2]
    R, t, K = pose(shape, H)
    spot = -R.T @ t
    rays = np.linalg.inv(K) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]])
    return spot, (spot[:, None] + R.T @ rays * abs(spot[2]) * .22).T


def project(P, points):
    """3D mm -> pixels."""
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
    keep = np.where(depth * home[2] > 0, np.clip((REACH + 75 - far) / (100 if fade else 2), 0, 1), 0)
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
    if outline is not None:
        line(view, place(outline), GREEN, 2, True)
    for thing in boxes:
        line(view, place(thing.outline), YELLOW, 1, True)
        line(view, place(thing.box), YELLOW, 2, True)
        if not thing.height:
            tag(view, sizes(thing), place(thing.box).mean(0))
    if not len(clicks):
        return view, None
    ends = place(clicks)
    line(view, ends, ORANGE, 3)
    for end in ends:
        cv.circle(view, end.round().astype(int), 6, WHITE, -1, cv.LINE_AA)
        cv.circle(view, end.round().astype(int), 4, ORANGE, -1, cv.LINE_AA)
    if len(clicks) < 2:
        return view, None
    length = cv.norm(clicks[1] - clicks[0])
    tag(view, f"{length:.1f} mm", ends.mean(0) - [0, 22])
    return view, length


def sizes(thing):
    """The size of an object in words. Heights are a guess by a network, so they get an 'about'."""
    tall = f" x {thing.height:.0f}" if thing.height else ""
    return f"{thing.length:.0f} x {thing.width:.0f}{tall} mm"


def block(view, thing, P):
    """Draw a standing object as a 3D box. P takes 3D mm to pixels, and up is negative z."""
    if not thing or not thing.height:
        return
    floor = project(P, np.c_[thing.box, np.zeros(4)])
    top = project(P, np.c_[thing.box, np.full(4, -thing.height)])
    line(view, top, YELLOW, 2, True)
    for low, high in zip(floor, top):
        line(view, [low, high], YELLOW, 2)
    tag(view, sizes(thing), top.mean(0))


def chain(view, path, matrix):
    """Draw the connected lines, each with its length."""
    if not path:
        return
    spots = cv.perspectiveTransform(np.float32([path]), matrix)[0]
    line(view, spots, ORANGE, 3)
    for spot in spots:
        cv.circle(view, spot.round().astype(int), 6, WHITE, -1, cv.LINE_AA)
        cv.circle(view, spot.round().astype(int), 4, ORANGE, -1, cv.LINE_AA)
    for a, b, p, q in zip(path, path[1:], spots, spots[1:]):
        if cv.norm(p - q) > 60:  # no room on a short one
            tag(view, f"{cv.norm(np.subtract(a, b)):.1f}", (p + q) / 2)


def tag(view, text, at):
    """A label on a dark pill so it can be read on any background."""
    half = 5 + 4.4 * len(text)
    x, y = np.clip(at, [half + 4, 16], [view.shape[1] - half - 4, view.shape[0] - 16])
    for end in (8, 0):  # two widths of the same thick line make round ends
        cv.line(view, (int(x - half + 12), int(y)), (int(x + half - 12), int(y)), (25, 25, 25), 24 - end, cv.LINE_AA)
    write(view, text, (x - half + 5, y + 5), WHITE, 16, 600)


def hand(view, x, y, strength):
    """A small closed hand, drawn with circles. strength fades it in and out."""
    x, y = int(x), int(y)
    area = view[max(y-30, 0):y+34, max(x-30, 0):x+30]
    x, y = min(x, 30), min(y, 30)
    drawn = area.copy()
    for grow, color in ((3, (30, 30, 30)), (0, WHITE)):  # a dark rim, then the hand
        cv.ellipse(drawn, (x, y + 6), (15 + grow, 14 + grow), 0, 0, 360, color, -1, cv.LINE_AA)
        for i, high in enumerate((-5, -9, -9, -6)):
            cv.line(drawn, (x - 11 + 7 * i, y + high), (x - 11 + 7 * i, y + 4), color, 7 + 2 * grow, cv.LINE_AA)
        cv.line(drawn, (x - 18, y + 3), (x - 10, y + 10), color, 7 + 2 * grow, cv.LINE_AA)
    for i in range(3):
        cv.line(drawn, (x - 8 + 7 * i, y - 7), (x - 8 + 7 * i, y + 1), (90, 90, 90), 1, cv.LINE_AA)
    cv.addWeighted(drawn, strength, area, 1 - strength, 0, area)


class Screen:
    """One big view, two small ones and a bar with the answer."""

    def __init__(self):
        self.order = ["camera", "overhead", "table"]  # the first one is big
        self.frame = None  # part of the table being shown
        self.yaw, self.pitch, self.zoom = .5, .95, 1.
        self.spin = self.help = self.moved = self.stale = False
        self.mode, self.stroke, self.painting = "line", [], None  # painting: the view being painted on
        self.buttons = {}  # name -> rectangle on the canvas
        self.drag = self.canvas = self.shown = self.opened = self.note = None
        self.turned = False  # has the 3D view been dragged yet?
        self.places, self.matrices = {}, {}
        self.relief, self.waiting = Relief(), None
        self.charts, self.data = Charts(), True  # data: is the row of charts shown?

    def enlarge(self, name):
        i = self.order.index(name)
        self.order[0], self.order[i] = self.order[i], self.order[0]
        self.stale = True
        if name == "table" and i:
            self.opened = time.time()  # play the opening again

    def layout(self, shape):
        h, w = shape[:2]
        small = (h - GAP) // 2
        wide = round(small * w / h)
        self.places = {self.order[0]: (0, 0, w, h), self.order[1]: (w + GAP, 0, wide, small),
                       self.order[2]: (w + GAP, h - small, wide, small)}
        size = (h + BAR + HIGH * self.data, w + GAP + wide, 3)
        if self.canvas is None or self.canvas.shape != size:
            self.canvas = np.full(size, BACK, np.uint8)

    def draw(self, now, note=None):
        """Draw what changed since the last call. Returns False if nothing did."""
        self.stale |= note != self.note
        self.note = note
        seconds = time.time() - self.opened if self.opened else 0
        playing = now.result and (seconds < FLY + (0 if self.turned else HINT) or self.spin)
        fresh = now is not self.shown or self.stale or self.help
        if not fresh and not playing:
            return False
        photo, result = now.photo, now.result
        self.layout(photo.shape)
        if self.stale:
            self.canvas[:] = BACK  # wipe what the help left between the views
        self.stale, self.shown, self.mode = False, now, now.mode
        if fresh:
            self.buttons = {}  # each button is added again when it is drawn
        if result:
            self.frame = glide(self.frame, framing(photo.shape, result))
            self.waiting = self.waiting or time.time()
            if not now.moving and not now.paused:
                self.relief.update(photo, result, now.version, self.order[0] == "table")
            # Play the opening when the 3D shape is ready, or without it after 5 seconds.
            if self.opened is None and (self.relief.shape or not self.relief.working or time.time() - self.waiting > 5):
                self.opened = time.time()
        clicks = now.clicks if now.lost is None else []
        things = [now.thing] if now.thing else []
        self.matrices = {name: self.matrices[name] for name in self.matrices if result}
        for name, (x, y, w, h) in self.places.items():
            if not fresh and name != "table":
                continue  # only the 3D view moves by itself
            if name == "camera":
                view = self.camera(now, clicks, (w, h))
            elif not result:
                view = np.full((h, w, 3), (20, 20, 20), np.uint8)
                write(view, "Waiting for a ruler", (w / 2 - 62, h / 2), GRAY, 15)
            elif name == "overhead":
                matrix = self.matrices[name] = overhead(self.frame, (w, h))
                view, _ = render(photo, result, matrix, clicks, things, now.outline, flat_view(photo, result, matrix, (w, h)))
                chain(view, now.path, matrix)
            else:
                view = self.table(now, clicks, (w, h), seconds)
            write(view, VIEWS[name], (12, 24), (0, 0, 0), 15, 700)
            write(view, VIEWS[name], (11, 23), WHITE, 15, 700)
            if name == self.painting and len(self.stroke) > 1 and name in self.matrices:
                line(view, cv.perspectiveTransform(np.float32([self.stroke]), self.matrices[name])[0], YELLOW, 12)
            if note and not x:
                self.strip(view, note)
            self.canvas[y:y+h, x:x+w] = view
        if fresh:
            self.bar(self.canvas[photo.shape[0]:photo.shape[0]+BAR], now)
            if self.data:
                self.canvas[photo.shape[0]+BAR:] = self.charts.draw(self.canvas.shape[1], now)
        if self.help:
            self.keys()
            self.stale = True
        return True

    def strip(self, view, note):
        """One instruction at the bottom of the big view."""
        title, more, part, done, *buttons = note
        h, w = view.shape[:2]
        area = view[h-74:]
        area[:] = area // 6 + np.uint8([22, 20, 18])
        cv.rectangle(area, (0, 0), (w, 3), (60, 56, 52), -1)
        cv.rectangle(area, (0, 0), (int(w * part), 3), GREEN, -1)
        x = 20
        if done:
            cv.circle(area, (34, 38), 15, GREEN, -1, cv.LINE_AA)
            line(area, np.array([[27, 38], [32, 44], [42, 32]]), (20, 20, 20), 3)
            x = 62
        write(area, title, (x, 33), WHITE, 22, 700)
        warning = more.startswith("! ")
        write(area, more.removeprefix("! "), (x, 58), (80, 190, 255) if warning else (200, 200, 200), 16, 600 if warning else 400)
        for i, name in enumerate(reversed(buttons)):
            left = w - 14 - (i + 1) * (BUTTON + 8)
            self.button(area, name, (left, 20), False, h - 74)

    def button(self, area, name, at, on, down=0):
        """Draw a button and remember where it is. down: how far the area is from the top of the canvas."""
        x, y = at
        cv.rectangle(area, (x, y), (x + BUTTON, y + 32), GREEN if on else (62, 58, 54), -1, cv.LINE_AA)
        wide = cv.getTextSize((0, 0), name, (0, 0), FONT, 15, 600)[2]
        write(area, name, (x + (BUTTON - wide) / 2, y + 22), (20, 20, 20) if on else WHITE, 15, 600)
        self.buttons[name] = x, y + down, BUTTON, 32

    def camera(self, now, clicks, size):
        view, _ = render(now.photo, now.result, None, clicks, [now.thing] if now.thing else [], now.outline)
        if now.lost is not None:
            # A lost line stays gray where it was last seen.
            line(view, cv.perspectiveTransform(np.float32([now.clicks]), np.linalg.inv(now.lost))[0], (170, 170, 170), 3)
        if now.result:
            chain(view, now.path, np.linalg.inv(now.result[0]))
            R, t, K = pose(now.photo.shape, now.result[0])
            block(view, now.thing, K @ np.c_[R, t])
            h, w = now.photo.shape[:2]
            self.matrices["camera"] = np.diag([size[0] / w, size[1] / h, 1]) @ np.linalg.inv(now.result[0])
        return view if view.shape[1] == size[0] else cv.resize(view, size, interpolation=cv.INTER_AREA)

    def table(self, now, clicks, size, seconds):
        """The table in 3D with a grid under it and the phone above it."""
        if self.spin and not self.drag:
            self.yaw += .008
        wiggle = seconds - FLY
        wiggle = 0 if self.turned or not 0 < wiggle < HINT else np.sin(wiggle / HINT * 4 * np.pi) * np.sin(wiggle / HINT * np.pi)
        eye = orbit(self.frame, size, self.yaw + .3 * wiggle, self.pitch, self.zoom)
        if seconds < FLY:
            eye = fly(now.photo.shape, now.result[0], eye, size, seconds / FLY)
        K, R, t = eye
        P = K @ np.c_[R, t]
        matrix = self.matrices["table"] = P[:, [0, 1, 3]]  # the table is z = 0, so that column drops out
        view = np.full((size[1], size[0], 3), (20, 18, 16), np.uint8)
        if seconds > .5 * FLY:
            x, y = self.frame[:2].round()
            for i in range(-500, 501, 50):
                line(view, project(P, [[x + i, y - 500, 0], [x + i, y + 500, 0]]), (44, 40, 36))
                line(view, project(P, [[x - 500, y + i, 0], [x + 500, y + i, 0]]), (44, 40, 36))
        photo, result = now.photo, now.result
        shape = self.relief.shape
        if shape and shape.version == now.version:
            # The flat photo, darker, fills what the phone cannot see. The real shapes go on top.
            floor = flat_view(photo, result, matrix, size, seconds >= FLY, view)
            view = paint(cv.addWeighted(floor, .4, view, .6, 0), shape, photo, result, K, R, t)
        else:
            view = flat_view(photo, result, matrix, size, seconds >= FLY, view)
        view, _ = render(photo, result, matrix, clicks, [now.thing] if now.thing else [], now.outline, view)
        chain(view, now.path, matrix)
        block(view, now.thing, P)
        if seconds < FLY:
            return view
        blue = (235, 190, 120)
        spot, corners = phone(now.photo.shape, now.result[0])
        tip, base = project(P, [spot])[0], project(P, corners)
        for corner in base:
            line(view, [tip, corner], blue)
        line(view, base, blue, 2, True)
        away = np.linalg.norm(now.eye - [*cv.perspectiveTransform(np.float32([[result[1].mean(0)]]), result[0])[0, 0], 0])
        write(view, f"Phone {away / 10:.0f} cm away", (45 if size[0] < 500 else 50, 23), blue, 15, 600)
        if wiggle:
            hand(view, size[0] / 2 - 90 * wiggle, size[1] * .8, min(1, 4 * (HINT - seconds + FLY), 4 * (seconds - FLY)))
            write(view, "Drag to turn", (size[0] / 2 - 42, size[1] * .8 + 50), WHITE, 15, 600)
        return view

    def bar(self, bar, now):
        bar[:] = BACK
        length = cv.norm(now.clicks[1] - now.clicks[0]) if len(now.clicks) == 2 and now.lost is None else None
        if now.thing:
            end = write(bar, sizes(now.thing), (14, 50), WHITE, 40, 700)[0]
            write(bar, "about" if now.thing.height else "flat", (end + 14, 49), GRAY, 20)
        elif len(now.path) > 1:
            steps = np.diff(np.float32(now.path), axis=0)
            end = write(bar, f"{np.linalg.norm(steps, axis=1).sum():.1f} mm", (14, 50), WHITE, 40, 700)[0]
            closed = len(now.path) > 3 and now.path[0] is now.path[-1]
            write(bar, f"around, {cv.contourArea(np.float32(now.path)) / 100:.1f} cm2 inside" if closed
                  else f"total of {len(steps)}. Click the first point to close", (end + 14, 49), GRAY, 18)
        elif now.hint and now.result:
            write(bar, now.hint, (14, 46), WHITE, 22)
        elif length:
            end = write(bar, f"{length:.1f} mm", (14, 50), WHITE, 40, 700)[0]
            write(bar, f"{length / 1000:.4f} m", (end + 16, 49), GRAY, 22)
        elif now.lost is not None:
            write(bar, "Line lost. Put the object back or press R", (14, 46), GRAY, 22)
        elif now.result:
            write(bar, "Click the other end" if now.clicks else "Click two points to measure", (14, 46), GRAY, 22)
        else:
            write(bar, "Lay a $1 bill, $100 bill or bank card flat in view", (14, 46), GRAY, 22)
        text = NAMES.get(now.side, "Table remembered" if now.result else "Looking...")
        if now.moving:
            text = "Ruler moving"
        text = "Paused" if now.paused else text
        w = bar.shape[1]
        for i, (mode, name) in enumerate(MODES.items()):
            self.button(bar, name, (w - 640 + i * (BUTTON + 6), 24), mode == now.mode, now.photo.shape[0])
        cv.circle(bar, (w - 270, 40), 6, GREEN if now.side and not now.paused else (0, 190, 255), -1, cv.LINE_AA)
        write(bar, text, (w - 256, 46), WHITE, 18, 600)
        write(bar, "H  help", (w - 70, 46), GRAY, 16)

    def keys(self):
        """The help: everything else goes dark behind a solid card."""
        self.canvas[:] = self.canvas // 5
        h, w = self.canvas.shape[:2]
        tall = 70 + 42 * len(HELP)
        x, y = w // 2 - 330, max(0, (h - tall) // 2)
        card = self.canvas[y:y+tall, x:x+660]
        card[:] = (34, 32, 30)
        cv.rectangle(card, (0, 0), (659, card.shape[0] - 1), (90, 86, 80), 1)
        write(card, "Help", (32, 44), GREEN, 24, 700)
        write(card, "H to close", (550, 42), GRAY, 16)
        for i, (key, text) in enumerate(HELP):
            write(card, key, (32, 88 + 42 * i), WHITE, 20, 700)
            write(card, text, (260, 88 + 42 * i), WHITE, 20)

    def find(self, x, y):
        """Which view is under the mouse, and the spot inside it."""
        for name, (left, top, w, h) in self.places.items():
            if left <= x < left + w and top <= y < top + h:
                return name, (x - left, y - top)
        return None, None

    def mouse(self, event, x, y, flags):
        """Handle turning and switching views. Returns the clicked spot in mm, if any."""
        if event == cv.EVENT_LBUTTONDOWN:
            for name, (left, top, w, h) in self.buttons.items():
                if left <= x < left + w and top <= y < top + h:
                    return next((mode for mode, text in MODES.items() if text == name), name)
            if self.note and self.canvas is not None and y < self.places[self.order[0]][3] and y > self.places[self.order[0]][3] - 74 and x < self.places[self.order[0]][2]:
                return  # the instruction covers this part of the picture
        name, spot = self.find(x, y)
        big = name == self.order[0]
        if self.painting:
            # Every mouse move adds a spot to the stroke. Letting go finishes it.
            if name == self.painting and name in self.matrices:
                self.stroke.append(self.spot(name, spot))
                self.stale = True
            if event == cv.EVENT_LBUTTONUP:
                self.painting, stroke, self.stroke, self.stale = None, self.stroke, [], True
                return stroke or None
            return
        if event == cv.EVENT_LBUTTONDOWN and big and self.mode == "paint" and name != "table" and name in self.matrices:
            self.painting, self.stroke = name, [self.spot(name, spot)]
            return
        if event == cv.EVENT_MOUSEWHEEL and name == "table":
            self.zoom = float(np.clip(self.zoom * (1.1 if flags > 0 else 1 / 1.1), .5, 4))
            self.stale = True
        elif event == cv.EVENT_LBUTTONDOWN and name == "table":
            self.drag, self.moved = (x, y), False
        elif event == cv.EVENT_LBUTTONDOWN and name and not big:
            self.enlarge(name)
        elif event == cv.EVENT_LBUTTONDOWN and name in self.matrices:
            return self.spot(name, spot)
        elif event == cv.EVENT_MOUSEMOVE and self.drag:
            if self.moved or np.hypot(x - self.drag[0], y - self.drag[1]) > 4:
                self.yaw += (x - self.drag[0]) * -.008
                self.pitch = float(np.clip(self.pitch - (y - self.drag[1]) * .006, 0, 1.2))
                self.drag, self.moved, self.turned, self.spin, self.stale = (x, y), True, True, False, True
        elif event == cv.EVENT_LBUTTONUP and self.drag:
            self.drag = None
            # A press without a drag is a normal click.
            if not self.moved and name == "table":
                if big and name in self.matrices:
                    return self.spot(name, spot)
                self.enlarge(name)

    def spot(self, name, at):
        return cv.perspectiveTransform(np.float32([[at]]), np.linalg.inv(self.matrices[name]))[0, 0]
