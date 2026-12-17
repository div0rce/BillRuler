"""Run the live app on drawn video where every answer is known. Each test is a bug we once had.

    python check_live.py            all tests
    python check_live.py lift       only the tests with "lift" in their name
"""
import os
import re
import random
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

import guide
import recon
import relief
import live as live_module
import screen as screen_module
from card import CARD, card_plane
from finder import find
from live import Live
from screen import Screen
from tracker import bill_plane, size

recon.da3 = lambda photos, longest: Block()  # the network itself is tested in check3d.py
rng = np.random.default_rng(472)
W, H = 800, 600
K = np.array([[960., 0, W/2], [0, 960, H/2], [0, 0, 1]])
DESK = 700, 560  # mm


class Block:
    """Stands in for Depth Anything 3: everything below pixel row 420 is a flat block."""
    high = 60.

    def align(self, H, ruler):
        return self

    def mm(self, pixels):
        return np.c_[pixels, np.where(pixels[:, 1] > 420, self.high, 0)]


class Clock:
    """A clock that moves 1/30 s per frame, so a slow computer gives the same result."""
    now = 1000.

    def time(self):
        return Clock.now

    def __getattr__(self, name):
        return getattr(time, name)


for module in (live_module, screen_module, guide, sys.modules["table"]):
    module.time = Clock()


def draw_desk():
    """Two pixels per mm: wood grain with some flat clutter around the middle."""
    w, h = 2 * DESK[0], 2 * DESK[1]
    grain = cv.resize(rng.uniform(-14, 14, (h // 6, w // 90)).astype("f"), (w, h), interpolation=cv.INTER_CUBIC)
    desk = np.clip(np.float32([80, 120, 165]) + grain[:, :, None], 0, 255)
    for _ in range(90):
        x, y = rng.integers(0, w), rng.integers(0, h)
        if abs(x - w/2) < 330 and abs(y - h/2) < 230:
            continue
        box = cv.boxPoints(((float(x), float(y)), (float(rng.integers(20, 90)), float(rng.integers(8, 40))), float(rng.integers(180))))
        cv.fillConvexPoly(desk, np.int32(box), rng.uniform(20, 230, 3).tolist(), cv.LINE_AA)
    return np.uint8(desk)


desk = draw_desk()
prints = {name: cv.imread(name + ".jpg") for name in ("dollar", "dollar_back", "hundred", "hundred_back")}


def phone(tilt=40, turn=0, away=420, x=0, y=0):
    """Rotation and shift of a phone that looks at the middle of the desk."""
    R = cv.Rodrigues(np.radians([-tilt, 0., 0]))[0] @ cv.Rodrigues(np.radians([0., 0, turn]))[0]
    return R, np.array([x, y, away], float)


def see(eye, points):
    """3D mm on the desk -> pixels."""
    R, t = eye
    p = (np.float64(points) @ R.T + t) @ K.T
    return np.float32(p[:, :2] / p[:, 2:])


def lay(photo, eye, image, corners):
    """Draw a flat picture with its four corners at these 3D places."""
    h, w = image.shape[:2]
    M = cv.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), see(eye, corners))
    small = cv.GaussianBlur(image, (0, 0), max(.1, w / 700))
    warped = cv.warpPerspective(small, M, (W, H), flags=cv.INTER_AREA)
    mask = cv.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv.INTER_AREA)[:, :, None] / 255
    return np.uint8(photo * (1 - mask) + warped * mask)


def flat(plane, x, y, turn=0, height=0, tilt=0):
    """Corners of a flat thing with its middle at x, y, in mm. Up is negative z."""
    middle = np.c_[plane - plane.mean(0), np.zeros(4)]
    R = cv.Rodrigues(np.radians([0., 0, turn]))[0] @ cv.Rodrigues(np.radians([tilt, 0., 0]))[0]
    return middle @ R.T + [x, y, -height]


BLUE = np.full((60, 240, 3), (190, 90, 30), np.uint8)  # a blue bar, 80 x 20 mm
BAR = np.float32([[0, 0], [80, 0], [80, 20], [0, 20]])


CARD_FACE = np.full((270, 428, 3), 215, np.uint8)
cv.putText(CARD_FACE, "ECE 472", (90, 150), 0, 2, (60, 60, 60), 5, cv.LINE_AA)


def scene(eye, bill=(0, 0, 0, 0, 0), side="hundred", bar=(0, 75, 0), card=None, light=1.):
    photo = np.full((H, W, 3), 90, np.uint8)
    w, h = DESK
    photo = lay(photo, eye, desk, np.array([[-w/2, -h/2, 0], [w/2, -h/2, 0], [w/2, h/2, 0], [-w/2, h/2, 0]]))
    if bar:
        photo = lay(photo, eye, BLUE, flat(BAR, *bar))
    if card:
        photo = lay(photo, eye, CARD_FACE, flat(card_plane, *card))
    if bill:
        photo = lay(photo, eye, prints[side], flat(bill_plane, *bill))
    return np.uint8(np.clip(photo * light + rng.normal(0, 3, photo.shape), 0, 255))


def feed(live, photo):
    """One frame, with the background search finished, as if the computer were fast."""
    Clock.now += 1 / 30
    live.step(photo)
    live.finder.wait()
    return live.now


def start(**what):
    """A live view that has seen a still table for three seconds."""
    live = Live()
    live.camera = "drawn"
    for _ in range(90):
        feed(live, scene(phone(), **what))
    assert live.now.result is not None, "no ruler found"
    return live


def outline(now):
    """The drawn outline in pixels."""
    return cv.perspectiveTransform(now.outline[None], np.linalg.inv(now.result[0]))[0]


def click_bar(live, eye, bar=(0, 75, 0)):
    """Click both ends of the blue bar."""
    ends = see(eye, flat(BAR, *bar))
    ends = np.float32([ends[[0, 3]].mean(0), ends[[1, 2]].mean(0)])
    for spot in cv.perspectiveTransform(ends[None], live.now.result[0])[0]:
        live.click(spot)


def bar_error(now, eye, bar):
    """How far the line is from the bar's real ends, in pixels. Infinite when it is hidden."""
    if now.lost is not None or len(now.clicks) < 2:
        return np.inf
    ends = see(eye, flat(BAR, *bar))
    ends = np.float32([ends[[0, 3]].mean(0), ends[[1, 2]].mean(0)])
    line = cv.perspectiveTransform(np.float32([now.clicks]), np.linalg.inv(now.result[0]))[0]
    return min(np.abs(line - ends).max(), np.abs(line[::-1] - ends).max())


def test_still_bright_and_dark():
    """A still bill must not jitter, also when the light gets dark or changes."""
    for light in (1., .4):
        live, last, worst = start(light=light), None, 0
        for i in range(90):
            now = feed(live, scene(phone(), light=light * (1 + .1 * np.sin(i))))
            worst = max(worst, np.abs(outline(now) - last).max() if last is not None else 0)
            last = outline(now)
        miss = np.abs(last - see(phone(), flat(bill_plane, 0, 0))).max()
        print(f"  light {light}: biggest jump {worst:.2f} px, corners off by {miss:.2f} px")
        assert worst < 2 and miss < 3


def test_fresh_starts():
    """The first answer must be right, for all four sides at any angle."""
    missed = 0
    for i in range(60):
        side = list(prints)[i % 4]
        eye, bill = phone(rng.uniform(0, 50), rng.uniform(-30, 30), rng.uniform(330, 520)), (*rng.uniform(-40, 40, 2), rng.uniform(0, 360), 0, 0)
        got = find(scene(eye, bill, side, None, light=rng.uniform(.5, 1.1)))
        if not got:
            missed += 1
            continue
        assert got[3] == side, (got[3], side)
        assert np.abs(got[1] - see(eye, flat(bill_plane, *bill))).max() < 5, "locked on wrong"
    print(f"  60 starts: 0 wrong, {missed} not found at first sight")
    assert missed < 6


def test_phone_moves():
    """Outline, line and length must hold while the phone moves."""
    live = start()
    click_bar(live, phone())
    worst = long = 0
    for i in range(120):
        eye = phone(40 + 10 * np.sin(i/20), 15 * np.sin(i/25), 420 + 60 * np.sin(i/30), 40 * np.sin(i/18), 25 * np.sin(i/14))
        now = feed(live, scene(eye))
        worst = max(worst, np.abs(outline(now) - see(eye, flat(bill_plane, 0, 0))).max())
        assert now.lost is None, "line lost"
        long = max(long, abs(np.linalg.norm(now.clicks[1] - now.clicks[0]) - 80))
    print(f"  outline off by at most {worst:.1f} px, the 80 mm bar by at most {long:.1f} mm")
    assert worst < 8 and long < 3


def test_phone_moves_over_a_plain_table():
    """Few spots on the table must not look like a bill that moves. The charts showed this bug."""
    live = start()
    click_bar(live, phone())
    worst = 0
    for i in range(200):
        eye = phone(40 + 9 * np.sin(i/20), 0, 420, 0, 10 * np.sin(i/15))
        now = feed(live, scene(eye, card=(-60, -95, 10)))
        worst = max(worst, np.abs(outline(now) - see(eye, flat(bill_plane, 0, 0))).max())
        assert not now.moving, f"frame {i}: the bill never moved"
    print(f"  never called moving, outline off by at most {worst:.1f} px")
    assert worst < 8


def test_hand_covers_a_corner():
    """A covered corner must stay where it was."""
    live, worst = start(), 0
    corner = see(phone(), flat(bill_plane, 0, 0))[2]
    for i in range(60):
        photo = scene(phone())
        cv.circle(photo, np.int32(corner + [max(0, 150 - 6 * i), 20]), 62, (120, 150, 205), -1, cv.LINE_AA)
        worst = max(worst, np.abs(outline(feed(live, photo)) - see(phone(), flat(bill_plane, 0, 0))).max())
    print(f"  worst corner {worst:.1f} px off")
    assert worst < 8


def test_lift_and_move_the_bill():
    """A bill in a hand must not take the table with it, and must be trusted soon after it lies still."""
    live = start()
    click_bar(live, phone())
    worst = 0
    ups = [*np.linspace(0, 80, 25), *np.linspace(80, 0, 25), *[0] * 45]
    for i, height in enumerate(ups):
        away = min(i, 50)
        now = feed(live, scene(phone(), (-away, -.8 * away, away / 2, height, height / 10)))
        if height > 15:
            assert now.moving, "did not notice that the bill is moving"
        if now.lost is None:
            worst = max(worst, abs(np.linalg.norm(now.clicks[1] - now.clicks[0]) - 80))
    miss = bar_error(now, phone(), (0, 75, 0))
    print(f"  the 80 mm bar was off by at most {worst:.1f} mm, and the line by {miss:.1f} px at the end")
    assert now.flat and not now.moving, "stuck"
    assert worst < 3 and miss < 4


def test_never_stuck():
    """The bug from the first demo: a card flat on the table that claimed to float above it."""
    live = start()
    for i in range(240):  # the phone and the bill both wander
        eye = phone(40 + 12 * np.sin(i/13), 20 * np.sin(i/17), 420 + 80 * np.sin(i/11), 30 * np.sin(i/9))
        feed(live, scene(eye, (40 * np.sin(i/23), 20 * np.sin(i/19), 20 * np.sin(i/29), max(0, 60 * np.sin(i/15)), 0)))
    for _ in range(50):
        now = feed(live, scene(phone(), (20, -10, 8, 0, 0)))
    miss = np.abs(outline(now) - see(phone(), flat(bill_plane, 20, -10, 8))).max()
    table = np.abs(cv.perspectiveTransform(see(phone(), flat(bill_plane, 20, -10, 8))[None], now.result[0])[0] - bill_plane).max()
    print(f"  after 8 wild seconds: outline off by {miss:.1f} px, table off by {table:.1f} mm")
    assert now.flat and miss < 4 and table < 2


def test_bill_first_seen_in_a_hand():
    """If the bill starts in the air, laying it down must still give the right table."""
    live = Live()
    live.camera = "drawn"
    for i in range(90):
        feed(live, scene(phone(), (8 * np.sin(i/5), 6 * np.sin(i/7), 4 * np.sin(i/9), 90, 12)))
    for _ in range(120):
        now = feed(live, scene(phone()))
    H_true = np.linalg.inv(cv.getPerspectiveTransform(bill_plane, see(phone(), flat(bill_plane, 0, 0))))
    ends = see(phone(), flat(BAR, 0, 75, 0))[None]
    got, true = (cv.perspectiveTransform(ends, M)[0] for M in (now.result[0], H_true))
    error = abs(np.linalg.norm(got[1] - got[0]) - np.linalg.norm(true[1] - true[0]))
    print(f"  off by {error:.2f} mm after laying it down")
    assert not now.moving and error < 2


def test_3d_view_is_3d():
    """The 3D view must show real heights, and must match the photo when seen from the phone."""
    Block.high = 60.
    live, size = start(), (W, H)
    now = live.now
    shape = relief.build(now.photo, now.result, 0)
    R, t, lens = live_module.pose(now.photo.shape, now.result[0])
    place = screen_module.project(lens @ np.c_[R, t], shape.points)
    block = place[:, 1] > 430
    assert np.abs(shape.points[block, 2] + 60).max() < 1, "the block is not 60 mm high"
    seen = relief.paint(np.zeros_like(now.photo), shape, now.photo, now.result, lens, R, t)
    inside = np.s_[150:400, 250:550]
    off = cv.absdiff(seen[inside], now.photo[inside]).mean()
    print(f"  60 mm block is {-shape.points[block, 2].mean():.1f} mm high, and differs from the photo by {off:.1f} of 255")
    assert off < 6
    screen = Screen()
    screen.enlarge("table")
    for _ in range(5):
        screen.draw(feed(live, scene(phone())))
        screen.relief.thread.join()
    assert screen.relief.shape, "the window shows a flat 3D view"


def test_click_an_object():
    """One click must give the size of a whole object, and nothing on the bare table."""
    Block.high = 0.
    live = start()
    live.use("object")
    live.click(cv.perspectiveTransform(see(phone(), [[0, 75, 0]])[None], live.now.result[0])[0, 0])
    live.sizer.join()
    live.obey()
    bar = feed(live, scene(phone())).thing
    print(f"  the 80 x 20 mm bar reads {bar.length:.1f} x {bar.width:.1f} mm")
    assert abs(bar.length - 80) < 2 and abs(bar.width - 20) < 2


def stroke(live, eye, points):
    """Paint along these places on the table."""
    ends = see(eye, np.float32([[x, y, 0] for x, y in points]))
    along = np.concatenate([np.linspace(a, b, 12) for a, b in zip(ends, ends[1:])])
    live.paint(list(cv.perspectiveTransform(np.float32([along]), live.now.result[0])[0]))
    if live.sizer:
        live.sizer.join()
    live.obey()


def test_paint_an_object():
    """A sloppy stroke over the bar must select the bar."""
    Block.high = 0.
    live = start()
    live.use("paint")
    stroke(live, phone(), [(-30, 72), (0, 79), (30, 73)])
    bar = feed(live, scene(phone())).thing
    assert bar, live.hint
    print(f"  the 80 x 20 mm bar reads {bar.length:.1f} x {bar.width:.1f} mm")
    assert abs(bar.length - 80) < 2 and abs(bar.width - 20) < 2


def test_connected_lines():
    """Lines must add up, close, give the area, and stay when the ruler is moved."""
    live, square = start(), [(-40, 65), (40, 65), (40, 85), (-40, 85)]
    live.use("lines")
    at = lambda eye: list(cv.perspectiveTransform(see(eye, np.float32([[x, y, 0] for x, y in square]))[None], live.now.result[0])[0])
    for spot in [*at(phone()), at(phone())[0]]:
        live.click(spot)
    around = lambda: np.linalg.norm(np.diff(np.float32(live.path), axis=0), axis=1).sum()
    first, area = around(), cv.contourArea(np.float32(live.path))
    for i in range(120):
        spot = min(40, i)
        now = feed(live, scene(phone(), (spot, -spot / 2, 0, 0, 0)))
    pixels = cv.perspectiveTransform(np.float32([now.path]), np.linalg.inv(now.result[0]))[0]
    slip = np.abs(pixels[:4] - see(phone(), np.float32([[x, y, 0] for x, y in square]))).max()
    print(f"  around the bar {first:.1f} mm (true 200), {area:.0f} mm2 (true 1600), {slip:.1f} px off after moving the ruler")
    assert abs(first - 200) < 3 and abs(area - 1600) < 50 and abs(around() - 200) < 3 and slip < 5
    assert now.path[0] is now.path[-1], "the shape opened"
    live.undo()
    assert len(live.path) == 4


def test_card_outline_repairs_itself():
    """After a finger hid one side, the outline must grow back to the whole card."""
    from card import follow_card
    photo, worst = scene(phone(), None, card=(0, 0, 10)), 0
    truth = see(phone(), flat(card_plane, 0, 0, 10))
    for side in range(4):
        for cut in (.1, .2):
            where = truth.copy()
            where[side] += cut * (truth[side - 1] - truth[side])
            where[(side + 1) % 4] += cut * (truth[(side + 2) % 4] - truth[(side + 1) % 4])
            for _ in range(3):
                _, where = follow_card(photo, photo, where, None)
            worst = max(worst, np.abs(where - truth).max())
    print(f"  worst corner {worst:.1f} px off after losing 10% or 20% of any side")
    assert worst < 3


def test_object_taken_and_put_back():
    """The line must wait while its object is gone, and return within a second."""
    live = start()
    click_bar(live, phone())
    for _ in range(45):
        now = feed(live, scene(phone(), bar=None))
    assert now.lost is not None, "the line stayed on an empty table"
    back, frames = (30, 85, 25), 0
    while bar_error(now, phone(), back) > 6:
        now = feed(live, scene(phone(), bar=back))
        frames += 1
        assert frames < 30, "the line did not come back within a second"
    print(f"  the line came back after {frames} frames")


def test_card():
    """The card must be found, stay still and measure right."""
    live = start(card=(-60, -95, 10))
    live.switch()
    for _ in range(40):
        now = feed(live, scene(phone(), card=(-60, -95, 10)))
    assert now.side == "card"
    truth = see(phone(), flat(card_plane, -60, -95, 10))
    miss = min(np.abs(np.roll(outline(now), 2 * k, axis=0) - truth).max() for k in (0, 1))
    live.switch()
    for _ in range(40):
        now = feed(live, scene(phone(), card=(-60, -95, 10)))
    print(f"  card corners off by {miss:.1f} px, and back to the {now.side}")
    assert miss < 3 and now.side == "hundred"


def test_hand_moves_over_the_card():
    """A textured hand that wanders over the card must not drag its outline along."""
    card, live, worst = (0, 0, 10), Live(), 0
    live.camera, live.want = "drawn", "card"
    truth, hidden = see(phone(), flat(card_plane, *card)), 0
    for _ in range(90):
        feed(live, scene(phone(), None, card=card))
    assert live.now.side == "card", "card not found"
    skin = np.uint8(np.clip(np.float32([120, 150, 205]) + cv.resize(rng.uniform(-40, 40, (30, 30)).astype("f"), (260, 260))[:, :, None], 0, 255))
    for i in range(150):
        photo = scene(phone(), None, card=card)
        x, y = np.int32(truth.mean(0) + [130 * np.cos(i/14), 90 * np.sin(i/9)])
        shape = cv.ellipse(np.zeros((H, W), np.uint8), (int(x), int(y)), (62, 38), i, 0, 360, 255, -1)
        shape[-1] = 0
        hand = cv.warpAffine(skin, np.float32([[1, 0, x - 130], [0, 1, y - 130]]), (W, H))
        photo[shape > 0] = hand[shape > 0]
        now = feed(live, photo)
        if now.outline is None:
            hidden += 1
            continue
        worst = max(worst, min(np.abs(np.roll(outline(now), 2 * k, axis=0) - truth).max() for k in (0, 1)))
    print(f"  worst corner {worst:.1f} px off, outline hidden in {hidden} of 150 frames")
    assert worst < 6 and hidden == 0


def test_camera_trouble():
    """Black pictures, a new picture size and a bill that leaves must not stop the app."""
    live = start()
    for photo in [np.zeros((H, W, 3), np.uint8)] * 20 + [scene(phone())[75:525]] * 20 + [scene(phone(), None)] * 20 + [scene(phone())] * 40:
        now = feed(live, photo)
    assert now.side == "hundred"


def play(live, screen, key):
    """What run() does with a key."""
    if key == "c":
        live.switch()
    if key in "olp":
        live.use({"o": "object", "l": "lines", "p": "paint"}[key])
    if key == "r":
        live.reset()
    if key == "m":
        live.photograph()
    if key == " ":
        live.pause()
    if key in "123":
        screen.enlarge(("camera", "overhead", "table")[int(key) - 1])
    if key == "s":
        screen.spin = not screen.spin
    if key == "d":
        screen.data = not screen.data
        screen.stale = True
    if key == "h":
        screen.help = not screen.help


def test_random_keys_and_mouse():
    """Mash everything for 400 frames. Nothing may crash."""
    random.seed(1)
    live, screen, show = start(card=(-60, -95, 10)), Screen(), None
    show = guide.Guide(screen, live)
    show.toggle()
    captures = []
    for i in range(400):
        height = max(0, 60 * np.sin(i / 25))
        now = feed(live, scene(phone(40, 10 * np.sin(i/20)), (0, 0, 0, height, 0) if i % 90 < 75 else None, card=(-60, -95, 10)))
        show.watch(now)
        screen.draw(now, now.note or show.note())
        if live.capture and live.capture.folder not in captures:
            captures.append(live.capture.folder)
        if random.random() < .2:
            play(live, screen, random.choice("c o l p r m 1 2 3 s h d".split() + [" "]))
        if random.random() < .1:
            show.move(random.choice((-1, 1)))
        if random.random() < .4:
            x, y = random.randrange(screen.canvas.shape[1]), random.randrange(screen.canvas.shape[0])
            for event in random.choice(((cv.EVENT_LBUTTONDOWN, cv.EVENT_LBUTTONUP), (cv.EVENT_MOUSEWHEEL,),
                                        (cv.EVENT_LBUTTONDOWN, cv.EVENT_MOUSEMOVE, cv.EVENT_LBUTTONUP))):
                spot = screen.mouse(event, x, y, random.choice((-1, 1)))
                if isinstance(spot, str):
                    show.move(1) if spot == "Skip" else show.move(-1) if spot == "Back" else show.toggle() if spot == "Close" else live.use(spot)
                elif isinstance(spot, list):
                    live.paint(spot)
                elif spot is not None:
                    live.click(spot)
                x = min(x + 30, screen.canvas.shape[1] - 1)
    for folder in captures:
        for file in folder.iterdir():
            file.unlink()
        folder.rmdir()


def test_charts():
    """The numbers in the charts must be the true ones, and drawing them must be quick."""
    import charts
    live, screen, times = start(), Screen(), []
    screen.relief.working = False
    click_bar(live, phone())
    off = 0
    for i in range(90):
        tilt = 40 + 12 * np.sin(i / 20)
        now = feed(live, scene(phone(tilt)))
        off = max(off, abs(charts.tilt_now(now) - tilt))
        begin = time.perf_counter()
        row = screen.charts.draw(1202, now)
        times.append(time.perf_counter() - begin)
    assert row.shape == (charts.HIGH, 1202, 3)
    print(f"  tilt off by at most {off:.1f} degrees, {1000 * np.median(times):.1f} ms to draw")
    assert off < 3 and np.median(times) < .012


def test_guided_demo(card=False):
    """Do what DEMO.md says, step by step, and see every step being ticked off."""
    script = re.findall(r"^\| (\d+) \| (.+?) \|", Path("DEMO.md").read_text(), re.M)
    assert len(script) == len(guide.STEPS), "DEMO.md and guide.py have different steps"
    for (number, do), (key, title, *_) in zip(script, guide.STEPS):
        keys = re.findall(r"\*\*(.)\*\*", do)
        assert [k.lower() for k in keys] == ([key] if key else []), f"step {number}: wrong key in DEMO.md"
        words = do.replace("*", "").split(",")[0]
        assert title.startswith(words) or words.startswith(title.split(" for ")[0].split(",")[0]) or key, (do, title)
    live, screen = Live(), Screen()
    live.camera = "drawn"
    if card:
        live.switch()
    show = guide.Guide(screen, live)
    show.toggle()
    sway = spot = 0
    for i, (key, title, *_) in enumerate(guide.STEPS):
        assert show.step == i
        for frame in range(400):
            if "another spot" in title:
                spot = min(60, 2 * frame)
            if "Move" in title or "move" in title:
                sway += 1
            if title.startswith("Click") and frame == 5:
                click_bar(live, eye)
            if key and frame == 5:
                play(live, screen, key)
            if key == "l" and frame in (8, 10, 12):
                live.click(cv.perspectiveTransform(see(eye, [[frame * 10 - 100, 75, 0]])[None], live.now.result[0])[0, 0])
            if key == "p" and frame == 10:
                stroke(live, eye, [(-30, 72), (30, 78)])
            if key == "o" and frame == 10:
                live.click(cv.perspectiveTransform(see(eye, [[0, 75, 0]])[None], live.now.result[0])[0, 0])
                live.sizer.join()
                live.obey()
            if key == "3" and frame == 20:
                for event, x in ((cv.EVENT_LBUTTONDOWN, 300), (cv.EVENT_MOUSEMOVE, 340), (cv.EVENT_LBUTTONUP, 340)):
                    screen.mouse(event, x, 300, 0)
                    show.watch(now)
            eye = phone(40 + 8 * np.sin(sway/40), 35 * np.sin(sway/45), 420, 30 * np.sin(sway/30))
            now = feed(live, scene(eye, (0, 0, 0, 0, 0) if card else (spot, -spot / 2, 0, 0, 0), card=(-60 - spot * card, -95, 10)))
            show.watch(now)
            screen.draw(now, now.note or show.note())
            if live.album:
                files = sorted(live.album.iterdir())
                assert len(files) == guide.Capture.COUNT
                for file in files:
                    file.unlink()
                live.album.rmdir()
                live.album, show.photos_done = None, True
            if show.step != i:
                break
        assert show.step == i + 1, f"step {i + 1} was never ticked off: {title}"
        print(f"  step {i + 1} done after {frame / 30:.1f} s: {title}")


def test_guided_demo_with_the_card():
    test_guided_demo(card=True)


def test_vggt_from_colab():
    """Clicking VGGT must open Colab, then load the file as soon as it is in Downloads."""
    import tempfile
    import compare
    opened, photo = [], scene(phone(0))
    compare.webbrowser.open, compare.subprocess.run = opened.append, opened.append
    with tempfile.TemporaryDirectory() as folder:
        compare.DOWNLOADS = Path(folder)
        view = compare.View([photo])
        view.start([photo], find(photo))
        view.path, view.name = Path(folder) / "photos.npz", "00.jpg"
        row = list(compare.METHODS).index("VGGT")
        view.mouse(cv.EVENT_LBUTTONDOWN, compare.PANEL[0] + 60, view.top + compare.ROW * row + 5, 0)
        assert opened[0] == compare.COLAB
        (Path(folder) / "00.jpg").touch()
        os.utime(Path(folder) / "00.jpg", (1e9, 1e9))
        np.savez(Path(folder) / "vggt.npz", names=["other.jpg"], depth=np.ones((1, 392, 518)), K=np.eye(3)[None])
        view.fetch()
        assert "VGGT" not in view.clouds, "loaded a result made from other photos"
        np.savez(Path(folder) / "vggt (1).npz", names=["00.jpg"], depth=np.full((1, 392, 518), 2.), K=np.float32([[[620, 0, 259], [0, 620, 196], [0, 0, 1]]]))
        view.fetch()
        assert "VGGT" in view.clouds and view.path.exists(), view.found["VGGT"]
    print("  opened Colab, then showed the downloaded result")


if __name__ == "__main__":
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and wanted in name:
            print(name[5:].replace("_", " "))
            try:
                test()
            except Exception as problem:
                failed += 1
                print("  FAILED:", repr(problem))
    print(f"{failed} FAILED" if failed else "All live checks passed")
    sys.exit(failed > 0)
