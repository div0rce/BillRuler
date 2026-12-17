"""The guided demo (key G) and the guided photo capture for COLMAP (key M).

Every step says what to do and has a test that looks at the app, so a step is only ticked
off when it really happened. DEMO.md has the same steps with what to say.
"""
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from table import pose

# (key to press or None, what to do, smaller explanation, view to start in, test that it happened)
STEPS = [
    (None, "Lay a bill or a card flat on the table", "It is the ruler, because its size is always the same", "camera",
     lambda g: g.now.side and g.now.flat),
    (None, "Click both ends of an object", "Choose something flat, like a key or a pen", "camera",
     lambda g: len(g.now.clicks) == 2 and g.now.lost is None),
    (None, "Move the phone around slowly", "The line stays on the object, and so does its length", "camera",
     lambda g: g.travel > 150),
    ("l", "Press L, then click 3 points", "The lines connect. Click the first point again to close the shape", "camera",
     lambda g: len(g.now.path) > 2),
    ("o", "Press O, then click a box", "MobileSAM finds it, Depth Anything 3 gives its height", "camera",
     lambda g: g.now.mode == "object" and g.now.thing is not None),
    ("p", "Press P, then paint over an object", "Hold the mouse button and brush. It works out what you meant", "camera",
     lambda g: g.now.mode == "paint" and g.now.thing is not None),
    ("2", "Press 2 for the view from above", "The same photo, seen through another matrix", None,
     lambda g: g.screen.order[0] == "overhead"),
    ("3", "Press 3 for 3D, then drag to turn it", "The blue shape is the phone, at its real place", None,
     lambda g: g.screen.order[0] == "table" and g.turned),
    (None, "Move the ruler to another spot", "Your lines stay, because the table is remembered", "camera",
     lambda g: g.moved and g.now.flat),
    ("c", "Press C to use the other ruler", "Needs a bill and a card on the table. Only one? Click Skip", "camera",
     lambda g: g.now.side and (g.now.side == "card") != (g.first == "card") and g.now.flat),
    ("m", "Press M, then move the phone around", "It takes 8 photos by itself and compares the 3D methods", "camera",
     lambda g: g.photos_done),
]


class Guide:
    def __init__(self, screen, live=None):
        self.screen, self.live = screen, live
        self.step = None  # None while the demo is off
        self.done = None  # when the current step was finished
        self.now = None
        self.begin(None)

    def begin(self, step):
        """Start a step from a clean state, so nothing left over from the last one can block it."""
        self.step, self.done, self.travel, self.last = step, None, 0, None
        self.photos_done = self.moved = False
        self.first = None  # the ruler at the start of the step
        self.trouble = None  # since when something is in the way
        if step is None or step == len(STEPS):
            return
        key, _, _, view, _ = STEPS[step]
        self.screen.help = False
        if view and self.screen.order[0] != view:
            self.screen.enlarge(view)
        if step and self.live:
            if self.live.mode != "line" and key not in ("2", "3"):  # so the key of this step turns its mode on
                self.live.ask(self.live.use, "line")
            if self.now and not self.now.side:
                self.live.ask(self.live.any_ruler)  # the other ruler was not there, so take any

    def toggle(self):
        self.begin(0 if self.step is None else None)

    def move(self, by):
        """Skip a step or go back one."""
        if self.step is not None:
            self.begin(int(np.clip(self.step + by, 0, len(STEPS))))

    def watch(self, now):
        """Look at the newest result and go on when the step was done."""
        self.now = now
        if self.step is None or self.step == len(STEPS):
            return
        if self.done:
            if time.time() - self.done > 1.5:  # leave the tick up for a moment
                self.begin(self.step + 1)
            return
        self.moved |= now.moving
        self.first = self.first or now.side
        self.turned = self.screen.drag is not None and self.screen.moved  # turning the 3D view right now
        if now.eye is not None:
            self.last = now.eye if self.last is None else self.last
            step = np.linalg.norm(now.eye - self.last)
            if step > 5:
                self.travel += min(40, step)
                self.last = now.eye
        if STEPS[self.step][4](self):
            self.done = time.time()
        # Something in the way has to last a second before we mention it.
        self.trouble = (self.trouble or time.time()) if self.problem() else None

    def problem(self):
        """Why the step cannot be finished right now, in words, or None."""
        now, key = self.now, STEPS[self.step][0]
        if key == "m":
            return None
        if not now.result:
            return "No bill or card in view. Lay one flat, fully in the picture"
        if key == "c" and not now.side:
            return "The other ruler is not in view. Lay it down or click Skip"
        if self.step == 2 and (len(now.clicks) < 2 or now.lost is not None):
            return "The line is gone. Click both ends again"
        if self.step == 0 and now.side and not now.flat:
            return "Found it. Let go and keep it still for a second"

    def note(self):
        """What to show: (title, smaller line, part finished, ticked off, buttons...), or None."""
        if self.step is None:
            return
        if self.step == len(STEPS):
            return "That is the whole demo", "Everything keeps working. Click Close to hide this", 1, True, "Back", "Close"
        _, title, more, _, _ = STEPS[self.step]
        if self.trouble and time.time() - self.trouble > 1:
            more = "! " + (self.problem() or more)
        return f"{self.step + 1} of {len(STEPS)}.  {title}", more, (self.step + bool(self.done)) / len(STEPS), bool(self.done), "Back", "Skip"


class Capture:
    """Takes photos by itself whenever the phone has moved to a new place."""
    COUNT = 8

    def __init__(self):
        self.folder = Path(__file__).with_name("captures") / time.strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True)
        self.places, self.sharpest = [], 0

    def look(self, raw, photo, result):
        """Keep this frame if it is sharp and from a new place. True when there are enough."""
        if not result:
            return False
        R, t, _ = pose(photo.shape, result[0])
        eye = -R.T @ t
        sharp = cv.Laplacian(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), cv.CV_32F).var()
        self.sharpest = max(sharp, self.sharpest * .98)  # compare with the last second or so
        far = min((np.linalg.norm(eye - place) for place in self.places), default=np.inf)
        if far > .13 * np.linalg.norm(t) and sharp > .8 * self.sharpest:
            cv.imwrite(str(self.folder / f"{self.folder.name}_{len(self.places):02}.jpg"), raw)
            self.places.append(eye)
        return len(self.places) >= self.COUNT

    def note(self):
        n = len(self.places)
        return f"Photo {n} of {self.COUNT}", "Move the phone slowly around the table. It takes the photos by itself", n / self.COUNT, False
