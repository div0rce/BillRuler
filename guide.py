"""The guided demo (key G) and the guided photo capture for COLMAP (key M).

Every step says what to do and has a test that looks at the app, so a step is only ticked
off when it really happened. DEMO.md has the same steps with what to say.
"""
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from table import pose

# (key to press or None, what to do, smaller explanation, test that it happened)
STEPS = [
    (None, "Lay a bill or a card flat on the table", "It is the ruler, because its size is always the same",
     lambda g: g.now.side and g.now.flat),
    (None, "Click both ends of an object", "Choose something flat, next to the ruler",
     lambda g: len(g.now.clicks) == 2 and g.now.lost is None),
    ("o", "Press O, then click a flat object", "MobileSAM finds its outline, the ruler gives its size",
     lambda g: g.now.thing is not None),
    (None, "Move the phone around slowly", "The line stays on the object from every angle",
     lambda g: g.travel > 150 and len(g.now.clicks) == 2 and g.now.lost is None),
    ("2", "Press 2 for the view from above", "The same photo, seen through another matrix",
     lambda g: g.screen.order[0] == "overhead"),
    ("3", "Press 3 for 3D, then drag to turn it", "Real heights. The blue shape is the phone, at its real place",
     lambda g: g.screen.order[0] == "table" and g.screen.turned),
    (None, "Move the ruler to another spot", "The line stays, because the table is remembered",
     lambda g: g.moved and g.now.flat),
    ("c", "Press C to switch between bill and card", "Bills are found by their print, cards by their shape",
     lambda g: g.now.side and (g.now.side == "card") != (g.first == "card") and g.now.flat),
    ("c", "Press C again to switch back", "Any bill or card works, front or back",
     lambda g: g.now.side and (g.now.side == "card") != (g.first == "card") and g.now.flat),
    ("m", "Press M, then move the phone around", "It takes 8 photos by itself and compares four methods",
     lambda g: g.photos_done),
]


class Guide:
    def __init__(self, screen):
        self.screen = screen
        self.step = None  # None while the demo is off
        self.done = None  # when the current step was finished
        self.begin(None)

    def begin(self, step):
        self.step, self.done, self.travel, self.last = step, None, 0, None
        self.photos_done = self.moved = False
        self.first = None  # the ruler at the start of the step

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
        self.moved |= now.moving
        self.first = self.first or now.side
        if now.eye is not None:
            if self.last is not None and np.linalg.norm(now.eye - self.last) > 5:
                self.travel += min(40, np.linalg.norm(now.eye - self.last))
                self.last = now.eye
            elif self.last is None:
                self.last = now.eye
        if self.done is None and STEPS[self.step][3](self):
            self.done = time.time()
        if self.done and time.time() - self.done > 1.5:  # leave the tick up for a moment
            self.begin(self.step + 1)

    def note(self):
        """What to show: (title, smaller line, part finished, ticked off), or None."""
        if self.step is None:
            return
        if self.step == len(STEPS):
            return "That is the whole demo", "Press G to close the guide", 1, True
        _, title, more, _ = STEPS[self.step]
        return f"{self.step + 1}.  {title}", more, (self.step + bool(self.done)) / len(STEPS), bool(self.done)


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
