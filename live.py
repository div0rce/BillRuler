"""Follow the ruler, the table and the measured line, in a thread of its own.

Every frame goes through step(). The window only reads self.now, the newest finished result.
"""
import queue
import threading
import time
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from card import card_plane, find_card, follow_card
from edges import PaperCorners
from finder import Search, detect
from lines import follow, objects, reacquire, relocate, remember, smooth_boxes
from recover import learn, recheck
from guide import Capture
from table import Table, pose
from tracker import Shape, align, bill_plane, carry, extract, stabilize


# What a click does, and what to tell the user before the first one.
HINTS = {"line": None, "lines": "Click points. End on the first to close", "object": "Click an object",
         "paint": "Paint over an object"}


class Live:
    def __init__(self, camera=None, photo=None):
        self.camera, self.raw = camera, photo
        self.now = None  # what the window shows
        self.problem = None
        self.beat = time.time()  # when the last frame was done
        self.mode = "line"  # one of HINTS
        self.want = "any"  # which ruler to look for: any, bill or card
        self.photo = None
        self.paused, self.running = False, True
        self.sizer = None
        self.capture = self.album = None  # photos being taken for COLMAP, and the finished folder
        self.todo = queue.Queue()  # clicks and keys, handled between two frames
        self.forget()
        if camera or photo is not None:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def forget(self):
        """Start from nothing."""
        self.finder, self.paper, self.shape, self.table = Search(), PaperCorners(), Shape(), Table()
        self.bill = self.result = None  # the ruler, and the table it lies on
        self.where = self.side = None  # unsmoothed corners, carried along even if one frame is bad
        self.edges = bill_plane
        self.misses, self.checked = 10, 0
        self.version = 0
        self.clear()

    def clear(self):
        """Remove the line."""
        self.clicks, self.boxes, self.count = [], [], 0
        self.anchor = self.memory = self.saved = None
        self.lost = False
        self.path = []  # connected points, in mm on the table
        self.thing = None  # the object that was sized
        self.hint = HINTS[self.mode]

    def switch(self):
        """Measure with the card instead of the bill, or the other way around."""
        self.want = "card" if self.side != "card" else "bill"
        self.forget()

    def any_ruler(self):
        """Accept whichever ruler is there, if the chosen one is not."""
        self.want = "any"

    def pause(self):
        self.paused = not self.paused

    def photograph(self):
        """Start taking photos for COLMAP, or stop."""
        self.capture = None if self.capture else Capture()

    def reset(self):
        """Remove the line and trust that the ruler lies on the table now."""
        self.clear()
        self.table = Table()

    def click(self, spot):
        """Add one end of the line. spot is in mm on the table."""
        if not self.result:
            return
        if self.mode in ("object", "paint"):
            return self.paint([spot])
        if self.mode == "lines":
            return self.connect(spot)
        if self.lost or len(self.clicks) == 2:
            self.clear()
        self.clicks = [*self.clicks, spot]
        self.anchor = remember(extract(self.photo), self.result[0], self.clicks, self.photo.shape)
        self.memory = learn(self.photo, self.result[0], self.clicks)

    def use(self, mode):
        """Choose what a click does. Choosing the same thing again goes back to the simple line."""
        self.mode = "line" if mode == self.mode else mode
        self.path, self.thing, self.hint = [], None, HINTS[self.mode]

    def connect(self, spot):
        """Add a point to the connected lines. A click on the first point closes the shape."""
        closed = len(self.path) > 3 and self.path[0] is self.path[-1]
        if closed:
            self.path = []
        if len(self.path) > 2:
            near = cv.perspectiveTransform(np.float32([[self.path[0], spot]]), np.linalg.inv(self.result[0]))[0]
            if cv.norm(near[0], near[1]) < 14:  # pixels
                spot = self.path[0]
        self.path = [*self.path, spot]

    def undo(self):
        """Take back the last point."""
        self.path = self.path[:-1]

    def paint(self, stroke):
        """Measure the object under these spots. One spot is a click, many are a brush stroke."""
        if not self.result or self.sizer and self.sizer.is_alive():
            return  # still busy with the last one
        self.thing, self.hint = None, "Measuring..."
        # Ten spots spread over the stroke tell the network enough.
        stroke = np.float32(stroke)[np.linspace(0, len(stroke) - 1, min(10, len(stroke))).astype(int)]
        pixels = cv.perspectiveTransform(stroke[None], np.linalg.inv(self.result[0]))[0]
        self.sizer = threading.Thread(target=self.size, args=(self.photo, pixels, self.result, self.table.version), daemon=True)
        self.sizer.start()

    def size(self, photo, pixels, result, version):
        """Find the object and its size. Takes a second or two, so it runs beside the video."""
        try:
            from segment import measure_object  # loaded late, because the network takes a moment to open
            found = measure_object(photo, pixels, result, depth=True)
        except Exception as problem:  # a missing model must not stop the video
            print("Could not measure the object:", problem, flush=True)
            found = None
        self.ask(self.sized, found, version)

    def sized(self, found, version):
        if self.mode not in ("object", "paint"):
            return  # another mode was chosen while it was busy
        if found and version == self.table.version:
            self.thing, self.hint = found, None
        else:
            self.hint = "Not sure what that is. Try again"

    def ask(self, action, *details):
        self.todo.put((action, details))

    def obey(self):
        while not self.todo.empty():
            action, details = self.todo.get()
            action(*details)

    def loop(self):
        try:
            if self.camera is None:
                self.step(self.raw)
            while self.running:
                if self.camera is None or self.paused:
                    if self.todo.empty():
                        time.sleep(.01)
                    else:
                        self.obey()
                        self.publish()
                    continue
                ok, raw = self.camera.read()
                if not ok:
                    raise SystemExit("No camera frames received")
                self.raw = raw
                self.obey()
                self.step(raw)
        except BaseException as problem:
            self.problem = problem  # the window raises it again, so it is never hidden

    def stop(self):
        self.running = False
        self.thread.join(5)
        if self.camera:
            self.camera.release()
        self.finder.wait()

    def step(self, raw):
        """One frame: find the ruler, then the table, then move the line along."""
        scale = min(1, 800 / max(raw.shape[:2]))
        before, old = self.photo, self.result
        self.photo = photo = cv.resize(raw, None, fx=scale, fy=scale, interpolation=cv.INTER_LINEAR)
        if before is not None and before.shape != photo.shape:
            # The camera changed its picture size, so nothing from the last frame fits.
            self.forget()
            before = old = None
        if before is not None:
            self.table.track(before, photo)
        found = self.find_photo(photo) if self.camera is None and before is None else self.find_ruler(before, photo)
        # One bad frame must not move the outline. Wait for 10 before giving up.
        self.misses = 0 if found else self.misses + 1
        if found or self.misses > 10:
            self.bill = stabilize(self.bill, found)
        if found:
            # Draw the paper's own edge for a bill. A card's corners are already exact.
            if self.side == "card":
                self.edges = card_plane
            elif self.shape.whole:
                self.edges = self.paper.update(photo, self.bill)
        plane = card_plane if self.side == "card" else bill_plane
        self.result = self.table.update(photo, self.bill if found else None, plane)
        self.move_line(before, photo, old)
        if self.capture and self.capture.look(raw, photo, self.result):
            self.album, self.capture = self.capture.folder, None
        self.publish()
        self.beat = time.time()

    def find_photo(self, photo):
        """The ruler in a single photo, where there is time to search it all."""
        found = detect(photo)
        if not found or found[2] < .32:
            card = find_card(photo)
            found = card and (*card, 1, "card")
        if found:
            self.side = found[3] if len(found) > 3 else "dollar"
        return found

    def find_ruler(self, before, photo):
        """Follow the ruler from the last frame, and search in the background when needed."""
        found = None
        if self.where is not None and self.side == "card":
            repair = time.time() - self.checked > .2  # 5 times a second is enough
            card, self.where = follow_card(before, photo, self.where, self.table.home_pixels(), repair)
            self.checked = time.time() if repair else self.checked
            found = card and (*card, 1, "card")
        elif self.where is not None:
            self.where = carry(before, photo, self.where, self.side)
            if self.where is not None:
                found = align(photo, self.where, 2, self.side)
                found = found if found and found[2] >= .32 else None
        # A card is the second choice: use it when asked to, or after three searches found no bill.
        if not found and self.misses >= 10 and (self.want == "card" or self.want == "any" and self.finder.empty > 2):
            card = find_card(photo)
            found = card and (*card, 1, "card")
        if not (found and found[3] == "card") and self.want != "card":
            # Search in the background when lost. Double-check while moving and every 2 seconds.
            # If the two disagree, believe the search, unless a corner is covered and it had to guess.
            fresh = self.finder.result(photo)
            if fresh and fresh[2] >= .32 and (not found or fresh[4].min() > .35
                                              and np.abs(fresh[1] - found[1]).max() > 10):
                found, self.shape = fresh, Shape()
            moving = found and self.bill and np.abs(found[1] - self.bill[1]).max() > 4
            if not found or moving or time.time() - self.checked > 2:
                self.finder.start(photo, found)
                self.checked = time.time()
            if found:
                found = self.shape.hold(found)
        if found:
            self.where, self.side = found[1], found[3]
        return found

    def move_line(self, before, photo, old):
        """Carry the clicked line over from the last frame, also when its object moves."""
        if not self.clicks:
            self.boxes = []
            return
        if self.saved is None and old:
            self.saved = before, old, self.boxes
        line = []
        if self.result and self.saved:
            start, start_result, start_boxes = self.saved
            predicted, line = follow(start, photo, start_result, self.result, start_boxes, self.clicks)
            self.boxes = list(smooth_boxes(predicted, objects(photo, self.result)))
            if self.anchor is not None and (not line or self.lost):
                line = relocate(self.anchor, extract(photo), self.result[0]) or line
            if not line:
                line = reacquire(start_boxes, self.boxes, self.clicks)
            # Every third frame is enough, but always check a line that claims to be back.
            self.count += 1
            if self.memory and (self.count % 3 == 0 or self.lost and line):
                line = recheck(self.memory, photo, self.result[0], line)
            for box in predicted:
                center = tuple(box[0].mean(0))
                if not any(cv.pointPolygonTest(other, center, False) >= 0 for other, _, _ in self.boxes):
                    self.boxes.append(box)
        self.lost = not line
        if line:
            self.clicks, self.saved = line, None

    def publish(self):
        """Hand a finished result to the window in one go."""
        photo, result, bill = self.photo, self.result, self.bill
        if self.table.version != self.version:
            self.version, change = self.table.version, self.table.change
            if change is None:
                self.thing, self.path = None, []  # we do not know where they are now
            else:  # the mm start at another place, so bring everything along
                move = lambda points: cv.perspectiveTransform(np.float32([points]), change)[0]
                closed = len(self.path) > 3 and self.path[0] is self.path[-1]
                self.path = list(move(self.path)) if self.path else []
                if closed:
                    self.path[-1] = self.path[0]
                if self.thing:
                    self.thing = SimpleNamespace(**{**vars(self.thing), "box": move(self.thing.box), "outline": move(self.thing.outline)})
        outline = None
        if result and bill:
            # The outline belongs to the bill's own surface. Draw it through the picture.
            pixels = cv.perspectiveTransform(np.float32([self.edges]), np.linalg.inv(bill[0]))
            outline = cv.perspectiveTransform(pixels, result[0])[0]
        eye = None
        if result:
            R, t, _ = pose(photo.shape, result[0])
            eye = -R.T @ t  # where the phone is, in mm on the table
        self.now = SimpleNamespace(
            photo=photo, result=result, clicks=self.clicks, outline=outline, bill=bill,
            lost=self.saved[1][0] if self.lost and self.saved else None, paused=self.paused,
            side=self.side if bill else None, eye=eye,
            moving=self.table.moving, flat=bool(result and bill and self.table.still() > 1),
            version=self.table.version, thing=self.thing, path=self.path, mode=self.mode, hint=self.hint, note=self.capture.note() if self.capture else None)
