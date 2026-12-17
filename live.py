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
from table import Table, above, pose
from tracker import Shape, align, bill_plane, carry, extract, stabilize


class Live:
    def __init__(self, camera=None, photo=None):
        self.camera, self.raw = camera, photo
        self.now = None  # what the window shows
        self.problem = None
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
        self.desk, self.next_desk, self.desk_time = None, None, 0
        self.clear()

    def clear(self):
        """Remove the line."""
        self.clicks, self.boxes, self.count = [], [], 0
        self.anchor = self.memory = self.saved = None
        self.lost = False
        self.picking = self.thing = None  # an object being sized, and (box, length, width) of it

    def switch(self):
        """Measure with the card instead of the bill, or the other way around."""
        self.want = "card" if self.side != "card" else "bill"
        self.forget()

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
        if self.picking and self.sizer and self.sizer.is_alive():
            return  # still busy with the last click
        if self.picking:
            self.picking = "Measuring the object..."
            pixel = cv.perspectiveTransform(np.float32([[spot]]), np.linalg.inv(self.result[0]))[0, 0]
            self.sizer = threading.Thread(target=self.size, args=(self.photo, pixel, self.result[0], self.table.version), daemon=True)
            self.sizer.start()
            return
        self.thing = None
        if self.lost or len(self.clicks) == 2:
            self.clear()
        self.clicks = [*self.clicks, spot]
        self.anchor = remember(extract(self.photo), self.result[0], self.clicks, self.photo.shape)
        self.memory = learn(self.photo, self.result[0], self.clicks)

    def pick(self):
        """The next click measures a whole object, or goes back to normal clicks."""
        self.picking = None if self.picking else "Click a flat object"

    def size(self, photo, pixel, H, version):
        """Find the outline of the clicked object. Takes a second, so it runs beside the video."""
        from segment import measure_object  # loaded late, because the network takes a moment to open
        self.ask(self.sized, measure_object(photo, pixel, H), version)

    def sized(self, found, version):
        if not self.picking:
            return  # cancelled while it was busy
        if found and version == self.table.version:
            self.thing, self.picking = found[:3], None
        else:
            self.picking = "No clear object there. Click another"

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
            card, self.where = follow_card(before, photo, self.where, self.table.home_pixels())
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
        lifted = bool(result and bill and self.table.lifted)
        if self.table.version != self.version:
            self.thing, self.version = None, self.table.version  # its place in mm is no longer right
        outline = quad = None
        if result and bill:
            # The outline belongs to the bill's own surface. Draw it through the picture.
            pixels = cv.perspectiveTransform(np.float32([self.edges]), np.linalg.inv(bill[0]))
            outline = cv.perspectiveTransform(pixels, result[0])[0]
            if lifted:
                quad = above(photo.shape, result[0], bill[0], self.edges), pixels[0]
        # Remember how the table looked a moment before the hand came in.
        if result and not lifted and time.time() - self.desk_time > 1:
            self.desk, self.next_desk = self.next_desk or (photo, result), (photo, result)
            self.desk_time = time.time()
        eye = None
        if result:
            R, t, _ = pose(photo.shape, result[0])
            eye = -R.T @ t  # where the phone is, in mm on the table
        self.now = SimpleNamespace(
            photo=photo, result=result, clicks=self.clicks, outline=outline, quad=quad, desk=self.desk,
            lost=self.saved[1][0] if self.lost and self.saved else None, paused=self.paused,
            side=self.side if bill else None, eye=eye,
            flat=bool(result and bill and self.table.proven and not lifted), resting=self.table.resting,
            height=float(-quad[0][:, 2].mean()) if quad else 0,
            version=self.table.version, thing=self.thing, picking=self.picking, note=self.capture.note() if self.capture else None)
