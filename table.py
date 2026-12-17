"""Remember the table itself, so the bill may be lifted off it.

One bill gives one flat surface. While it lies on the table that surface is the table. When a hand
lifts it, the two are different, so we follow spots on the table and keep the table's own matrix.
"""
import time

import cv2 as cv
import numpy as np

FOCAL = 1.2  # focal length of the phone in picture widths, measured from the card


def pose(shape, H):
    """Matrix of a flat surface (pixel -> mm) -> its rotation and shift as seen from the camera."""
    h, w = shape[:2]
    K = np.array([[FOCAL * w, 0, w / 2], [0, FOCAL * w, h / 2], [0, 0, 1]])
    # A flat surface seen by a camera is K [r1 r2 t]. Undo K and the scale to get r1, r2 and t.
    found = np.linalg.inv(K) @ np.linalg.inv(H)
    found /= np.linalg.norm(found[:, :2], axis=0).mean() * np.sign(found[2, 2])
    U, _, Vt = np.linalg.svd(np.c_[found[:, :2], np.cross(found[:, 0], found[:, 1])])
    return U @ Vt, found[:, 2], K


def above(shape, table, bill, plane):
    """The bill's four corners in the table's 3D frame, in mm. z is negative above the table."""
    R, t, _ = pose(shape, table)
    R2, t2, _ = pose(shape, bill)
    return (np.c_[plane, np.zeros(4)] @ R2.T + t2 - t) @ R


class Table:
    def __init__(self):
        self.H = None  # pixel -> mm on the table
        self.spots = np.zeros((0, 2), np.float32)  # spots we follow, in pixels
        self.places = np.zeros((0, 2), np.float32)  # where they are on the table, in mm
        self.lifted = self.resting = False
        self.proven = False  # has the bill lain still for 2 seconds? A hand cannot do that.
        self.corners = None  # where the bill was when we last checked, in mm on the table
        self.since = self.seeded = 0
        self.home = self.side = None
        self.version = 0  # changes whenever the mm start from a new place

    def track(self, before, photo):
        """Follow the spots into the new frame and work out the table's matrix from them."""
        if len(self.spots) < 12:
            self.H = None
            return
        a, b = (cv.cvtColor(frame, cv.COLOR_BGR2GRAY) for frame in (before, photo))
        look = dict(winSize=(21, 21), maxLevel=4)
        moved, ok, _ = cv.calcOpticalFlowPyrLK(a, b, self.spots[:, None], None, **look)
        back, sure, _ = cv.calcOpticalFlowPyrLK(b, a, moved, None, **look)
        # A good spot comes back to where it started.
        ok = (ok & sure).ravel().astype(bool) & (np.linalg.norm(back[:, 0] - self.spots, axis=1) < .7)
        spots, places = moved[ok, 0], self.places[ok]
        self.H = None
        if len(spots) >= 12:
            # RANSAC ignores spots on hands and on tall things, which do not move like the table.
            M, mask = cv.findHomography(places, spots, cv.RANSAC, 2.5)
            if M is not None and mask.sum() >= max(12, .4 * len(spots)):
                self.H = np.linalg.inv(M)
                keep = mask.ravel() > 0
                spots, places = spots[keep], places[keep]
        self.spots, self.places = spots, places

    def seed(self, photo, hide):
        """Pick up to 200 fresh spots, but none on the bill."""
        mask = np.full(photo.shape[:2], 255, np.uint8)
        cv.fillConvexPoly(mask, np.int32(hide), 0)
        mask = cv.erode(mask, np.ones((25, 25)))
        spots = cv.goodFeaturesToTrack(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), 200, .01, 12, mask=mask)
        if spots is not None:
            self.spots = spots[:, 0]
            self.places = cv.perspectiveTransform(spots, self.H)[:, 0]
        self.seeded = time.time()

    def home_pixels(self):
        """Where the ruler would be in this frame if it did not move on the table."""
        if self.H is not None and self.proven and not self.lifted:
            return cv.perspectiveTransform(np.float32(self.home)[None], np.linalg.inv(self.H))[0]

    def update(self, photo, bill, plane):
        """New frame and bill (or None) -> (matrix, home corners in pixels, support, side) or None."""
        now = time.time()
        if bill:
            if self.H is None or bill[3:4] != self.side:
                self.rest(photo, bill, plane)
            else:
                corners = cv.perspectiveTransform(bill[1][None], self.H)[0]
                if not self.lifted:
                    # It lay still until now. Did it leave its place on the table?
                    self.lifted = np.abs(corners - self.home).max() > 8
                if np.abs(corners - self.corners).max() > 3:
                    self.corners, self.since = corners, now
                self.resting = now - self.since > 1
                if self.resting and not self.lifted:
                    self.proven = now - self.since > 2 or self.proven
                if self.lifted and (self.resting or not self.proven):
                    # It stopped moving. Is it flat on the table again, or on top of something?
                    high = above(photo.shape, self.H, bill[0], plane)[:, 2]
                    if np.abs(high).max() < 12 or not self.proven:
                        self.lifted, self.version = False, now
                if not self.lifted:
                    self.rest(photo, bill, plane)
        if self.H is None:
            return
        if now - self.seeded > 1 and (self.lifted or not bill) and len(self.spots) < 60:
            self.seed(photo, bill[1] if bill else np.zeros((3, 2)))
        corners = cv.perspectiveTransform(self.home[None], np.linalg.inv(self.H))[0]
        return self.H, corners, 1., self.side[0] if self.side else "dollar"

    def rest(self, photo, bill, plane):
        """The bill lies on the table, so its matrix is the table's matrix."""
        if self.H is None or bill[3:4] != self.side:
            self.corners, self.since, self.seeded, self.lifted, self.proven = plane, time.time(), 0, False, False
            self.spots, self.version = self.spots[:0], time.time()
        moved = np.inf if self.H is None else np.abs(cv.perspectiveTransform(bill[1][None], self.H)[0] - plane).max()
        self.H, self.home, self.side = bill[0], plane, bill[3:4]
        # Learn the spots again now and then, but never while the bill is on the move.
        # They must stay as they were, or a slow lift would never look like a lift.
        if time.time() - self.seeded > 1 and (moved < 2 or len(self.spots) < 12):
            self.seed(photo, bill[1])
