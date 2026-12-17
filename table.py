"""Remember the table itself, so the bill may be covered or moved.

The bill gives the table's matrix while it lies still. While a hand moves it, the bill is not on the
table, so we use the spots we follow on the table instead. When it lies still again, we trust it again.
"""
import time

import cv2 as cv
import numpy as np

SPREAD = .2  # the spots must cover this part of the photo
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


class Table:
    def __init__(self):
        self.H = None  # pixel -> mm on the table
        self.spots = np.zeros((0, 2), np.float32)  # spots we follow, in pixels
        self.places = np.zeros((0, 2), np.float32)  # where they are on the table, in mm
        self.moving = False  # is the ruler being moved over the table right now?
        self.corners = None  # where the ruler was when it last moved, in mm on the table
        self.since = self.seeded = 0  # when it last moved, and when we last picked spots
        self.home = self.side = None
        self.change = None  # takes mm from the old place to the new one, if we know both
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
                keep = mask.ravel() > 0
                spots, places = spots[keep], places[keep]
                # Spots in one small patch say little about the rest of the table, so they must be spread out.
                if cv.contourArea(cv.convexHull(spots)) > SPREAD * photo.shape[0] * photo.shape[1]:
                    self.H = np.linalg.inv(M)
        self.spots, self.places = spots, places

    def seed(self, photo, hide):
        """Pick up to 200 fresh spots, but none on the bill. While it moves, keep the old ones too."""
        if not self.moving:
            self.spots, self.places = self.spots[:0], self.places[:0]
        mask = np.full(photo.shape[:2], 255, np.uint8)
        cv.fillConvexPoly(mask, np.int32(hide), 0)
        mask = cv.erode(mask, np.ones((25, 25)))
        for spot in self.spots:
            cv.circle(mask, np.int32(spot).tolist(), 12, 0, -1)
        spots = cv.goodFeaturesToTrack(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), 200, .002, 12, mask=mask)
        if spots is not None:
            self.spots = np.r_[self.spots, spots[:, 0]]
            self.places = np.r_[self.places, cv.perspectiveTransform(spots, self.H)[:, 0]]
        self.seeded = time.time()

    def still(self):
        """Seconds since the ruler last moved."""
        return 0 if self.moving else time.time() - self.since

    def home_pixels(self):
        """Where the ruler would be in this frame if it did not move on the table."""
        if self.H is not None and self.still() > 1:
            return cv.perspectiveTransform(np.float32(self.home)[None], np.linalg.inv(self.H))[0]

    def update(self, photo, bill, plane):
        """New frame and bill (or None) -> (matrix, home corners in pixels, support, side) or None."""
        now = time.time()
        if bill:
            if self.home is None or bill[3:4] != self.side or self.H is None and self.moving:
                self.start(plane, now, bill[0])
                self.since = now
            elif self.H is not None:
                corners = cv.perspectiveTransform(bill[1][None], self.H)[0]
                if np.abs(corners - self.corners).max() > 3:
                    self.corners, self.since = corners, now
                if np.abs(corners - self.home).max() > 8:
                    self.moving = True
                if self.moving and now - self.since > .5:
                    self.start(plane, now, bill[0])  # it lies still at a new place
            if not self.moving:
                # The ruler lies on the table, so its matrix is the table's matrix. The spots keep
                # their old places here, or a slow move would never look like a move.
                self.H, self.home, self.side = bill[0], plane, bill[3:4]
        if self.H is None:
            self.home = None  # no ruler and no table: start over at the next ruler
            return
        if len(self.spots) < 60 and now - self.seeded > .2 or not self.moving and now - self.seeded > 5:
            self.seed(photo, bill[1] if bill else np.zeros((3, 2)))
        corners = cv.perspectiveTransform(self.home[None], np.linalg.inv(self.H))[0]
        return self.H, corners, 1., self.side[0] if self.side else "dollar"

    def start(self, plane, now, H):
        """Begin at a new place: the mm now start at the ruler."""
        self.change = None if self.H is None else H @ np.linalg.inv(self.H)
        self.moving, self.corners = False, plane
        self.spots, self.seeded, self.version = self.spots[:0], 0, now
