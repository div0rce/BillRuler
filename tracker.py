"""Follow a bill from frame to frame with optical flow."""
from pathlib import Path
import cv2 as cv
import numpy as np

# A US bill is always 6.14 x 2.61 inches. That known size is our ruler.
size = np.float32([6.14, 2.61])
bill_plane = np.float32([[0,0],[1,0],[1,1],[0,1]]) * size
# Find SIFT keypoints on a clean scan once, and store where each sits in inches.
ref = cv.imread(str(Path(__file__).with_name("dollar.jpg")), 0)
sift = cv.SIFT_create(nfeatures=2000)
keys, features = sift.detectAndCompute(cv.resize(ref, (800, 340)), None)
inches = np.float32([k.pt for k in keys]) * size / [800, 340]


def even(gray):
    """Cancel uneven lighting: score each pixel against the pixels around it.

    (pixel - local average) / local spread, so shadow and bright light look alike.
    """
    gray = cv.GaussianBlur(gray, (0, 0), 1).astype("f")
    average = cv.blur(gray, (41, 41))
    spread = cv.sqrt(cv.blur((gray - average) ** 2, (41, 41)))
    return cv.convertScaleAbs(np.clip(128 + 48 * (gray - average) / (spread + 4), 0, 255))


# A smaller copy of the scan with its lighting evened out, and 500 sharp spots on it.
# align() looks for these spots in every frame.
FLAT = (480, 204)
flat_frame = np.float32(bill_plane / size * FLAT)
# Every side we know. All US bills are the same size, so only the print differs.
scans = {name: cv.resize(cv.imread(str(Path(__file__).with_name(name + ".jpg")), 0), FLAT, interpolation=cv.INTER_AREA)
         for name in ("dollar", "dollar_back", "hundred", "hundred_back")}
flats = {name: even(scan) for name, scan in scans.items()}
all_spots = {name: cv.goodFeaturesToTrack(flat, 500, .005, 7) for name, flat in flats.items()}


def extract(photo):
    """Photo -> SIFT keypoints and their 128-number descriptors."""
    return sift.detectAndCompute(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), None)


def detect_sift(photo):
    """Photo -> (pixel-to-inch homography, bill corners in pixels, support), or None.

    SIFT finds the bill anywhere in the photo but only roughly, then align() makes
    it precise. strict gives up if align() can't confirm it. Use locate() for video.
    """
    points, desc = extract(photo)
    if len(points) < 8:
        return
    # Ratio test: keep a match only if it clearly beats the second best one.
    pairs = cv.BFMatcher().knnMatch(desc, features, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return
    pixels = np.float32([points[m.queryIdx].pt for m in good])
    world = inches[[m.trainIdx for m in good]]
    # RANSAC fits inches -> pixels while ignoring wrong matches (over 4 pixels off).
    H, mask = cv.findHomography(world, pixels, cv.RANSAC, 4)
    if H is None or mask.sum() < 8:
        return
    # Reject impossible shapes, tiny bills, and matches bunched in one spot.
    corners = cv.perspectiveTransform(bill_plane[None], H)[0]
    if cv.isContourConvex(corners):
        support = cv.contourArea(cv.convexHull(world[mask.ravel() > 0].astype("f"))) / size.prod()
        if support >= .12 and cv.contourArea(corners) > 3500:
            return align(photo, corners, 4, "dollar") or (np.linalg.inv(H), corners, support, "dollar")


def align(photo, corners, passes, side):
    """Lock on to the bill from a nearby guess of its corners. None if it isn't there.

    A bill with a crease is not one flat sheet, so a single homography settles on one
    half and guesses the other, differently every frame. Here each corner gets its own
    fit from the print closest to it. The corners rest on the desk, so together they
    give the desk plane.
    """
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    flat_ref, spots = flats[side], all_spots[side]
    for _ in range(passes):
        # Flatten the bill, then see how far each spot moved from the scan.
        M = cv.getPerspectiveTransform(flat_frame, np.float32(corners))
        flat = even(cv.warpPerspective(gray, M, FLAT, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP))
        moved, ok, _ = cv.calcOpticalFlowPyrLK(flat_ref, flat, spots, None, winSize=(25,25))
        back, returned, _ = cv.calcOpticalFlowPyrLK(flat, flat_ref, moved, None, winSize=(25,25))
        # Track there and back. A spot that was really found returns to its start.
        good = (ok & returned).ravel() > 0
        good &= np.linalg.norm((back - spots)[:,0], axis=1) < 1
        # Skip the part of the bill that is outside the photo.
        seen = cv.perspectiveTransform(spots, M)[:,0]
        good &= ((seen > 4) & (seen < np.float32(gray.shape[::-1]) - 4)).all(1)
        if good.sum() < 40:
            return
        before, after = spots[good][:,0], moved[good][:,0]
        # Fit the whole bill first, then let each corner correct it.
        whole, _ = soft_affine(before, after, np.ones(len(before)))
        guess = flat_frame @ whole[:2] + whole[2]
        corners = guess.copy()
        used = np.zeros(len(before), bool)
        shown = np.zeros(4)
        for i, corner in enumerate(flat_frame):
            offset = np.abs(before - corner) / FLAT
            near = np.exp(-((offset / (.35, .64)) ** 2).sum(1))
            # The whole-bill guess joins as four faint spots. They count for more when the
            # print around this corner is covered or outside the photo.
            faint = max(.3, 20 - near.sum())
            fit, miss = soft_affine(np.r_[before, flat_frame], np.r_[after, guess], np.r_[near, np.full(4, faint)])
            mine = (offset < .5).all(1) & (miss[:-4] < 3)
            used |= mine
            # How much of the print around this corner do we see? About .4 to 1 when it is in
            # plain view, under .2 with a hand on it. A covered corner stays where it was.
            shown[i] = mine.sum() / (np.abs(spots[:,0] - corner) / FLAT < .5).all(1).sum()
            corners[i] = corner + np.clip((shown[i] - .2) / .15, 0, 1) * (corner @ fit[:2] + fit[2] - corner)
        last, corners = corners, cv.perspectiveTransform(np.float32(corners)[None], M)[0]
        if np.abs(corners - last).max() < 1:
            break  # settled, so another pass would change nothing
    if used.sum() < max(40, .5 * len(used)):
        return  # spots disagree, so this is not a bill
    if not cv.isContourConvex(corners) or cv.contourArea(corners) < 3500:
        return
    # Where each print spot is in the photo, blank if it was not found.
    places = np.full((len(spots), 2), np.nan, "f")
    places[good] = cv.perspectiveTransform(after[None], M)[0]
    support = cv.contourArea(cv.convexHull(before[used])) / np.prod(FLAT)
    return cv.getPerspectiveTransform(corners, bill_plane), corners, support, side, shown, places


def soft_affine(before, after, trust):
    """Least squares affine fit where bad points fade out. Returns (3x2 matrix, misses).

    RANSAC's hard in-or-out cutoff flips between frames, which shows up as jitter.
    """
    A = np.c_[before, np.ones(len(before))]
    miss = np.linalg.norm(after - before - np.median(after - before, axis=0), axis=1)
    for spread in (20, 8, 4, 2, 2, 2):
        weight = np.sqrt(trust) / (1 + (miss / spread) ** 2)
        fit = np.linalg.lstsq(A * weight[:,None], after * weight[:,None], rcond=None)[0]
        miss = np.linalg.norm(A @ fit - after, axis=1)
    return fit, miss


def carry(before, photo, corners, side):
    """Move the corners along with the bill's motion since the last frame. None if unsure."""
    M = cv.getPerspectiveTransform(flat_frame, np.float32(corners))
    start = cv.perspectiveTransform(all_spots[side][::3], M)
    start = start[((start > 4) & (start < np.float32(photo.shape[1::-1]) - 4)).all((1, 2))]
    if len(start) < 12:
        return
    a, b = (cv.cvtColor(frame, cv.COLOR_BGR2GRAY) for frame in (before, photo))
    end, ok, _ = cv.calcOpticalFlowPyrLK(a, b, start, None, winSize=(41,41), maxLevel=4)
    ok = ok.ravel() > 0
    if ok.sum() < 12:
        return
    if np.median(np.linalg.norm(end - start, axis=2)[ok]) < .3:
        return corners  # nothing moved
    # Between two frames the motion is tiny, so shift, turn and stretch describe it. A homography
    # would also fit the noise and throw a covered corner far away.
    M, mask = cv.estimateAffine2D(start[ok], end[ok], ransacReprojThreshold=4)
    if M is None or mask.sum() < max(12, .25 * ok.sum()):
        return
    return cv.transform(corners[None], M)[0]


class Shape:
    """Remembers the bill from when all of it was in view, to place a corner that is now covered."""

    def __init__(self):
        self.best = None
        self.whole = False  # is all of the bill in view right now?

    def hold(self, found):
        """Same result, but covered corners come from memory instead of a guess."""
        _, corners, support, side, shown, places = found
        if self.best is None or self.best[0] != side:
            self.best = side, corners, np.maximum(shown, .3), places
        _, old_corners, old_shown, old_places = self.best
        both = np.isfinite(old_places[:,0]) & np.isfinite(places[:,0])
        if both.sum() >= 30:
            # How did the spots we still see move since then? The covered corner moved with them.
            fit, _ = soft_affine(old_places[both], places[both], np.ones(both.sum()))
            memory = old_corners @ fit[:2] + fit[2]
            # Trust what we see when a corner shows 90% of its usual print, memory below 65%.
            trust = np.clip((shown / old_shown - .65) / .25, 0, 1)[:,None]
            corners = np.float32(memory + trust * (corners - memory))
        self.whole = (shown > .85 * old_shown).all()
        if self.whole:
            self.best = side, corners, np.maximum(shown, .3), places
        else:
            # Slowly accept less print, in case the light changed for good.
            self.best = side, old_corners, np.maximum(old_shown * .995, .3), old_places
        return cv.getPerspectiveTransform(corners, bill_plane), corners, support, side, shown, places


def stabilize(previous, current):
    """Smooth small jitter in the bill corners, but follow big moves at once."""
    if not previous or not current or min(previous[2], current[2]) < .32 or previous[3:4] != current[3:4]:
        return current
    corners = current[1]
    shift = np.linalg.norm(corners - previous[1], axis=1).max()
    if shift >= 8:
        return current
    corners = previous[1] + max(.2, shift / 12) * (corners - previous[1])
    plane = cv.perspectiveTransform(current[1][None], current[0])[0]  # the real corners, in inches
    return cv.getPerspectiveTransform(corners, plane), corners, *current[2:]
