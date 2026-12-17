"""Find a bank-size card by its shape alone. Every such card is 85.60 x 53.98 mm (ISO 7810 ID-1)."""
import cv2 as cv
import numpy as np

CARD = np.float32([85.60, 53.98])
card_plane = np.float32([[0,0],[1,0],[1,1],[0,1]]) * CARD
# Focal lengths a phone camera can have, in picture widths: from wide (.5) to zoomed in (1.5).
FOCALS = np.arange(.5, 1.5, .05)


def find_card(photo):
    """Photo -> (pixel-to-mm homography, four sharp corners in pixels), or None."""
    h, w = photo.shape[:2]
    best, least = None, .07
    gray = cv.GaussianBlur(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), (5, 5), 0)
    for low in (20, 50):  # faint edges need a low threshold, busy desks a high one
        edges = cv.dilate(cv.Canny(gray, low, 3 * low), None)
        for outline in cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            hull = cv.convexHull(outline)
            area = cv.contourArea(hull)
            if not 3500 < area < .6 * h * w:
                continue
            rough = cv.approxPolyDP(hull, .04 * cv.arcLength(hull, True), True)[:,0].astype("f")
            if len(rough) != 4 or cv.contourArea(rough) < .88 * area:
                continue
            corners, seen = sharpen(gray, rough, 20)
            if seen < 4 or (corners < 2).any() or (corners > (w-3, h-3)).any():
                continue
            result, miss = check_shape(corners, w, h)
            if miss < least:
                best, least = result, miss
    return best


def follow_card(before, photo, last, home):
    """The card in the next frame. Returns (result or None, corners to start from next time).

    home is where the card would be if it still lies at the same place on the table. The other
    guess is that it moved along with its own print. The guess that more real edges agree with
    wins, and an edge under a hand is taken from the guess.
    """
    gray = cv.GaussianBlur(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), (5, 5), 0)
    best, most = None, -1
    for guess in (home, slide(before, photo, last), last):
        if guess is not None:
            corners, seen = sharpen(gray, guess, 3)
            if seen > most:
                best, most = corners, seen
    if most < 2 or not cv.isContourConvex(best) or check_shape(best, *photo.shape[1::-1])[1] > .2:
        return None, home if home is not None else last
    return (cv.getPerspectiveTransform(best, card_plane), best), best


def slide(before, photo, corners):
    """Move the corners along with the print on the card. None if there is too little of it."""
    a, b = (cv.cvtColor(frame, cv.COLOR_BGR2GRAY) for frame in (before, photo))
    inside = cv.fillConvexPoly(np.zeros_like(a), np.int32(corners), 255)
    start = cv.goodFeaturesToTrack(a, 80, .01, 5, mask=inside)
    if start is None or len(start) < 8:
        return
    end, ok, _ = cv.calcOpticalFlowPyrLK(a, b, start, None, winSize=(31, 31), maxLevel=4)
    ok = ok.ravel() > 0
    M, mask = cv.estimateAffine2D(start[ok], end[ok], ransacReprojThreshold=2) if ok.sum() >= 8 else (None, None)
    if M is not None and mask.sum() >= 8:
        return np.float32(cv.transform(corners[None], M)[0])


def sharpen(gray, rough, near=7):
    """Rough corners -> (exact ones, how many sides are really there). Cards have round corners,
    so fit a line to the straight part of each side and cross the lines. A side that is not
    there, or more than near pixels away, stays where the rough one was."""
    seen = 0
    out = np.arange(-7, 7.1, .5)
    lines = []
    for a, b in zip(rough, np.roll(rough, -1, axis=0)):
        side = b - a
        normal = np.array([side[1], -side[0]]) / np.linalg.norm(side)
        # Read 40 short strips across the side. The edge is where the brightness changes most.
        start = a + np.linspace(.15, .85, 40)[:,None] * side
        grid = np.float32(start[:,None] + out[:,None] * normal)
        strip = cv.remap(gray, grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype("f")
        change = np.abs(cv.filter2D(strip, -1, np.float32([[-1,-1,0,1,1]])))
        peak = change[:,2:-2].argmax(1) + 2
        edge = grid[np.arange(40), peak]
        vx, vy, x, y = cv.fitLine(edge, cv.DIST_HUBER, 0, .01, .01).ravel()
        off = np.abs((edge - (x, y)) @ (-vy, vx))
        if (off < 1.5).sum() < 26 or np.median(change[np.arange(40), peak]) < 12:
            lines.append(np.cross([*a, 1], [*b, 1]))  # not one clear straight edge
            continue
        vx, vy, x, y = cv.fitLine(edge[off < 1.5], cv.DIST_L2, 0, .01, .01).ravel()
        if max(abs((end - (x, y)) @ (-vy, vx)) for end in (a, b)) > near:
            lines.append(np.cross([*a, 1], [*b, 1]))
            continue
        seen += 1
        lines.append(np.cross([x, y, 1], [x + vx, y + vy, 1]))
    corners = np.array([np.cross(one, two) for one, two in zip(np.roll(lines, 1, axis=0), lines)])
    return np.float32(corners[:,:2] / corners[:,2:]), seen


def misfit(corners, focal, w, h):
    """How far four corners are from a real card, seen by a camera with this focal length."""
    H = cv.getPerspectiveTransform(card_plane, np.float32(corners))
    # With the camera removed, the first two columns are the card's two directions in space.
    # For a real card they have the same length and meet at 90 degrees.
    x, y = (np.linalg.inv([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]]) @ H)[:,:2].T
    a, b = np.linalg.norm(x), np.linalg.norm(y)
    return abs(np.log(a / b)) + abs(x @ y) / a / b


def check_shape(corners, w, h):
    """Could these four corners be a real card seen by a phone camera? Returns (result, how far off)."""
    if cv.contourArea(corners, True) < 0:
        corners = corners[::-1]
    found, least = None, np.inf
    for turn in (0, 1):  # a long side first, or a short side first
        turned = np.roll(corners, turn, axis=0)
        H = cv.getPerspectiveTransform(card_plane, turned)
        for focal in FOCALS * w:
            miss = misfit(turned, focal, w, h)
            if miss < least:
                found, least = (np.linalg.inv(H), turned), miss
    return found, least
