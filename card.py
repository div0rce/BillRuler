"""Find a bank-size card by its shape alone. Every such card is 3.370 x 2.125 inches (ISO 7810 ID-1)."""
import cv2 as cv
import numpy as np

CARD = np.float32([3.370, 2.125])
card_plane = np.float32([[0,0],[1,0],[1,1],[0,1]]) * CARD
# Focal lengths a phone camera can have, in picture widths: from wide (.5) to zoomed in (1.5).
FOCALS = np.arange(.5, 1.5, .05)


def find_card(photo):
    """Photo -> (pixel-to-inch homography, four sharp corners in pixels), or None."""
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
            corners = sharpen(gray, rough)
            if corners is None or (corners < 2).any() or (corners > (w-3, h-3)).any():
                continue
            result, miss = check_shape(corners, w, h)
            if miss < least:
                best, least = result, miss
    return best


def follow_card(photo, last):
    """The card in the next frame, given its corners in the last one. Same result as find_card()."""
    h, w = photo.shape[:2]
    corners = sharpen(cv.GaussianBlur(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), (5, 5), 0), last)
    if corners is not None and cv.isContourConvex(corners) and check_shape(corners, w, h)[1] < .1:
        return cv.getPerspectiveTransform(corners, card_plane), corners
    found = find_card(photo)
    # A card cannot jump across the desk in one frame. Something else there only looks like one.
    if found and np.linalg.norm(found[1].mean(0) - last.mean(0)) < 80:
        # A card looks the same upside down, so keep the corner order closest to before.
        corners = min(found[1], np.roll(found[1], 2, axis=0), key=lambda c: np.abs(c - last).sum())
        return cv.getPerspectiveTransform(corners, card_plane), corners


def sharpen(gray, rough):
    """Rough corners -> exact ones. Cards have round corners, so fit a line to the straight
    part of each side and cross the lines."""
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
            return  # not one clear straight edge
        vx, vy, x, y = cv.fitLine(edge[off < 1.5], cv.DIST_L2, 0, .01, .01).ravel()
        lines.append(np.cross([x, y, 1], [x + vx, y + vy, 1]))
    corners = np.array([np.cross(one, two) for one, two in zip(np.roll(lines, 1, axis=0), lines)])
    return np.float32(corners[:,:2] / corners[:,2:])


def check_shape(corners, w, h):
    """Could these four corners be a real card seen by a phone camera? Returns (result, how far off)."""
    if cv.contourArea(corners, True) < 0:
        corners = corners[::-1]
    found, least = None, np.inf
    for turn in (0, 1):  # a long side first, or a short side first
        turned = np.roll(corners, turn, axis=0)
        H = cv.getPerspectiveTransform(card_plane, turned)
        for focal in FOCALS * w:
            # With the camera removed, the first two columns are the card's two directions in space.
            # For a real card they have the same length and meet at 90 degrees.
            x, y = (np.linalg.inv([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]]) @ H)[:,:2].T
            a, b = np.linalg.norm(x), np.linalg.norm(y)
            miss = abs(np.log(a / b)) + abs(x @ y) / a / b
            if miss < least:
                found, least = (np.linalg.inv(H), turned), miss
    return found, least
