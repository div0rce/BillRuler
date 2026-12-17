"""Measure lines and boxes on the table, and keep them on their object while things move."""
import cv2 as cv
import numpy as np


def measure(detection, clicks):
    """Two pixel clicks -> mm with tilt corrected, and mm from a single scale."""
    inverse, corners = detection[:2]
    a, b = cv.perspectiveTransform(np.float32([clicks]), inverse)[0]
    top = cv.norm(np.subtract(*cv.perspectiveTransform(corners[None,:2], inverse)[0]))  # its length in mm
    # Baseline: assume every pixel is worth the same as along the bill's top edge.
    baseline = cv.norm(np.subtract(*clicks).astype(float)) * top / cv.norm(corners[1] - corners[0])
    return cv.norm(a - b), baseline


def objects(photo, result):
    """Yield (corners in mm, length, width) of rectangles lying beside the bill."""
    H, bill = result[:2]
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 40, 110)
    contours, hierarchy = cv.findContours(cv.dilate(edges, None), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    # Skip holes, specks, shapes cut off by the photo edge, and the bill itself.
    for i, c in enumerate(contours):
        if hierarchy[0,i,3] >= 0 or cv.contourArea(c) < 1200:
            continue
        x, y, w, h = cv.boundingRect(c)
        if min(x, y, photo.shape[1]-x-w, photo.shape[0]-y-h) <= 1:
            continue
        if cv.intersectConvexConvex(cv.convexHull(c).astype("f"), bill)[0] > 0:
            continue
        # Flatten the outline to mm, then keep it if it nearly fills its box.
        flat = cv.perspectiveTransform(c.astype("f"), H)
        rect = cv.minAreaRect(flat)
        long, short = sorted(rect[1], reverse=True)
        if cv.contourArea(flat) > .88 * long * short:
            yield cv.boxPoints(rect), long, short


def smooth_boxes(previous, current):
    """Average each rectangle with its match from the last frame."""
    remaining = list(previous)
    for box, length, width in current:
        for i, (old, a, b) in enumerate(remaining):
            # minAreaRect can change which corner comes first.
            start = np.linalg.norm(box - old[0], axis=1).argmin()
            aligned = np.roll(box, -start, axis=0)
            if np.linalg.norm(aligned - old, axis=1).max() < 4.5:
                remaining.pop(i)
                box = old + .22 * (aligned - old)
                length = a + .22 * (length - a)
                width = b + .22 * (width - b)
                break
        yield box, length, width


def remember(frame, H, clicks, shape):
    """Save the SIFT features near a clicked line so it can be found again later."""
    if len(clicks) != 2:
        return
    keys, desc = frame
    ends = cv.perspectiveTransform(np.float32([clicks]), np.linalg.inv(H))[0]
    mask = np.zeros(shape[:2], np.uint8)
    cv.line(mask, *ends.round().astype(int), 255, max(12, int(cv.norm(ends[1]-ends[0])*.25)))
    ids = [i for i,k in enumerate(keys) if mask[int(k.pt[1]), int(k.pt[0])]]
    if len(ids) >= 4:
        return np.float32([keys[i].pt for i in ids]), desc[ids], ends


def relocate(memory, frame, H):
    """Find a remembered line in a new frame. Returns both ends in mm, or []."""
    reference, descriptors, ends = memory
    keys, desc = frame
    pairs = cv.BFMatcher().knnMatch(descriptors, desc, k=2)
    matches = [a for a,b in pairs if a.distance < .75*b.distance]
    if len(matches) < 4:
        return []
    src = reference[[m.queryIdx for m in matches]]
    dst = np.float32([keys[m.trainIdx].pt for m in matches])
    # Rotation, shift and scale only. Reject it if the support is too small or narrow.
    transform, mask = cv.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
    if transform is None or mask.sum() < 4:
        return []
    if cv.norm(np.ptp(src[mask.ravel()>0], axis=0)) < .2*cv.norm(ends[1]-ends[0]):
        return []
    pixels = cv.transform(ends[None], transform)
    return list(cv.perspectiveTransform(pixels, H)[0])


def follow(before, after, old, new, boxes, clicks):
    """Move boxes and clicks from one frame to the next with optical flow."""
    # Track rectangle corners so even clicks on a blank interior move with it.
    points = [p for box, _, _ in boxes for p in box] + clicks
    if not points:
        return [], []
    pixels = cv.perspectiveTransform(np.float32(points)[:, None], np.linalg.inv(old[0]))
    a, b = (cv.cvtColor(frame, cv.COLOR_BGR2GRAY) for frame in (before, after))
    moved, ok, error = cv.calcOpticalFlowPyrLK(a, b, pixels, None)
    # Track forward then backward. A good point returns to where it started.
    back, returned, _ = cv.calcOpticalFlowPyrLK(b, a, moved, None)
    valid = (ok & returned).ravel().astype(bool) & (error.ravel() < 25)
    valid &= np.linalg.norm((back - pixels)[:, 0], axis=1) < 1.5
    coords = cv.perspectiveTransform(moved, new[0])[:, 0]
    predicted = []
    tracked = [p if good else None for p, good in zip(coords[4*len(boxes):], valid[4*len(boxes):])]
    for i, (box, length, width) in enumerate(boxes):
        section = slice(4*i, 4*i+4)
        good = valid[section]
        if good.sum() < 2:
            continue
        transform, mask = cv.estimateAffinePartial2D(box[good], coords[section][good], ransacReprojThreshold=2)
        if transform is None or mask.sum() < min(3, good.sum()):
            continue
        # A flat rigid object keeps its size in bill coordinates.
        scale = np.linalg.norm(transform[0,:2])
        if abs(scale - 1) > .08:
            continue
        rotation = transform[:,:2] / scale
        center = transform[:,:2] @ box.mean(0) + transform[:,2]
        shifted = np.float32((box - box.mean(0)) @ rotation.T + center)
        predicted.append((shifted, length, width))
        for j, point in enumerate(clicks):
            if cv.pointPolygonTest(box, tuple(point), True) >= -1.5:
                tracked[j] = np.float32(rotation @ (point - box.mean(0)) + center)
    return predicted, [] if any(p is None for p in tracked) else tracked


def reacquire(previous, current, clicks):
    """Recover a lost line from the rectangle it was drawn on."""
    # Only reattach to a unique nearby rectangle of the same size.
    for box, length, width in previous:
        if not all(cv.pointPolygonTest(box, tuple(p), True) >= -2.5 for p in clicks):
            continue
        matches = [b for b, l, w in current if abs(l-length) < .08*length
                   and abs(w-width) < .08*width and cv.norm(b.mean(0)-box.mean(0)) < length]
        if len(matches) != 1:
            continue
        target = matches[0]
        offsets = [np.roll(target, i, axis=0) for i in range(4)]
        aligned = min(offsets, key=lambda b: cv.norm(b-box))
        transform = cv.getAffineTransform(box[:3], aligned[:3])
        return list(cv.transform(np.float32([clicks]), transform)[0])
    return []
