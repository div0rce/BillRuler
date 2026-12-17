from time import monotonic
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

size = np.float32([6.14, 2.61])
bill_plane = np.float32([[0,0],[1,0],[1,1],[0,1]]) * size
ref = cv.imread(str(Path(__file__).with_name("dollar.jpg")), 0)
sift = cv.SIFT_create(nfeatures=2000)
keys, features = sift.detectAndCompute(cv.resize(ref, (800, 340)), None)
inches = np.float32([k.pt for k in keys]) * size / [800, 340]


def detect(photo):
    points, desc = sift.detectAndCompute(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), None)
    if len(points) < 8:
        return
    pairs = cv.BFMatcher().knnMatch(desc, features, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return
    pixels = np.float32([points[m.queryIdx].pt for m in good])
    world = inches[[m.trainIdx for m in good]]
    H, mask = cv.findHomography(world, pixels, cv.RANSAC, 4)
    if H is None or mask.sum() < 8:
        return
    corners = cv.perspectiveTransform(bill_plane[None], H)[0]
    if cv.isContourConvex(corners):
        support = cv.contourArea(cv.convexHull(world[mask.ravel() > 0].astype("f"))) / size.prod()
        if support >= .12 and cv.contourArea(corners) > 3500:
            return np.linalg.inv(H), corners, support


def measure(detection, clicks):
    inverse, corners = detection[:2]
    a, b = cv.perspectiveTransform(np.float32([clicks]), inverse)[0]
    baseline = cv.norm(np.subtract(*clicks).astype(float)) * size[0] / cv.norm(corners[1] - corners[0])
    return cv.norm(a - b), baseline


def objects(photo, result):
    H, bill = result[:2]
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 40, 110)
    contours, hierarchy = cv.findContours(cv.dilate(edges, None), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    for i, c in enumerate(contours):
        if hierarchy[0,i,3] >= 0 or cv.contourArea(c) < 1200:
            continue
        x, y, w, h = cv.boundingRect(c)
        if min(x, y, photo.shape[1]-x-w, photo.shape[0]-y-h) <= 1:
            continue
        if cv.intersectConvexConvex(cv.convexHull(c).astype("f"), bill)[0] > 0:
            continue
        flat = cv.perspectiveTransform(c.astype("f"), H)
        rect = cv.minAreaRect(flat)
        long, short = sorted(rect[1], reverse=True)
        if cv.contourArea(flat) > .88 * long * short:
            yield cv.boxPoints(rect), long, short


def stabilize(previous, current):
    if not previous or not current or min(previous[2], current[2]) < .32:
        return current
    corners = current[1]
    shift = np.linalg.norm(corners - previous[1], axis=1).max()
    if shift >= 12:
        return current
    corners = previous[1] + max(.18, shift / 12) * (corners - previous[1])
    return cv.getPerspectiveTransform(corners, bill_plane), corners, current[2]


def smooth_boxes(previous, current):
    remaining = list(previous)
    for box, length, width in current:
        for i, (old, a, b) in enumerate(remaining):
            # minAreaRect can change which corner comes first.
            start = np.linalg.norm(box - old[0], axis=1).argmin()
            aligned = np.roll(box, -start, axis=0)
            if np.linalg.norm(aligned - old, axis=1).max() < .18:
                remaining.pop(i)
                box = old + .22 * (aligned - old)
                length = a + .22 * (length - a)
                width = b + .22 * (width - b)
                break
        yield box, length, width


def body(photo, result):
    # A bright colored body can remain visible when dark ends blend into the desk.
    mask = cv.inRange(cv.cvtColor(photo, cv.COLOR_BGR2HSV), (35, 58, 95), (150, 255, 255))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7,7), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        if cv.contourArea(c) < 600:
            continue
        flat = cv.perspectiveTransform(c.astype("f"), result[0])
        rect = cv.minAreaRect(flat)
        length, width = sorted(rect[1], reverse=True)
        if length > 1.8*width and cv.contourArea(flat) > .7*length*width:
            candidates.append(cv.boxPoints(rect))
    if len(candidates) == 1:
        return candidates[0]


def attach(box, clicks):
    if box is None or not clicks:
        return
    axis = max(box[1]-box[0], box[2]-box[1], key=cv.norm)
    length = cv.norm(axis)
    axis /= length
    offset = np.float32(clicks) - box.mean(0)
    if np.max(abs(offset @ axis)) < length:
        if np.max(abs(offset @ np.array([-axis[1],axis[0]]))) < length*.26:
            return [box, list(clicks), box]


def transfer(anchor, box):
    if anchor is None or box is None:
        return []
    old, points, last = anchor
    aligned = min((np.roll(box,i,axis=0) for i in range(4)), key=lambda b: cv.norm(b-last))
    sides = lambda b: np.linalg.norm(b[1:3]-b[:2], axis=1)
    if not np.allclose(sides(old), sides(aligned), rtol=.17):
        return []
    anchor[2] = aligned
    # Use the last orientation for matching and the original length to avoid drift.
    i = sides(old).argmax()
    a, b = (edge[i+1]-edge[i] for edge in (old, aligned))
    angle = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    rotation = cv.getRotationMatrix2D((0,0), -np.degrees(angle), 1)[:,:2]
    return list(np.float32((points-old.mean(0)) @ rotation.T + aligned.mean(0)))


def follow(before, after, old, new, boxes, clicks):
    # Track rectangle corners so even clicks on a blank interior move with it.
    points = [p for box, _, _ in boxes for p in box] + clicks
    if not points:
        return [], []
    pixels = cv.perspectiveTransform(np.float32(points)[:, None], np.linalg.inv(old[0]))
    a, b = (cv.cvtColor(frame, cv.COLOR_BGR2GRAY) for frame in (before, after))
    moved, ok, error = cv.calcOpticalFlowPyrLK(a, b, pixels, None)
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
        transform, mask = cv.estimateAffinePartial2D(box[good], coords[section][good], ransacReprojThreshold=.08)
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
            if cv.pointPolygonTest(box, tuple(point), True) >= -.06:
                tracked[j] = np.float32(rotation @ (point - box.mean(0)) + center)
    return predicted, [] if any(p is None for p in tracked) else tracked


def reacquire(previous, current, clicks):
    # Only reattach to a unique nearby rectangle of the same size.
    for box, length, width in previous:
        if not all(cv.pointPolygonTest(box, tuple(p), True) >= -.1 for p in clicks):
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


def overhead(photo, H):
    # Fit the visible plane once when B is pressed, then lock the framing.
    h, w = photo.shape[:2]
    frame = np.float32([[[0,0],[w,0],[w,h],[0,h]]])
    depth = frame[0] @ H[2,:2] + H[2,2]
    if depth.min() <= 0 <= depth.max():
        return None
    plane = cv.perspectiveTransform(frame, H)[0]
    scale = min([w,h] / np.ptp(plane, axis=0))
    x, y = [w/2,h/2] - scale * (plane.max(0) + plane.min(0))/2
    return np.array([[scale,0,x],[0,scale,y],[0,0,1]])


def render(photo, result, top, clicks, boxes, colored=None):
    if not result or (top is not None and result[2] < .32):
        view = photo.copy() if top is None else np.zeros_like(photo)
        return view, "Show the full front of a flat $1 bill"
    H, bill, support = result
    h, w = photo.shape[:2]
    if top is not None:
        projection = top
        view = cv.warpPerspective(photo, projection @ H, (w,h))
    else:
        projection = np.linalg.inv(H)
        view = photo.copy()
    def draw(points, color, text):
        pts = cv.perspectiveTransform(np.float32([points]), projection)[0].round().astype(np.int32)
        cv.polylines(view, [pts], len(pts)>2, color, 2, cv.LINE_AA)
        cv.circle(view, pts[0], 3, color, -1)
        if text:
            pos = tuple(pts.mean(0).astype(int))
            cv.putText(view, text, pos, 0, .52, (0,0,0), 4, cv.LINE_AA)
            cv.putText(view, text, pos, 0, .52, color, 1, cv.LINE_AA)
    draw(bill_plane, (60,230,70), "")
    if support < .32:
        return view, "Weak match - move closer or reduce glare"
    for box, length, width in boxes:
        draw(box, (0,235,255), f"{length:.2f} x {width:.2f} in")
    if colored is not None:
        draw(colored, (255,185,50), "")
    label = "Bill found   Click two points on the same plane"
    if clicks:
        draw(clicks, (0,110,255), "")
        if len(clicks) == 2:
            distance = cv.norm(clicks[1]-clicks[0])
            label = f"{distance:.2f} in   /   {distance*2.54:.2f} cm"
    return view, label


def run(path):
    camera = None
    if path in ("iphone", "camera"):
        if path == "iphone":
            devices = cv.videoio_registry.enumerateDevices(cv.CAP_AVFOUNDATION)
            phone = next((d for d in devices if "iPhone" in d.cam_name), None)
            if phone is None:
                sys.exit("iPhone unavailable. Check Continuity Camera and reconnect.")
            print("Opening", phone.cam_name, flush=True)
            camera = cv.VideoCapture(phone.cam_idx, phone.backend)
        else:
            camera = cv.VideoCapture(0)
    else:
        raw = cv.imread(path)
        if raw is None:
            sys.exit("Cannot read photo")
    title = "BillRuler | Space: pause/resume   B: overhead   A: auto boxes   R: reset   Q: quit"
    clicks = []
    top = None
    colored = anchor = None
    automatic = camera is None
    frozen = False
    saved = None
    lost = None
    def click(event, x, y, flags, data):
        nonlocal saved, lost, anchor
        if event == cv.EVENT_LBUTTONDOWN and result and result[2] >= .32 and top is None and y < photo.shape[0]:
            if lost is not None or len(clicks) == 2:
                clicks.clear()
            saved = lost = None
            clicks.append(cv.perspectiveTransform(np.float32([[[x,y]]]), result[0])[0,0])
            anchor = attach(colored, clicks)
    cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(title, click)
    photo = result = None
    boxes = []
    while True:
        if photo is None or (camera and not frozen):
            if camera:
                ok, raw = camera.read()
                if not ok:
                    sys.exit("No camera frames received")
            scale = min(1, 800 / max(raw.shape[:2]))
            before, old = photo, result
            photo = cv.resize(raw, (0,0), fx=scale, fy=scale, interpolation=cv.INTER_AREA if camera else cv.INTER_LINEAR)
            result = stabilize(result, detect(photo))
            if clicks and saved is None:
                saved = before, old, boxes
            tracked = []
            colored = None
            if result and result[2] >= .32:
                colored = body(photo, result)
                source = saved or (before, old, boxes)
                predicted, tracked = follow(source[0], photo, source[1], result, source[2],
                                            clicks if anchor is None else [])
                boxes = list(smooth_boxes(predicted, objects(photo, result)))
                if clicks and anchor is None and not tracked:
                    tracked = reacquire(source[2], boxes, clicks)
                if anchor is not None:
                    tracked = transfer(anchor, colored)
                    if not tracked:
                        colored = None
                for prediction in predicted:
                    center = prediction[0].mean(0)
                    if not any(cv.pointPolygonTest(box, tuple(center), False) >= 0 for box, _, _ in boxes):
                        boxes.append(prediction)
            else:
                boxes = []
            if clicks and not tracked:
                lost = lost or monotonic()
                if anchor is None and monotonic() - lost > 1.5:
                    clicks.clear()
                    anchor = None
                    saved = lost = None
            else:
                clicks = tracked
                saved = lost = None
        view, label = render(photo, result, top, clicks if lost is None else [], boxes if automatic and anchor is None else [], colored)
        if lost is not None:
            projection = top if top is not None else np.linalg.inv(saved[1][0])
            pts = cv.perspectiveTransform(np.float32([clicks]), projection)[0].astype(int)
            cv.line(view, pts[0], pts[-1], (170,170,170), 3)
            if anchor is not None:
                outline = cv.perspectiveTransform(anchor[2][None], projection)[0].astype(int)
                cv.polylines(view, [outline], True, (150,150,150), 1)
            label = "Tracking paused - gray shows last position"
        if top is not None:
            label = "B: return to click   " + label
        view = cv.copyMakeBorder(view,0,38,0,0,cv.BORDER_CONSTANT)
        cv.putText(view,label,(8,len(view)-12),0,min(.55,view.shape[1]/750),(255,255,255),1,cv.LINE_AA)
        cv.imshow(title, view)
        key = cv.waitKey(1 if camera and not frozen else 15)
        if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
            break
        if key == 32:
            frozen = not frozen
        if key == ord("a"):
            automatic = not automatic
        if key == ord("b"):
            top = overhead(photo, result[0]) if top is None and result and result[2] >= .32 else None
        if key == ord("r"):
            clicks.clear()
            anchor = saved = lost = None
    if camera:
        camera.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).with_name("ruler.jpg")))
