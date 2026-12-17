"""Find a $1 bill, follow it live, and measure anything lying flat beside it."""
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from card import card_plane, find_card, follow_card
from edges import PaperCorners
from finder import Search, detect
from screen import Screen, framing, overhead, render
from recover import learn, recheck
from tracker import Shape, align, bill_plane, carry, extract, ref, size, stabilize


def measure(detection, clicks):
    """Two pixel clicks -> inches with tilt corrected, and inches from a single scale."""
    inverse, corners = detection[:2]
    a, b = cv.perspectiveTransform(np.float32([clicks]), inverse)[0]
    top = cv.norm(np.subtract(*cv.perspectiveTransform(corners[None,:2], inverse)[0]))  # its length in inches
    # Baseline: assume every pixel is worth the same as along the bill's top edge.
    baseline = cv.norm(np.subtract(*clicks).astype(float)) * top / cv.norm(corners[1] - corners[0])
    return cv.norm(a - b), baseline


def objects(photo, result):
    """Yield (corners in inches, length, width) of rectangles lying beside the bill."""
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
        # Flatten the outline to inches, then keep it if it nearly fills its box.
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
            if np.linalg.norm(aligned - old, axis=1).max() < .18:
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
    """Find a remembered line in a new frame. Returns both ends in inches, or []."""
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
    """Recover a lost line from the rectangle it was drawn on."""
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


def saved_change(started):
    """True if our code was saved after we started and every file still parses."""
    files = list(Path(__file__).parent.glob("*.py"))
    if max(file.stat().st_mtime for file in files) <= started:
        return False
    try:
        for file in files:
            compile(file.read_text(), str(file), "exec")
        return True
    except (SyntaxError, ValueError):
        return False  # half-finished edit, keep the old code running


class Camera:
    """Reads frames in the background so the window always shows the newest one.

    Without this, frames queue up while we compute and the picture falls behind.
    """

    def __init__(self, *source):
        self.source, self.frame, self.fresh, self.running = source, None, threading.Event(), True
        self.open()  # macOS wants the first open on the main thread
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def open(self):
        self.video = cv.VideoCapture(*self.source)
        # Ask for the full 4:3 picture. The usual 16:9 video cuts off the top and bottom.
        self.video.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
        self.video.set(cv.CAP_PROP_FRAME_HEIGHT, 1440)

    def loop(self):
        while self.running:
            ok, frame = self.video.read()
            if ok:
                self.frame = frame
                self.fresh.set()
            else:
                # The phone dropped out. Keep trying to open it again.
                self.video.release()
                time.sleep(1)
                self.open()
        self.video.release()

    def read(self):
        """Wait up to 20 seconds for a frame we have not used yet."""
        ok = self.fresh.wait(20)
        self.fresh.clear()
        return ok, self.frame

    def release(self):
        self.running = False
        self.thread.join(3)


def run(path):
    """Main loop: read a frame, find the bill, track the clicks, draw, handle keys."""
    camera = None
    if path in ("iphone", "camera"):
        if path == "iphone":
            devices = cv.videoio_registry.enumerateDevices(cv.CAP_AVFOUNDATION)
            phone = next((d for d in devices if "iPhone" in d.cam_name), None)
            if phone is None:
                sys.exit("iPhone unavailable. Check Continuity Camera and reconnect.")
            print("Opening", phone.cam_name, flush=True)
            camera = Camera(phone.cam_idx, phone.backend)
        else:
            camera = Camera(0)
    else:
        raw = cv.imread(path)
        if raw is None:
            sys.exit("Cannot read photo")
    title = "BillRuler"
    screen = Screen()
    clicks = []
    anchor = None
    automatic = camera is None
    frozen = False
    saved = None
    lost = None
    memory = None
    count = 0
    def click(event, x, y, flags, data):
        nonlocal saved, lost, anchor, memory
        point = screen.mouse(event, x, y, flags)
        if point is not None and result and result[2] >= .32:
            if lost or len(clicks) == 2:
                clicks.clear()
            saved = lost = None
            clicks.append(point)
            anchor = remember(extract(photo), result[0], clicks, photo.shape)
            memory = learn(photo, result[0], clicks)
    cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(title, click)
    photo = result = None
    boxes = []
    misses = 10  # nothing to hold on to yet
    finder = Search()
    paper = PaperCorners()
    where = side = None  # unsmoothed corners in the last frame, carried along even if one frame is bad
    shape = Shape()
    edges = bill_plane
    want = "any"  # which ruler to look for: any, bill or card
    checked = 0
    started = time.time()
    while True:
        # 1. Get a frame and find the bill in it.
        if photo is None or (camera and not frozen):
            if camera:
                ok, raw = camera.read()
                if not ok:
                    sys.exit("No camera frames received")
            scale = min(1, 800 / max(raw.shape[:2]))
            before, old = photo, result
            photo = cv.resize(raw, (0,0), fx=scale, fy=scale, interpolation=cv.INTER_LINEAR)
            if before is not None and before.shape != photo.shape:
                # The camera changed its picture size, so nothing from the last frame fits. Start over.
                finder, shape = Search(), Shape()
                before = old = result = where = side = None
                boxes, misses = [], 10
                clicks.clear()
                anchor = memory = saved = lost = None
            found = None
            if camera is None:
                found = detect(photo)
                if found is None and (card := find_card(photo)):
                    found = *card, 1, "card"
            elif where is not None and side == "card":
                card = follow_card(photo, where)
                found = card and (*card, 1, "card")
            elif where is not None:
                # Follow the bill from the last frame.
                where = carry(before, photo, where, side)
                if where is not None:
                    found = align(photo, where, 2, side)
            good = bool(found and found[2] >= .32)
            # A card is the second choice: use it when asked to, or after a full search found no bill.
            if camera and not good and misses >= 10 and (want == "card" or want == "any" and finder.empty) and (card := find_card(photo)):
                found, good = (*card, 1, "card"), True
            if camera and not (good and found[3] == "card"):
                # Search in the background when lost. Double-check while moving and every 2 seconds.
                # If the two disagree, believe the search, unless a corner is covered and it had to guess.
                fresh = finder.result(photo)
                if want != "card" and fresh and fresh[2] >= .32 and (not good or fresh[4].min() > .35 and np.abs(fresh[1] - found[1]).max() > 10):
                    found, good = fresh, True
                    shape = Shape()
                moving = good and result and np.abs(found[1] - result[1]).max() > 4
                if want != "card" and (not good or moving or time.time() - checked > 2):
                    finder.start(photo, found if good else None)
                    checked = time.time()
                if good:
                    found = shape.hold(found)
            if good:
                where, side = found[1], found[3]
            misses = 0 if good else misses + 1
            # One bad frame must not move the outline. Wait for 10 before giving up.
            if good or misses > 10:
                result = stabilize(result, found)
            if result:
                # Draw the paper's own edge for a bill. A card's corners are already exact.
                if result[3] == "card":
                    edges = card_plane
                elif good and camera and shape.whole:
                    edges = paper.update(photo, result)
            if clicks and saved is None:
                saved = before, old, boxes
            # 2. Carry the boxes and the clicked line over from the last frame.
            tracked = []
            if result and result[2] >= .32:
                source = saved or (before, old, boxes)
                predicted, tracked = follow(source[0], photo, source[1], result, source[2], clicks)
                # Looking for boxes takes time, so only do it when they are needed.
                boxes = list(smooth_boxes(predicted, objects(photo, result))) if automatic or clicks else []
                if anchor is not None and (not tracked or lost):
                    tracked = relocate(anchor, extract(photo), result[0]) or tracked
                if clicks and not tracked:
                    tracked = reacquire(source[2], boxes, clicks)
                # Every third frame is enough, but always check a line that claims to be back.
                count += 1
                if memory and (count % 3 == 0 or lost and tracked):
                    tracked = recheck(memory, photo, result[0], tracked)
                for prediction in predicted:
                    center = prediction[0].mean(0)
                    if not any(cv.pointPolygonTest(box, tuple(center), False) >= 0 for box, _, _ in boxes):
                        boxes.append(prediction)
            else:
                boxes = []
            lost = bool(clicks and not tracked)
            if not lost:
                clicks = tracked
                saved = None
        # 3. Draw. A lost line stays gray where it was last seen.
        good = result if result and result[2] >= .32 else None
        cv.imshow(title, screen.draw(photo, good, clicks, boxes if automatic else [], edges,
                                     saved[1][0] if lost else None, "Paused" if frozen else ""))
        # Reload with the new code whenever one of our files is saved.
        if camera and saved_change(started):
            print("Code changed, reloading", flush=True)
            camera.release()
            finder.wait()
            os.execv(sys.executable, [sys.executable, *sys.argv])
        # 4. Keys.
        key = cv.waitKey(1 if camera and not frozen else 15)
        if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
            break
        if key == 32:
            frozen = not frozen
        if key == ord("a"):
            automatic = not automatic
        if key == ord("c") and camera:
            # Switch between measuring with the bill and with the card.
            want = "card" if side != "card" else "bill"
            where = side = result = None
            boxes, misses = [], 10
            finder.empty = False
            clicks.clear()
            anchor = memory = saved = lost = None
        if ord("1") <= key <= ord("3"):
            screen.enlarge(("camera", "overhead", "table")[key - ord("1")])
        if key == ord("s"):
            screen.spin = not screen.spin
        if key == ord("h"):
            screen.help = not screen.help
        if key == ord("r"):
            clicks.clear()
            anchor = memory = saved = lost = None
        if key == ord("v"):
            # Collect photos of one scene from several positions for COLMAP.
            folder = Path(__file__).with_name("captures")
            folder.mkdir(exist_ok=True)
            file = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() // 1000000 % 1000:03}.png"
            print("Saved" if cv.imwrite(str(file), raw) else "Could not save", file, flush=True)
        if key == ord("m"):
            # Compare the methods in their own program, so this window keeps running.
            file = Path(tempfile.gettempdir()) / "billruler.png"
            cv.imwrite(str(file), raw)
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("compare.py")), str(file)])
    if camera:
        camera.release()
        finder.wait()
    cv.destroyAllWindows()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).with_name("ruler.jpg")))
