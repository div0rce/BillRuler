"""Find a $1 bill with SIFT, then measure anything lying flat beside it."""
import os
import sys
import threading
import time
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
flat_ref = even(cv.resize(ref, FLAT, interpolation=cv.INTER_AREA))
spots = cv.goodFeaturesToTrack(flat_ref, 500, .005, 7)


def extract(photo):
    """Photo -> SIFT keypoints and their 128-number descriptors."""
    return sift.detectAndCompute(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), None)


def detect(photo, frame=None, strict=False):
    """Photo -> (pixel-to-inch homography, bill corners in pixels, support), or None.

    SIFT finds the bill anywhere in the photo but only roughly, then align() makes
    it precise. strict gives up if align() can't confirm it. Use locate() for video.
    """
    points, desc = frame or extract(photo)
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
            return align(photo, corners, 4) or (None if strict else (np.linalg.inv(H), corners, support))


def align(photo, corners, passes):
    """Lock on to the bill from a nearby guess of its corners. None if it isn't there.

    A bill with a crease is not one flat sheet, so a single homography settles on one
    half and guesses the other, differently every frame. Here each corner gets its own
    fit from the print closest to it. The corners rest on the desk, so together they
    give the desk plane.
    """
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    for _ in range(passes):
        # Flatten the bill, then see how far each spot moved from the scan.
        M = cv.getPerspectiveTransform(flat_frame, np.float32(corners))
        flat = even(cv.warpPerspective(gray, M, FLAT, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP))
        moved, ok, _ = cv.calcOpticalFlowPyrLK(flat_ref, flat, spots, None, winSize=(25,25))
        back, returned, _ = cv.calcOpticalFlowPyrLK(flat, flat_ref, moved, None, winSize=(25,25))
        # Track there and back. A spot that was really found returns to its start.
        good = (ok & returned).ravel() > 0
        good &= np.linalg.norm((back - spots)[:,0], axis=1) < 1
        if good.sum() < 40:
            return
        before, after = spots[good][:,0], moved[good][:,0]
        # Fit the whole bill first, then let each corner correct it.
        whole, _ = soft_affine(before, after, np.ones(len(before)))
        guess = flat_frame @ whole[:2] + whole[2]
        corners = guess.copy()
        used = np.zeros(len(before), bool)
        for i, corner in enumerate(flat_frame):
            offset = np.abs(before - corner) / FLAT
            near = np.exp(-((offset / (.35, .64)) ** 2).sum(1))
            # The whole-bill guess joins as four faint spots. It only matters when the
            # print around this corner is covered.
            fit, miss = soft_affine(np.r_[before, flat_frame], np.r_[after, guess], np.r_[near, np.full(4, .3)])
            corners[i] = corner @ fit[:2] + fit[2]
            used |= (offset < .5).all(1) & (miss[:-4] < 3)
        last, corners = corners, cv.perspectiveTransform(np.float32(corners)[None], M)[0]
        if np.abs(corners - last).max() < 1:
            break  # settled, so another pass would change nothing
    if used.sum() < max(40, .5 * len(used)):
        return  # spots disagree, so this is not a bill
    if not cv.isContourConvex(corners) or cv.contourArea(corners) < 3500:
        return
    support = cv.contourArea(cv.convexHull(before[used])) / np.prod(FLAT)
    return cv.getPerspectiveTransform(corners, bill_plane), corners, support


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


def locate(photo, previous):
    """detect() for video: follow the bill from the last frame, search only if lost."""
    found = align(photo, previous[1], 2) if previous else None
    return found if found and found[2] >= .32 else detect(photo, strict=True)


def measure(detection, clicks):
    """Two pixel clicks -> inches with tilt corrected, and inches from a single scale."""
    inverse, corners = detection[:2]
    a, b = cv.perspectiveTransform(np.float32([clicks]), inverse)[0]
    # Baseline: assume every pixel is worth the same as along the bill's top edge.
    baseline = cv.norm(np.subtract(*clicks).astype(float)) * size[0] / cv.norm(corners[1] - corners[0])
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


def stabilize(previous, current):
    """Smooth small jitter in the bill corners, but follow big moves at once."""
    if not previous or not current or min(previous[2], current[2]) < .32:
        return current
    corners = current[1]
    shift = np.linalg.norm(corners - previous[1], axis=1).max()
    if shift >= 8:
        return current
    corners = previous[1] + max(.2, shift / 12) * (corners - previous[1])
    return cv.getPerspectiveTransform(corners, bill_plane), corners, current[2]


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


def likeness(lab, look):
    """How much each Lab pixel looks like the object (1) rather than the desk (0)."""
    thing, desk, weight = look
    axis = (thing - desk) * weight
    axis /= axis @ axis
    # One matrix: distance along the desk-to-object color axis, then the weighted color itself.
    color = cv.transform(np.float32(lab), np.c_[np.diag(weight), -desk*weight])
    along = cv.transform(color, np.float32([axis]))
    other = np.sqrt(np.maximum(cv.transform(color*color, np.ones((1,3)))*(axis@axis) - along*along, 0))
    return np.float32(np.clip((along - np.maximum(other-.3, 0) - .25) / .4, 0, 1))


def learn(photo, H, clicks):
    """Save the color and outline of the object under a line. None if it blends into the desk."""
    if len(clicks) != 2 or not .5 < cv.norm(clicks[1]-clicks[0]) < 8:
        return
    # Top view at 30 pixels per inch with the line level in the middle.
    length = cv.norm(clicks[1] - clicks[0])
    x, y = (clicks[1] - clicks[0]) / length
    half = int(10*length + 15) // 2 * 3
    view = np.diag([30.,30.,1.]) @ [[x,y,0],[-y,x,0],[0,0,1]]
    view[:2,2] = half - .5 - view[:2,:2] @ (clicks[0] + clicks[1]) / 2
    lab = cv.warpPerspective(cv.cvtColor(photo, cv.COLOR_BGR2Lab), view @ H, (2*half,2*half), borderMode=cv.BORDER_REPLICATE)
    def band(inches):
        area, end = np.zeros(lab.shape[:2], np.uint8), int(15*length)
        return cv.line(area, (half-end,half), (half+end,half), 1, int(30*inches)) > 0
    thing = np.median(lab[band(.1)], axis=0)
    desk = np.median(lab[band(max(1.2,.6*length)) & ~band(max(.9,.4*length))], axis=0)
    # Metal turns brighter or darker as it rotates, so use brightness only if the color is the same.
    for weight in np.float64([[.2,1,1], [1,1,1]]):
        if cv.norm((thing-desk) * weight) > 7:
            break
    else:
        return
    look = thing, desk, weight
    outline = likeness(lab, look)
    # Keep only what touches the line, plus a rim of desk so a bigger object does not match.
    _, parts = cv.connectedComponents(np.uint8((outline > .5) & band(max(1,.5*length))))
    shape = np.uint8(np.isin(parts, np.setdiff1d(parts[band(.1)], 0)))
    if shape.sum() < 90:
        return
    rim = cv.dilate(shape, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13,13)))
    return outline*shape, np.float32(rim), look, length


def compare_shape(seen, shape, rim, angle):
    """Score (1 is perfect) of the outline turned by an angle, at every position."""
    n = len(shape)
    turn = cv.getRotationMatrix2D((n/2-.5,n/2-.5), -angle, 1)
    shape, rim = (cv.warpAffine(v, turn, (n,n)) for v in (shape, rim))
    # Covariance over the average variance: a blank or fully covered spot scores 0.
    count = rim.sum()
    mean = (rim*shape).sum() / count
    fill = cv.matchTemplate(seen, rim, cv.TM_CCORR) / count
    both = cv.matchTemplate(seen, rim*shape, cv.TM_CCORR) / count
    # Both maps are almost only 0 or 1, so their variance is mean * (1 - mean).
    return 2*(both - fill*mean) / (fill*(1-fill) + mean*(1-mean))


def search(memory, photo, H, near=None):
    """Find a learned object anywhere, or only near a line. Best first: [(score, ends in inches)]."""
    shape, rim, look, length = memory
    n = len(shape)
    # With H the scale is known, so a flat object can only shift and turn in this top view.
    # ponytail: covers 10 inches around the bill, raise 600/300 if the camera sees more desk.
    view = np.array([[30,0,300-15*size[0]], [0,30,300-15*size[1]], [0,0,1]])
    lab = cv.warpPerspective(cv.cvtColor(photo, cv.COLOR_BGR2Lab), view @ H, (600,600), borderValue=look[1].tolist())
    seen = likeness(lab, look)
    if near is None:
        # Skip the empty margins. This is what keeps the search fast.
        x, y, w, h = cv.boundingRect(np.uint8(seen > .5))
        x, y, right, low = np.clip([x-n//3, y-n//3, x+w+n//3, y+h+n//3], 0, 600)
        if min(right-x, low-y) < n:
            return []
        seen = seen[y:low, x:right]
        view[:2,2] -= x, y
        # Coarse: every 12 degrees at a third of the size. Keep the best few separate places.
        third = [cv.resize(v, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA) for v in (seen, shape, rim)]
        maps = np.array([compare_shape(*third, angle) for angle in range(0,360,12)])
        best, starts = maps.max(0), []
        for _ in range(3):
            x, y = cv.minMaxLoc(best)[3]
            starts.append((3*x, 3*y, 12*maps[:,y,x].argmax()))
            cv.circle(best, (x,y), int(max(4,2.5*length)), -1, -1)
    else:
        x, y = view[:2,:2] @ (near[0]+near[1])/2 + view[:2,2] - n/2 + .5
        starts = [(int(x), int(y), np.degrees(np.arctan2(*(near[1]-near[0])[::-1])))]
    found = []
    for x, y, angle in starts:
        # Fine: full size, close to the coarse answer.
        left, top = np.clip([x-6,y-6], 0, np.subtract(seen.shape[::-1], n))
        area = seen[top:max(y,0)+n+6, left:max(x,0)+n+6]
        pick = -1, angle, (0,0)
        for steps in ((-8,-4,0,4,8), (-2,2), (-1,1)):
            middle = pick[1]
            for step in steps:
                _, score, _, spot = cv.minMaxLoc(compare_shape(area, shape, rim, middle+step))
                pick = max(pick, (score, middle+step, spot))
        score, angle, spot = pick
        center = (np.add(spot, (left,top)) + n/2 - .5 - view[:2,2]) / 30
        t = np.radians(angle)
        arm = np.array([np.cos(t),np.sin(t)]) * length/2
        found.append((score, [np.float32(center-arm), np.float32(center+arm)]))
    found.sort(key=lambda f: -f[0])
    return found


def recheck(memory, photo, H, line):
    """Keep a tracked line only while its object is under it, else look for the object everywhere."""
    if line:
        score, ends = search(memory, photo, H, line)[0]
        if score > .35:
            # Optical flow slips on shiny things. Snap back only if it is clearly off.
            return ends if np.linalg.norm(np.subtract(ends, line), axis=1).max() > .2 else line
    found = search(memory, photo, H)
    # Staying lost is better than measuring the wrong thing: it must be good and unique.
    if found and found[0][0] > .6 and found[0][0] - found[1][0] > .06:
        return found[0][1]
    return []


def overhead(photo, H):
    """Inches -> screen matrix for a straight-down view that fits the whole photo."""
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


def render(photo, result, top, clicks, boxes):
    """Draw the bill, boxes and line. Returns the picture and the status text."""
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
    label = "Bill found   Click two points on the same plane"
    if clicks:
        draw(clicks, (0,110,255), "")
        if len(clicks) == 2:
            distance = cv.norm(clicks[1]-clicks[0])
            label = f"{distance:.2f} in   /   {distance*2.54:.2f} cm"
    return view, label


def saved_change(started):
    """True if this file was saved since it started and the new code at least parses."""
    file = Path(__file__)
    if file.stat().st_mtime == started:
        return False
    try:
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
        self.video = cv.VideoCapture(*source)  # macOS wants the first open on the main thread
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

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
                self.video = cv.VideoCapture(*self.source)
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
    title = "BillRuler | Space: pause/resume   B: overhead   A: auto boxes   3: compare in 3D   V: save photo   R: reset   Q: quit"
    clicks = []
    top = None
    anchor = None
    automatic = camera is None
    frozen = False
    saved = None
    lost = None
    outline = None
    count = 0
    def click(event, x, y, flags, data):
        nonlocal saved, lost, anchor, outline
        if event == cv.EVENT_LBUTTONDOWN and result and result[2] >= .32 and top is None and y < photo.shape[0]:
            if lost or len(clicks) == 2:
                clicks.clear()
            saved = lost = None
            clicks.append(cv.perspectiveTransform(np.float32([[[x,y]]]), result[0])[0,0])
            anchor = remember(extract(photo), result[0], clicks, photo.shape)
            outline = learn(photo, result[0], clicks)
    cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(title, click)
    photo = result = None
    boxes = []
    misses = 10  # nothing to hold on to yet
    started = Path(__file__).stat().st_mtime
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
            found = locate(photo, result)
            misses = 0 if found and found[2] >= .32 else misses + 1
            # One bad frame must not move the outline. Wait for 10 before giving up.
            if not misses or misses > 10:
                result = stabilize(result, found)
            if clicks and saved is None:
                saved = before, old, boxes
            # 2. Carry the boxes and the clicked line over from the last frame.
            tracked = []
            if result and result[2] >= .32:
                source = saved or (before, old, boxes)
                predicted, tracked = follow(source[0], photo, source[1], result, source[2], clicks)
                boxes = list(smooth_boxes(predicted, objects(photo, result)))
                if anchor is not None and (not tracked or lost):
                    tracked = relocate(anchor, extract(photo), result[0]) or tracked
                if clicks and not tracked:
                    tracked = reacquire(source[2], boxes, clicks)
                # Every third frame is enough, but always check a line that claims to be back.
                count += 1
                if outline and (count % 3 == 0 or lost and tracked):
                    tracked = recheck(outline, photo, result[0], tracked)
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
        view, label = render(photo, result, top, clicks if not lost else [], boxes if automatic else [])
        if lost:
            projection = top if top is not None else np.linalg.inv(saved[1][0])
            pts = cv.perspectiveTransform(np.float32([clicks]), projection)[0].astype(int)
            cv.line(view, pts[0], pts[-1], (170,170,170), 3)
            label = "Tracking paused - gray shows last position"
        if top is not None:
            label = "B: return to click   " + label
        view = cv.copyMakeBorder(view,0,38,0,0,cv.BORDER_CONSTANT)
        cv.putText(view,label,(8,len(view)-12),0,min(.55,view.shape[1]/750),(255,255,255),1,cv.LINE_AA)
        cv.imshow(title, view)
        # Reload with the new code whenever this file is saved.
        if camera and saved_change(started):
            print("bill.py changed, reloading", flush=True)
            camera.release()
            os.execv(sys.executable, [sys.executable, *sys.argv])
        # 4. Keys.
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
            anchor = outline = saved = lost = None
        if key == ord("v"):
            # Collect photos of one scene from several positions for COLMAP.
            folder = Path(__file__).with_name("captures")
            folder.mkdir(exist_ok=True)
            file = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() // 1000000 % 1000:03}.png"
            print("Saved" if cv.imwrite(str(file), raw) else "Could not save", file, flush=True)
        if key == ord("3"):
            from compare import show_frame  # loaded on demand, compare.py imports this file
            if not show_frame(raw):
                print("No clear bill in this frame", flush=True)
    if camera:
        camera.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).with_name("ruler.jpg")))
