"""Find a clicked object again after it was picked up and put back, by its color and outline."""
import cv2 as cv
import numpy as np
from tracker import size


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
