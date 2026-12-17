import sys
from pathlib import Path
import cv2 as cv
import numpy as np

size = np.float32([6.14, 2.61])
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
    corners = cv.perspectiveTransform(np.float32([[[0, 0], [1, 0], [1, 1], [0, 1]]]) * size, H)[0]
    if cv.isContourConvex(corners):
        return np.linalg.inv(H), corners


def measure(detection, clicks):
    inverse, corners = detection
    a, b = cv.perspectiveTransform(np.float32([clicks]), inverse)[0]
    baseline = cv.norm(np.subtract(*clicks).astype(float)) * size[0] / cv.norm(corners[1] - corners[0])
    return cv.norm(a - b), baseline


def show(photo):
    scale = min(1, 800 / max(photo.shape[:2]))
    photo = cv.resize(photo, (0, 0), fx=scale, fy=scale)
    result = detect(photo)
    if result is None:
        cv.putText(photo, "No bill found", (15, 35), 0, 0.8, (0, 0, 255), 2)
    else:
        cv.polylines(photo, [result[1].astype(int)], True, (60, 220, 60), 2)
    clicks = []

    def click(event, x, y, flags, data):
        if event != cv.EVENT_LBUTTONDOWN or result is None:
            return
        if len(clicks) == 2:
            clicks.clear()
        clicks.append((x, y))
        view = photo.copy()
        cv.line(view, clicks[0], clicks[-1], (0, 100, 255), 4)
        if len(clicks) == 2:
            length, _ = measure(result, clicks)
            cv.rectangle(view, (0, 0), (310, 46), (25, 25, 25), -1)
            cv.putText(view, f"{length:.2f} in / {length*2.54:.2f} cm", (12, 31), 0, .8, (255, 255, 255), 2)
        cv.imshow("BillRuler", view)

    cv.imshow("BillRuler", photo)
    cv.setMouseCallback("BillRuler", click)
    while cv.waitKey(50) not in (27, ord("q")) and cv.getWindowProperty("BillRuler", cv.WND_PROP_VISIBLE) > 0:
        pass
    cv.destroyAllWindows()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("ruler.jpg"))
    if path == "camera":
        from depth import preview
        camera = cv.VideoCapture(0)
        while True:
            ok, photo = camera.read()
            if not ok:
                sys.exit("Cannot open camera")
            cv.imshow("Space to capture", preview(photo))
            key = cv.waitKey(20)
            if key in (27, ord("q")) or cv.getWindowProperty("Space to capture", cv.WND_PROP_VISIBLE) < 1:
                sys.exit()
            if key == 32:
                break
        camera.release()
        cv.destroyAllWindows()
    else:
        photo = cv.imread(path)
        if photo is None:
            sys.exit("Cannot read photo")
    show(photo)
