"""Calibrate the webcam with a checkerboard, then report the bill's tilt and distance."""
from pathlib import Path
import cv2 as cv
import numpy as np

# The 9 x 6 inner corners of the checkerboard, measured in squares.
grid = np.zeros((54, 3), np.float32)
grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
profile = Path(__file__).with_name("camera.npz")


def calibrate(views, resolution):
    """Checkerboard corners from many views -> (pixel error, K, lens distortion)."""
    return cv.calibrateCamera([grid] * len(views), views, resolution, None, None,
                              flags=cv.CALIB_FIX_K3)[:3]


def pose(corners, size, K):
    """Four bill corners in pixels -> (tilt in degrees, distance in inches), or None."""
    # Center the model so translation points to the middle of the bill.
    xyz = np.float64([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]]) * [*size, 0] / 2
    # EPnP gives a first answer, then Levenberg-Marquardt refines it.
    ok, r, t = cv.solvePnP(xyz, corners, K, None, flags=cv.SOLVEPNP_EPNP)
    if not ok or t[2, 0] <= 0:
        return
    r, t = cv.solvePnPRefineLM(xyz, corners, K, None, r, t)
    # Draw the corners back with that pose. Reject it if any misses by 5 pixels.
    projected = cv.projectPoints(xyz, r, t, K, None)[0][:, 0]
    if t[2, 0] > 0 and np.max(np.linalg.norm(projected - corners, axis=1)) < 5:
        # Tilt is the angle between the bill's normal and the camera's axis.
        normal_z = cv.Rodrigues(r)[0][2, 2]
        return np.degrees(np.arccos(min(1, abs(normal_z)))), cv.norm(t)


def experiment():
    """Webcam loop: capture 10 checkerboard views, then show live tilt and distance."""
    from bill import detect, size, sys
    camera = cv.VideoCapture(0)
    views = []
    K = None
    message = "C: capture checkerboard   Space: measure   Q: quit"
    while True:
        ok, raw = camera.read()
        if not ok:
            sys.exit("Cannot open camera")
        h, w = raw.shape[:2]
        resolution = (800, round(800 * h / w))
        frame = cv.resize(raw, resolution)
        if K is None and profile.exists():
            # Reuse a saved calibration only for the same camera resolution.
            with np.load(profile) as saved:
                if tuple(saved["shape"]) == (h, w):
                    K, distortion = saved["K"], saved["distortion"]
        photo = cv.undistort(frame, K, distortion) if K is not None and not views else frame
        view = photo.copy()
        label = message
        if K is not None and not views:
            result = detect(photo)
            label = "Calibrated   Show bill   C: recalibrate   Space: measure"
            if result:
                corners = result[1]
                cv.polylines(view, [corners.astype(int)], True, (60, 220, 60), 2)
                estimate = pose(corners, size, K)
                label = "Pose uncertain - flatten bill or move closer"
                if estimate:
                    tilt, distance = estimate
                    label = f"Tilt {tilt:.1f} deg    Camera to center {distance:.1f} in    Space: measure"
        cv.rectangle(view, (0, 0), (800, 36), (20, 20, 20), -1)
        cv.putText(view, label, (10, 25), 0, .62, (255, 255, 255), 1, cv.LINE_AA)
        cv.imshow("Webcam", view)
        key = cv.waitKey(10)
        if key in (27, ord("q")) or cv.getWindowProperty("Webcam", cv.WND_PROP_VISIBLE) < 1:
            sys.exit()
        if key == 32:
            camera.release()
            cv.destroyAllWindows()
            cv.imshow("Corrected capture", photo)
            cv.waitKey(0)
            return
        if key == ord("c"):
            found, points = cv.findChessboardCornersSB(frame, (9, 6))
            if not found:
                message = "Board missing - show all squares and press C"
                continue
            # Near-identical views teach the calibration nothing new.
            if any(np.mean(np.linalg.norm(points - v, axis=2)) < 15 for v in views):
                message = "Change board angle or position and press C"
                continue
            views.append(points)
            message = f"{len(views)}/10   Move and tilt board, then press C"
            if len(views) == 10:
                error, matrix, dist = calibrate(views, resolution)
                views.clear()
                if error < 1 and 200 < matrix[0, 0] < 3000:
                    K, distortion = matrix, dist
                    np.savez(profile, K=K, distortion=dist, shape=(h, w))
                else:
                    message = "Calibration failed - retry with varied angles"


if __name__ == "__main__":
    experiment()
