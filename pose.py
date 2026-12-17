from pathlib import Path
import cv2 as cv
import numpy as np

grid = np.zeros((54, 3), np.float32)
grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
profile = Path(__file__).with_name("camera.npz")


def calibrate(views, resolution):
    return cv.calibrateCamera([grid] * len(views), views, resolution, None, None,
                              flags=cv.CALIB_FIX_K3)[:3]


def pose(corners, size, K):
    # Center the model so translation points to the middle of the bill.
    xyz = np.float64([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]]) * [*size, 0] / 2
    ok, r, t = cv.solvePnP(xyz, corners, K, None, flags=cv.SOLVEPNP_EPNP)
    if not ok or t[2, 0] <= 0:
        return
    r, t = cv.solvePnPRefineLM(xyz, corners, K, None, r, t)
    projected = cv.projectPoints(xyz, r, t, K, None)[0][:, 0]
    if t[2, 0] > 0 and np.max(np.linalg.norm(projected - corners, axis=1)) < 5:
        normal_z = cv.Rodrigues(r)[0][2, 2]
        return np.degrees(np.arccos(min(1, abs(normal_z)))), cv.norm(t)
