from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession(str(Path(__file__).with_name("depth.onnx")))


def preview(frame):
    h, w = frame.shape[:2]
    # The transformer uses 14-pixel patches.
    dims = tuple(14 * max(1, round(21 * side / max(w, h))) for side in (w, h))
    rgb = cv.resize(frame, dims)[:, :, ::-1] / 255
    pixels = (rgb - [.485, .456, .406]) / [.229, .224, .225]
    depth = model.run(None, {"pixel_values": pixels.transpose(2, 0, 1)[None].astype("f")})[0][0]
    gray = cv.normalize(depth, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    view = cv.resize(frame, (560, round(560 * h / w)))
    colors = cv.applyColorMap(cv.resize(gray, view.shape[1::-1]), cv.COLORMAP_INFERNO)
    cv.rectangle(colors, (0, 0), (560, 32), (20, 20, 20), -1)
    cv.putText(colors, "Relative depth    Yellow = near    Dark = far", (10, 22), 0, .6, (255, 255, 255), 1, cv.LINE_AA)
    return np.hstack((view, colors))
