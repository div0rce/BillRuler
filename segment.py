"""Click an object on the table, get its outline and its size in mm, with MobileSAM (Apache 2.0).

Three steps: 1. the encoder network looks at the whole photo. 2. the decoder network turns the
click into three guesses: a small part, a bigger part, the whole object. 3. keep the biggest good guess.
MobileSAM: Zhang et al., 2023, github.com/ChaoningZhang/MobileSAM
"""
from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 2  # leave the other cores to the camera
encoder, decoder = (ort.InferenceSession(str(Path(__file__).with_name("models") / f"mobilesam_{part}.onnx"),
                    options, providers=['CPUExecutionProvider']) for part in ("encoder", "decoder"))
SIDE = 1024  # the network always sees a 1024 x 1024 picture


def guesses(photo, click):
    """Three (score, mask) pairs for the thing under the click."""
    h, w = photo.shape[:2]
    scale = SIDE / max(h, w)
    small = cv.resize(cv.cvtColor(photo, cv.COLOR_BGR2RGB), (round(w*scale), round(h*scale)))
    # Same brightness scaling as in training. Black fills the rest of the square.
    canvas = np.zeros((SIDE, SIDE, 3), np.float32)
    canvas[:small.shape[0], :small.shape[1]] = (small/255 - (.485, .456, .406)) / (.229, .224, .225)
    features, places = encoder.run(None, {'pixel_values': canvas.transpose(2, 0, 1)[None]})
    point = np.float32(click).reshape(1, 1, 1, 2) * scale
    scores, maps = decoder.run(None, {'image_embeddings': features, 'image_positional_embeddings': places,
                                      'input_points': point, 'input_labels': np.ones((1, 1, 1), np.int64)})
    for score, small_map in zip(scores[0, 0], maps[0, 0]):
        # Enlarge the 256 x 256 map, cut off the black part, go back to photo size. Above 0 is object.
        big = cv.resize(small_map, (SIDE, SIDE))[:small.shape[0], :small.shape[1]]
        yield float(score), np.uint8(cv.resize(big, (w, h)) > 0)


def outline(photo, click):
    """Outline in pixels (N x 2) of the object under the click, or None if not sure."""
    h, w = photo.shape[:2]
    x, y = int(click[0]), int(click[1])
    if not (0 <= x < w and 0 <= y < h):
        return
    good = []
    for score, mask in guesses(photo, click):
        # A guess can hold two objects of the same kind. Keep only the piece under the click.
        _, pieces = cv.connectedComponents(mask)
        if not pieces[y, x]:
            continue
        piece = np.uint8(pieces == pieces[y, x])
        left, top, wide, high = cv.boundingRect(piece)
        cut = min(left, top, w-left-wide, h-top-high) <= 1  # runs out of the photo
        good.append((score, piece.sum(), cut or piece.mean() > .4, piece))
    if not good:
        return
    # The best guess is the bare table, or an object we cannot see all of.
    best = max(good, key=lambda g: g[0])
    if best[2]:
        return
    # A part (the portrait on a bill) often scores like the whole, so take the biggest close one.
    whole = max((g for g in good if not g[2] and g[0] > best[0] - .1), key=lambda g: g[1])[3]
    contours, _ = cv.findContours(whole, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    return np.float32(max(contours, key=cv.contourArea)[:, 0])


def measure_object(photo, click, H):
    """(box corners in mm, length, width, outline in mm) of the clicked object, or None if not sure.

    H maps the table to mm. Anything above the table is nearer to the camera, so it measures too big.
    """
    edge = outline(photo, click)
    if edge is None or len(edge) < 12:
        return
    flat = cv.perspectiveTransform(edge[None], np.float64(H))[0]
    rect = cv.minAreaRect(flat)
    length, width = max(rect[1]), min(rect[1])
    return cv.boxPoints(rect), length, width, flat


def check():
    """Draw a table seen at a tilt with objects of known size, click them, compare."""
    noise = np.random.default_rng(0)
    # The table at 4 pixels per mm, with a grain.
    table = cv.resize(noise.normal(0, 9, (520, 40, 1)).astype('f'), (1600, 1040))[..., None] + (85, 125, 165)
    table = np.uint8(np.clip(table + noise.normal(0, 3, table.shape), 0, 255))
    cv.fillPoly(table, [np.int32(cv.boxPoints(((320, 260), (85.6*4, 53.98*4), 12)))], (185, 175, 170))
    cv.fillPoly(table, [np.int32(cv.boxPoints(((1100, 700), (140*4, 9*4), -25)))], (50, 35, 30))
    bill = cv.imread(str(Path(__file__).with_name("dollar.jpg")))
    bill = cv.resize(bill, (round(155.96*4), round(66.29*4)), interpolation=cv.INTER_AREA)
    table[100:100+bill.shape[0], 850:850+bill.shape[1]] = bill
    M = cv.getPerspectiveTransform(np.float32([(0, 0), (1600, 0), (1600, 1040), (0, 1040)]),
                                   np.float32([(60, 0), (740, 0), (800, 450), (0, 450)]))
    photo = cv.warpPerspective(table, M, (800, 450), flags=cv.INTER_AREA, borderValue=(85, 125, 165))
    cv.rectangle(photo, (0, 250), (90, 360), (120, 60, 40), -1)  # an object cut off by the left side
    H = np.linalg.inv(M @ np.diag([4., 4, 1]))
    see = lambda x, y: cv.perspectiveTransform(np.float32([[(x, y)]]), M)[0, 0]
    for name, length, width, clicks in (("card", 85.6, 53.98, [(320, 260), (220, 220), (430, 310)]),
                                        ("pen", 140, 9, [(1100, 700), (1000, 747)]),
                                        ("bill", 155.96, 66.29, [(1162, 232), (900, 300), (1300, 150)])):
        for click in clicks:
            found = measure_object(photo, see(*click), H)
            assert found, name
            print(f"{name}: {found[1]:.1f} x {found[2]:.1f} mm, really {length} x {width}")
            assert abs(found[1] - length) < 3 and abs(found[2] - width) < 3, name
            assert found[0].shape == (4, 2) and cv.pointPolygonTest(found[0], np.float64(click)/4, False) > 0
    assert measure_object(photo, see(700, 850), H) is None, "bare table"
    assert measure_object(photo, (45, 300), H) is None, "cut off by the photo"
    assert measure_object(photo, (900, 100), H) is None, "click outside the photo"
    assert measure_object(np.zeros((450, 800, 3), np.uint8), (400, 200), H) is None, "black photo"
    print("segment.py: all checks passed")


if __name__ == "__main__":
    check()
