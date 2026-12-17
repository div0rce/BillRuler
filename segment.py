"""Click an object or paint over it, get its outline and its size in mm, with MobileSAM (Apache 2.0).

Three steps: 1. the encoder network looks at the whole photo. 2. the decoder network turns the
click into three guesses: a small part, a bigger part, the whole object. 3. keep the biggest good guess.
MobileSAM: Zhang et al., 2023, github.com/ChaoningZhang/MobileSAM
"""
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 2  # leave the other cores to the camera
encoder, decoder = (ort.InferenceSession(str(Path(__file__).with_name("models") / f"mobilesam_{part}.onnx"),
                    options, providers=['CPUExecutionProvider']) for part in ("encoder", "decoder"))
SIDE = 1024  # the network always sees a 1024 x 1024 picture


def guesses(photo, clicks):
    """Three (score, mask) pairs for the thing under the clicks."""
    h, w = photo.shape[:2]
    scale = SIDE / max(h, w)
    small = cv.resize(cv.cvtColor(photo, cv.COLOR_BGR2RGB), (round(w*scale), round(h*scale)))
    # Same brightness scaling as in training. Black fills the rest of the square.
    canvas = np.zeros((SIDE, SIDE, 3), np.float32)
    canvas[:small.shape[0], :small.shape[1]] = (small/255 - (.485, .456, .406)) / (.229, .224, .225)
    features, places = encoder.run(None, {'pixel_values': canvas.transpose(2, 0, 1)[None]})
    points = np.float32(clicks).reshape(1, 1, -1, 2) * scale
    scores, maps = decoder.run(None, {'image_embeddings': features, 'image_positional_embeddings': places,
                                      'input_points': points, 'input_labels': np.ones((1, 1, len(clicks)), np.int64)})
    for score, small_map in zip(scores[0, 0], maps[0, 0]):
        # Enlarge the 256 x 256 map, cut off the black part, go back to photo size. Above 0 is object.
        big = cv.resize(small_map, (SIDE, SIDE))[:small.shape[0], :small.shape[1]]
        yield float(score), np.uint8(cv.resize(big, (w, h)) > 0)


def find_object(photo, clicks):
    """Mask of the object under the click, or under all the clicks of a brush stroke. None if not sure."""
    h, w = photo.shape[:2]
    x, y = np.int32(clicks).T
    if min(x.min(), y.min()) < 0 or x.max() >= w or y.max() >= h:
        return
    good = []
    for score, mask in guesses(photo, clicks):
        # A guess can hold two objects of the same kind. Keep only the pieces under the clicks.
        _, pieces = cv.connectedComponents(mask)
        names, counts = np.unique(pieces[y, x], return_counts=True)
        names, counts = names[names > 0], counts[names > 0]  # 0 is everything outside the mask
        if counts.sum() < .6 * len(x):
            continue  # misses too much of the stroke
        piece = np.uint8(np.isin(pieces, names[counts > .1 * len(x)]))
        left, top, wide, high = cv.boundingRect(piece)
        cut = min(left, top, w-left-wide, h-top-high) <= 1  # runs out of the photo
        good.append((score * counts.sum() / len(x), piece.sum(), cut or piece.mean() > .4, piece))
    if not good:
        return
    # The best guess is the bare table, or an object we cannot see all of.
    best = max(good, key=lambda g: g[0])
    if best[2]:
        return
    # A part (the portrait on a bill) often scores like the whole, so take the biggest close one.
    return max((g for g in good if not g[2] and g[0] > best[0] - .1), key=lambda g: g[1])[3]


def measure_object(photo, clicks, result, depth=False):
    """Size of the object in mm: its outline and box on the table, length, width and height.

    Without depth, or for something flat, height is 0 and the homography gives the size. Something
    tall needs depth: its top is nearer to the camera, so the homography alone reads too much.
    """
    mask = find_object(photo, clicks)
    if mask is None or mask.sum() < 60:
        return
    edges, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    flat = cv.perspectiveTransform(np.float32(np.vstack(edges)).reshape(1, -1, 2), np.float64(result[0]))[0]
    rect, height = cv.minAreaRect(flat), 0
    if depth:
        from relief import solid  # loaded late, because the network takes a second to open
        rect, height = solid(photo, mask, result) or (rect, 0)
    outline = cv.perspectiveTransform(np.float32(max(edges, key=cv.contourArea)).reshape(1, -1, 2), np.float64(result[0]))[0]
    return SimpleNamespace(box=cv.boxPoints(rect), length=max(rect[1]), width=min(rect[1]), height=height, outline=outline)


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
            found = measure_object(photo, [see(*click)], [H])
            assert found, name
            print(f"{name}: {found.length:.1f} x {found.width:.1f} mm, really {length} x {width}")
            assert abs(found.length - length) < 3 and abs(found.width - width) < 3, name
            assert found.box.shape == (4, 2) and cv.pointPolygonTest(found.box, np.float64(click)/4, False) > 0
    assert measure_object(photo, [see(700, 850)], [H]) is None, "bare table"
    assert measure_object(photo, [(45, 300)], [H]) is None, "cut off by the photo"
    assert measure_object(photo, [(900, 100)], [H]) is None, "click outside the photo"
    assert measure_object(np.zeros((450, 800, 3), np.uint8), [(400, 200)], [H]) is None, "black photo"
    print("segment.py: all checks passed")


if __name__ == "__main__":
    check()
