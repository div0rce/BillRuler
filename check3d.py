"""Verify recon.py on a rendered scene where every true length is known.

These are code checks on drawn images, not results for real photos.
"""
import tempfile

import cv2 as cv
import numpy as np

from bill import detect, measure, size
from recon import Scene, choose, colmap, da3, dense_scene, desk_objects, network_size, reconstruct, similarity, vggt

rng = np.random.default_rng(472)
K = np.array([[1100., 0, 600], [0, 1100, 450], [0, 0, 1]])
HEIGHT = 2.5  # inches, top of the raised box


def texture(w, h):
    """Random blotches at several sizes, so SIFT has something to match."""
    layers = [cv.resize(rng.uniform(0, 255, (max(2, h // s), max(2, w // s))).astype("f"), (w, h)) for s in (4, 10, 30)]
    return cv.cvtColor(np.uint8(sum(layers) / 3), cv.COLOR_GRAY2BGR)


DPI = 60
dollar = cv.imread("dollar.jpg")
table = texture(20 * DPI, 16 * DPI)
bx, by = 4, 9  # top left of the bill on the table, inches
w, h = (size * DPI).astype(int)
table[by * DPI:by * DPI + h, bx * DPI:bx * DPI + w] = cv.resize(dollar, (int(w), int(h)), interpolation=cv.INTER_AREA)
box = np.float64([[11.5, 3, HEIGHT], [16.5, 3, HEIGHT], [16.5, 6, HEIGHT], [11.5, 6, HEIGHT]])
box_top = np.uint8(texture(5 * DPI, 3 * DPI) * [.35, .7, 1.])   # orange cardboard
wall_image = np.uint8(texture(5 * DPI, 150) * [.2, .4, .6])     # same, in shadow
on_top = np.float64([[12.25, 4.5, HEIGHT], [15.75, 4.5, HEIGHT]])
on_edge = np.float64([[11.6, 5.9, HEIGHT], [16.4, 5.9, HEIGHT]])


def look(eye, target=(10, 8, 0)):
    """World to camera pose. World z is up, x right and y toward the viewer."""
    forward = np.float64(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(forward, right), forward])
    return R, -R @ eye


def project(points, R, t):
    cam = np.float64(points) * [1, -1, 1] @ R.T + t
    return (cam / cam[:, 2:] @ K.T)[:, :2]


def draw(R, t):
    photo = np.full((900, 1200, 3), 90, np.uint8)
    flat = np.float64([[0, 0, 0], [20, 0, 0], [20, 16, 0], [0, 16, 0]])
    eye = -R.T @ t * [1, -1, 1]
    sides = []
    for i in range(4):  # the four walls of the box, farthest first so near ones cover them
        a, b = box[i], box[(i + 1) % 4]
        sides.append(np.array([a, b, b * [1, 1, 0], a * [1, 1, 0]]))
    sides.sort(key=lambda wall: -np.linalg.norm(wall.mean(0) - eye))
    walls = [(wall, wall_image) for wall in sides]
    for corners, image in [(flat, table), *walls, (box, box_top)]:
        ih, iw = image.shape[:2]
        H = cv.getPerspectiveTransform(np.float32([[0, 0], [iw, 0], [iw, ih], [0, ih]]), np.float32(project(corners, R, t)))
        warped = cv.warpPerspective(image, H, (1200, 900), flags=cv.INTER_AREA)
        mask = cv.warpPerspective(np.full((ih, iw), 255, np.uint8), H, (1200, 900))
        photo[mask > 128] = warped[mask > 128]
    return photo


def views():
    eyes = [(10 + 11 * np.sin(a), -8 - 11 * np.cos(a), 17) for a in np.radians([0, -40, -25, -12, 12, 25, 40, 55])]
    return [look(np.array(eye), (10, -8, 0)) for eye in eyes]


def main():
    # 1. The alignment recovers a known scale, rotation and shift.
    source = rng.normal(size=(40, 3))
    R = cv.Rodrigues(np.array([.3, -.5, .2]))[0]
    s, R2, t2 = similarity(source, 2.5 * source @ R.T + [1, 2, 3])
    assert np.isclose(s, 2.5) and np.allclose(R, R2) and np.allclose(t2, [1, 2, 3])
    assert network_size((1200, 900), 504) == (378, 504)

    poses = views()
    photos = [draw(*pose) for pose in poses]
    bill = detect(photos[0])
    assert bill is not None
    flat = project([[5, 13, 0], [15, 13, 0]], *poses[0])
    raised, true_raised = project(on_top, *poses[0]), 3.5

    # 2. A perfect depth map must give perfect lengths, on and above the table.
    R, t = poses[0]
    normal = R @ [0, 0, 1]
    v, u = np.mgrid[:900, :1200]
    rays = np.stack([(u - 600) / 1100, (v - 450) / 1100, np.ones_like(u)], -1)
    depth = (normal @ t) / (rays @ normal)
    top = (normal @ (t + R @ [0, 0, HEIGHT])) / (rays @ normal)
    inside = cv.fillConvexPoly(np.zeros((900, 1200), np.uint8), project(box, R, t).round().astype(int), 1) > 0
    depth[inside] = top[inside]
    exact = dense_scene("exact", .37 * depth, K, photos[0].shape).align(bill[0])
    print(f"perfect depth: flat {exact.length(flat):.2f} (true 10), raised {exact.length(raised):.2f} "
          f"(true {true_raised:.2f}), height {exact.inches(raised)[:, 2].mean():.2f} (true {HEIGHT})")
    assert abs(exact.length(flat) - 10) < .15 and abs(exact.length(raised) - true_raised) < .15
    assert np.allclose(exact.inches(raised)[:, 2], HEIGHT, atol=.15)

    # With perfect depth the box is the only object found, at its true 5 x 3 x 2.5.
    items = desk_objects(photos[0], bill, exact)
    print("desk, perfect depth:", [np.round(item[2:], 2).tolist() for item in items])
    assert len(items) == 1 and np.allclose(items[0][2:], [5, 3, HEIGHT], atol=.25)

    # 3. The homography is right on the table and wrong above it, which is the point.
    print(f"homography: flat {measure(bill, flat)[0]:.2f}, raised {measure(bill, raised)[0]:.2f}")
    assert abs(measure(bill, flat)[0] - 10) < .2 and measure(bill, raised)[0] > true_raised * 1.08

    # 4. COLMAP rebuilds the scene from the drawn photos alone.
    sfm = colmap(photos).align(bill[0])
    print(f"{sfm.name}: flat {sfm.length(flat):.2f}, raised {sfm.length(raised):.2f}, "
          f"height {sfm.inches(raised)[:, 2].mean():.2f}, focal {sfm.K[0, 0]:.0f} (true 1100)")
    assert abs(sfm.length(flat) - 10) < .3 and abs(sfm.length(raised) - true_raised) < .3
    assert np.allclose(sfm.inches(raised)[:, 2], HEIGHT, atol=.3)

    # Known limit: at an edge, the nearest sparse points can belong to the table.
    edge = project(on_edge, *poses[0])
    print(f"{sfm.name}: at the box edge {sfm.length(edge):.2f} (true 4.80), height {sfm.inches(edge)[:, 2].round(2)}")

    # The self-check keeps the homography on the table and drops it on the box, and
    # its predicted error matches the homography's real error there.
    answer, source, miss = choose(measure(bill, flat)[0], [sfm], flat)
    assert source == "Homography" and abs(answer - 10) < .2 and miss < .02
    answer, source, miss = choose(measure(bill, raised)[0], [sfm], raised)
    actual = measure(bill, raised)[0] / true_raised - 1
    print(f"self-check on the box: picks {source}, predicts {miss:.1%} flat error, actual {actual:.1%}")
    assert source == sfm.name and abs(answer - 3.5) < .1 and abs(miss - actual) < .02

    # 5. DA3 runs and returns usable numbers. Its accuracy is reported, not asserted.
    for scene in (da3(photos[:1]), da3(photos)):
        scene.align(bill[0])
        print(f"{scene.name}: flat {scene.length(flat):.2f}, raised {scene.length(raised):.2f}, "
              f"height {scene.inches(raised)[:, 2].mean():.2f}, bill fit {scene.error:.2f} in")
        assert np.isfinite(scene.length(flat)) and scene.scale > 0
        print("   desk:", [np.round(item[2:], 2).tolist() for item in desk_objects(photos[0], bill, scene)])

    # 6. One photo is too few for COLMAP, and that must not stop the others.
    found = dict(reconstruct(photos[:1], bill))
    assert isinstance(found["DA3"], Scene) and "at least 3" in found["COLMAP"]

    # 7. The file format written by the VGGT notebook loads and measures correctly.
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/vggt.npz"
        small = np.diag([518 / 1200, 392 / 900, 1])
        np.savez(path, names=["a.jpg", "b.jpg"], K=[np.eye(3), small @ K],
                 depth=[np.ones((392, 518)), cv.resize(.2 * depth, (518, 392))])
        loaded = vggt(path, photos[0], "b.jpg").align(bill[0])
        assert abs(loaded.length(flat) - 10) < .15 and abs(loaded.length(raised) - true_raised) < .15
    print("All 3D checks passed")


if __name__ == "__main__":
    main()
