"""3D measuring: COLMAP (classical) against DA3 and VGGT (feed-forward).

Every method answers the same question, "how far away is this pixel?", in its
own unknown units. The bill has a known size, so it converts those units to
inches. Unlike the homography, none of this assumes the object is flat.
"""
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from bill import objects, size

MODEL = Path(__file__).with_name("models") / "model.onnx"


class Scene:
    """One photo's 3D reconstruction, expressed in inches relative to the bill."""

    def __init__(self, name, K, depth_at, pixels, distortion=None):
        self.name = name
        self.K = np.float64(K)          # 3x3 camera matrix in photo pixels
        self.depth_at = depth_at        # function: Nx2 pixels -> N depths
        self.pixels = np.float64(pixels)  # pixels to draw in the point cloud
        self.distortion = distortion    # lens distortion, only COLMAP finds one
        self.dense = False              # True when every pixel has its own depth
        self.scale, self.R, self.t, self.error = 1., np.eye(3), np.zeros(3), np.inf

    def lift(self, pixels):
        """Pixels -> 3D camera coordinates: X = depth * K^-1 [u, v, 1]."""
        pixels = np.float64(pixels).reshape(-1, 1, 2)
        rays = cv.undistortPoints(pixels, self.K, self.distortion)[:, 0]
        return np.c_[rays, np.ones(len(rays))] * self.depth_at(pixels[:, 0])[:, None]

    def align(self, pixel_to_inch):
        """Find the scale, rotation and shift that put the bill where it belongs."""
        # A grid over the bill, so one bad depth cannot decide the scale.
        # It stays inside the edge, where depth maps blur into the table.
        x, y = np.meshgrid(np.linspace(.08, .92, 13), np.linspace(.12, .88, 7))
        world = np.c_[x.ravel(), y.ravel()] * size
        pixels = cv.perspectiveTransform(world[None], np.linalg.inv(pixel_to_inch))[0]
        self.scale, self.R, self.t = similarity(self.lift(pixels), np.c_[world, 0 * world[:, 0]])
        # RMS distance between the aligned 3D bill and a perfect flat bill.
        self.error = np.sqrt(np.mean(np.sum((self.inches(pixels)[:, :2] - world) ** 2, axis=1)
                                     + self.inches(pixels)[:, 2] ** 2))
        return self

    def inches(self, pixels):
        """Pixels -> (x, y, z) in inches. The bill is z = 0 and up is positive."""
        moved = self.scale * self.lift(pixels) @ self.R.T + self.t
        return moved * [1, 1, -1]  # bill x is right and y is down, so z points down

    def length(self, clicks):
        a, b = self.inches(clicks)
        return np.linalg.norm(a - b)

    def flat_error(self, clicks):
        """Predict how wrong the homography is, as a fraction, for these points.

        Similar triangles: a point at height h under a camera at height c looks
        c / (c - h) times too big when you pretend it lies on the table.
        """
        camera = -self.t[2]  # the camera is the origin, so t is its place in inches
        height = self.inches(clicks)[:, 2]
        return np.max(np.abs(height / np.maximum(camera - height, 1e-6)))


def choose(homography, scenes, clicks, tolerance=.05):
    """Pick the reading to trust. Returns (inches, source, predicted flat error).

    The homography is the most precise method while its flat assumption holds, so
    keep it until 3D predicts that it misses the project's 5% target. Every 3D
    method must reproduce the bill, so trust the one that does that best.
    """
    if not scenes:
        return homography, "Homography", None
    best = min(scenes, key=lambda scene: scene.error)
    miss = best.flat_error(clicks)
    if miss <= tolerance:
        return homography, "Homography", miss
    return best.length(clicks), best.name, miss


def similarity(source, target):
    """Umeyama's closed form: scale s, rotation R, shift t with target = s R source + t."""
    a, b = source.mean(0), target.mean(0)
    U, D, Vt = np.linalg.svd((target - b).T @ (source - a) / len(source))
    flip = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])  # no mirror images
    R = U @ flip @ Vt
    scale = np.trace(np.diag(D) @ flip) / np.mean(np.sum((source - a) ** 2, axis=1))
    return scale, R, b - scale * R @ a


def dense_scene(name, depth, K, shape):
    """Wrap a network's small depth map so it accepts full-size photo pixels."""
    h, w = shape[:2]
    rows, cols = depth.shape
    ratio = np.array([cols / w, rows / h])
    K = np.diag([1 / ratio[0], 1 / ratio[1], 1]) @ K  # focal length and center in photo pixels

    def depth_at(pixels):
        # Pixel centers sit at half-integers when an image is resized.
        at = np.float32((pixels + .5) * ratio - .5)
        # cv.remap accepts at most 32767 rows, so look them up in chunks.
        parts = [cv.remap(np.float32(depth), part[:, :1], part[:, 1:], cv.INTER_LINEAR,
                          borderMode=cv.BORDER_REPLICATE)[:, 0]
                 for part in np.array_split(at, len(at) // 30000 + 1)]
        return np.concatenate(parts).astype(float)

    # One cloud point for every second photo pixel, so print stays readable in 3D.
    step = max(2, round(max(h, w) / 600))
    v, u = np.mgrid[step:h - step:step, step:w - step:step]
    pixels = np.c_[u.ravel(), v.ravel()]
    # Networks smear depth across object edges. Hide those points from the cloud.
    slope = cv.morphologyEx(np.float32(depth), cv.MORPH_GRADIENT, np.ones((3, 3))) / depth
    smeared = cv.resize(slope, (w, h), interpolation=cv.INTER_LINEAR)[v, u].ravel() > .03
    scene = Scene(name, K, depth_at, pixels[~smeared])
    scene.dense = True
    return scene


def network_size(shape, longest, patch=14):
    """Closest (width, height) whose sides are multiples of the 14 pixel patch."""
    h, w = shape[:2]
    return tuple(max(patch, round(n * longest / max(h, w) / patch) * patch) for n in (w, h))


@lru_cache(maxsize=1)
def da3_session():
    import onnxruntime as ort
    if not MODEL.exists():
        raise RuntimeError("DA3 weights missing. See README for the download command")
    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def da3(photos, longest=504):
    """Depth Anything 3 Small. The first photo is the one being measured."""
    shape = network_size(photos[0].shape, longest)
    batch = []
    for photo in photos:
        rgb = cv.cvtColor(cv.resize(photo, shape, interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
        # ImageNet mean and standard deviation, as the network was trained with.
        batch.append((rgb / 255. - [.485, .456, .406]) / [.229, .224, .225])
    pixels = np.float32(batch).transpose(0, 3, 1, 2)[None]  # 1 x views x RGB x H x W
    depth, K = da3_session().run(["predicted_depth", "intrinsics"], {"pixel_values": pixels})
    return dense_scene(f"DA3 ({len(photos)} view)", depth[0, 0], K[0, 0], photos[0].shape)


def vggt(path, photo, name):
    """Load VGGT output made by vggt_colab.ipynb. The model is too big for this Mac."""
    with np.load(path) as saved:
        names = [str(n) for n in saved["names"]]
        if name not in names:
            raise RuntimeError(f"{name} is not in {Path(path).name}. Run the notebook on these photos")
        i = names.index(name)
        depth, K = saved["depth"][i], saved["K"][i]
    h, w = photo.shape[:2]
    if abs(depth.shape[1] / depth.shape[0] - w / h) > .06:
        raise RuntimeError("VGGT output has a different shape than this photo")
    return dense_scene(f"VGGT ({len(names)} view)", depth, K, photo.shape)


def colmap(photos):
    """Structure from motion: SIFT matches -> camera poses -> triangulated points."""
    import pycolmap
    pycolmap.logging.minloglevel = 2  # errors only
    if len(photos) < 3:
        raise RuntimeError("COLMAP needs at least 3 photos from different positions")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        images = folder / "images"
        images.mkdir()
        for i, photo in enumerate(photos):
            cv.imwrite(str(images / f"{i:03}.png"), photo)
        database = folder / "database.db"
        # All photos share one camera, which makes its focal length easier to solve.
        pycolmap.extract_features(database, images, camera_mode=pycolmap.CameraMode.SINGLE)
        # A table is one big plane. By default COLMAP fits a single homography to it
        # and throws away matches on anything raised, so ask for several models.
        verify = pycolmap.TwoViewGeometryOptions()
        verify.multiple_models = True
        pycolmap.match_exhaustive(database, verification_options=verify)
        maps = pycolmap.incremental_mapping(database, images, folder)
        # Keep the largest model that contains the photo being measured.
        models = [(m.num_points3D(), m, i) for m in maps.values()
                  for i in m.images.values() if i.name == "000.png" and i.has_pose]
        if not models:
            raise RuntimeError("COLMAP could not place the first photo")
        _, model, image = max(models, key=lambda found: found[0])
        camera = image.camera
        seen = [p for p in image.points2D if p.has_point3D()]
        pixels = np.array([p.xy for p in seen]) - .5  # COLMAP puts pixel centers at .5
        pose = image.cam_from_world()
        depth = np.array([(pose * model.points3D[p.point3D_id].xyz)[2] for p in seen])
        K = camera.calibration_matrix()
        K[:2, 2] -= .5
        # SIMPLE_RADIAL is f, cx, cy, k, and OpenCV calls that k "k1".
        distortion = np.array([camera.params[3], 0, 0, 0.])
        registered = model.num_reg_images()
    keep = depth > 0
    name = f"COLMAP ({registered}/{len(photos)} placed)"
    return Scene(name, K, nearby_depth(pixels[keep], depth[keep]), pixels[keep], distortion)


def nearby_depth(points, depth, count=16):
    """Fill the gaps between sparse points by fitting a plane to the closest ones."""
    if len(points) < count:
        raise RuntimeError("COLMAP found too few points. Add texture or more overlap")

    def depth_at(pixels):
        answers = []
        for pixel in pixels:
            near = np.argsort(np.sum((points - pixel) ** 2, axis=1))[:count]
            # On any flat patch, 1/depth is a linear function of pixel position.
            A = np.c_[points[near] - pixel, np.ones(count)]
            b = 1 / depth[near]
            weight = np.ones(count)
            for _ in range(8):  # reweighting lets bad triangulations fade out
                fit = np.linalg.lstsq(A * weight[:, None], b * weight, rcond=None)[0]
                miss = np.abs(A @ fit - b)
                weight = 1 / np.sqrt(miss + 1e-4 * np.median(b))
            answers.append(1 / max(fit[2], 1e-9))
        return np.array(answers)
    # ponytail: assumes the area near a click is flat. Dense stereo needs CUDA.
    return depth_at


def desk_objects(photo, bill, scene, lowest=.4, step=4):
    """Measure everything on the desk without any clicks.

    Returns a list of (outline in pixels, 3D box corners in inches, length, width,
    height). Raised things come from the height map. Flat rectangles, such as a
    card or a sheet of paper, have no height to see, so they come from their edges.
    """
    h, w = photo.shape[:2]
    v, u = np.mgrid[0:h:step, 0:w:step]
    xyz = scene.inches(np.c_[u.ravel(), v.ravel()])
    # The bill is small, so a tiny tilt error there grows across the desk. Fit the
    # desk itself as z = ax + by + c, letting points far from that plane fade out.
    A = np.c_[xyz[:, :2], np.ones(len(xyz))]
    near = np.linalg.norm(xyz[:, :2] - size / 2, axis=1) < 24  # ignore the far background
    weight = near * np.exp(-(xyz[:, 2] / 1.) ** 2)
    for _ in range(15):
        desk = np.linalg.lstsq(A * weight[:, None], xyz[:, 2] * weight, rcond=None)[0]
        weight = near * np.exp(-((xyz[:, 2] - A @ desk) / .3) ** 2)
    height = (xyz[:, 2] - A @ desk).reshape(u.shape)

    raised = np.uint8((height > lowest) & near.reshape(u.shape))
    raised = cv.morphologyEx(raised, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(raised)
    bill_mask = np.zeros(u.shape, np.uint8)
    cv.fillConvexPoly(bill_mask, (bill[1] / step).round().astype(np.int32), 1)
    found, taken = [], np.zeros(u.shape, np.uint8)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        blob = labels == i
        if area < 60 or np.any(blob & (bill_mask > 0)):
            continue
        taken |= np.uint8(blob)
        if x == 0 or y == 0 or x + bw == u.shape[1] or y + bh == u.shape[0]:
            continue  # cut off by the photo, so its size is unknown
        points, z = xyz[blob.ravel()], height[blob]
        # Depth smears at edges, so drop the farthest few points before fitting.
        rect = cv.minAreaRect(np.float32(points[:, :2]))
        turn = cv.transform(np.float32(points[None, :, :2]), cv.getRotationMatrix2D((0, 0), rect[2], 1))[0]
        low, high = np.percentile(turn, [1, 99], axis=0)
        base = np.float32([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])
        base = cv.transform(base[None], cv.getRotationMatrix2D((0, 0), -rect[2], 1))[0]
        top = np.percentile(z, 90)
        ground = np.c_[base, np.ones(4)] @ desk
        corners = np.vstack([np.c_[base, ground], np.c_[base, ground + top]])
        width, length = sorted(high - low)
        outline = max(cv.findContours(np.uint8(blob), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
        found.append((outline[:, 0] * step, corners, length, width, top))
    for box, length, width in objects(photo, bill):
        outline = cv.perspectiveTransform(np.float32(box)[None], np.linalg.inv(bill[0]))[0]
        mask = np.zeros(u.shape, np.uint8)
        cv.fillConvexPoly(mask, (outline / step).round().astype(np.int32), 1)
        if mask.any() and np.mean(taken[mask > 0]) < .2:  # not already found as raised
            corners = np.vstack([np.c_[box, np.zeros(4)]] * 2)
            found.append((outline.round().astype(int), corners, length, width, 0.))
    return sorted(found, key=lambda item: -item[2] * item[3])


def reconstruct(photos, bill, vggt_path=None, name=""):
    """Run every available method, fastest first, yielding (method, scene or reason)."""
    jobs = {"DA3": lambda: da3(photos[:1])}
    if len(photos) > 1:
        # ponytail: 8 views keeps memory and time sane on an 8 GB Mac.
        jobs["DA3 multi-view"] = lambda: da3(photos[:8])
    if vggt_path and Path(vggt_path).exists():
        jobs["VGGT"] = lambda: vggt(vggt_path, photos[0], name)
    jobs["COLMAP"] = lambda: colmap(photos)
    for method, job in jobs.items():
        try:
            yield method, job().align(bill[0])
        except (RuntimeError, ValueError, KeyError, cv.error, np.linalg.LinAlgError) as problem:
            yield method, str(problem)
