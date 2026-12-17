# BillRuler

Measure real objects in a photo using a $1 bill as the ruler.

| File | What it does |
|---|---|
| `bill.py` | Finds the bill, measures flat objects, runs the live webcam view |
| `pose.py` | Camera calibration, then live tilt and distance with EPnP |
| `recon.py` | COLMAP, DA3 and VGGT, all converted to inches with the bill |
| `compare.py` | Every method on one line, with a 3D view you can turn |
| `vggt_colab.ipynb` | Runs VGGT on a Colab GPU and saves the result for `compare.py` |
| `check.py`, `check3d.py` | Tests with known answers |

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    mkdir -p models && cd models
    curl -LO https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx/model.onnx
    curl -LO https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx/model.onnx_data

The last two files are Depth Anything 3 Small (105 MB, Apache 2.0).

## Live webcam

Open `Webcam.command` to use the first camera named iPhone on this Mac, or run
`.venv/bin/python bill.py camera` for the default one. Lay the bill face up on the
same flat surface as the object, then click two points.

| Key | Action |
|---|---|
| Space | Pause or resume |
| A | Automatic boxes around rectangles |
| B | Overhead view. Press again to go back and click |
| 3 | Open this frame in the 3D comparison |
| V | Save a full photo to `captures/` |
| R | Clear the line |
| Q | Quit |

The line follows the object. Gray means tracking was lost and shows the last position.

## Comparing methods in 3D

    .venv/bin/python compare.py photo.jpg
    .venv/bin/python compare.py captures

One photo gives the homography and DA3. A folder of photos of one scene adds DA3
multi-view and COLMAP. Use one folder per scene and take 8 to 15 overlapping photos,
moving the camera between them instead of only turning it. Nothing in the scene may
move. For VGGT, follow the steps in `vggt_colab.ipynb`.

Click two points. Drag the right side to turn the scene. Keys 1 to 9 switch clouds,
H colors by height, S spins, + and - zoom, R clears and Q quits.

### How it works

1. Each 3D method gives a depth for every pixel, in its own unknown units.
2. Points on the bill are matched to their true positions in inches. Umeyama's method
   finds the scale, rotation and shift between them. Now all methods share one
   coordinate system where the bill is height zero.
3. **Bill fit** is how far the rebuilt bill is from a perfect one. Lower is better.

### The self-check

The homography is precise, but it assumes both points lie on the table. A point at
height h under a camera at height c looks c / (c - h) times too big. BillRuler reads h
and c from the 3D method with the best bill fit and predicts the homography's error.
Under 5% it keeps the homography. Over 5% it switches to the 3D length.

### Known limits

- COLMAP only has 3D points where there is texture. Between them it assumes a flat
  patch, so clicks right at a raised edge can land on the table. Click slightly inside.
- DA3 Small guesses depth from appearance. Its heights are rougher than its lengths.
- A low bill fit error only proves the method is right near the bill.
- Folds, glare, shadows and points far from the bill add error to every method.

## Webcam pose

Run `.venv/bin/python pose.py`. Print `checkerboard.png` or show it on another flat
screen. Keep the whole 10 by 7 pattern and its white margin visible. Press C once per
still view and collect 10 views across the frame at different tilts and distances.
The result is saved to `camera.npz`. Repeat this if the camera, zoom or resolution changes.

Tilt is zero when the bill faces the camera straight on. Distance is from the camera to
the middle of the bill. Space freezes the corrected image.

## Tests

    .venv/bin/python check.py
    .venv/bin/python check3d.py

These test the code on one ruler photo and on drawn scenes. They are not an evaluation
on real photos.

## Sources

[Reference scan](https://commons.wikimedia.org/wiki/File:Obverse_of_the_series_2021_%241_Federal_Reserve_Note.jpg) ·
[Ruler photo](https://yahoo.aleado.com/lot?auctionID=s1105458365) ·
[COLMAP](https://github.com/colmap/colmap) ·
[Depth Anything 3](https://github.com/bytedance-seed/depth-anything-3) ·
[VGGT](https://github.com/facebookresearch/vggt)
