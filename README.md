# BillRuler

Measure real objects in a photo or live video, using a $1 bill, a $100 bill or a bank card as the ruler.

| File | What it does |
|---|---|
| `bill.py` | Starts the camera and the window, and handles the keys |
| `live.py` | One frame at a time: find the ruler, follow the table, move the line along |
| `screen.py` | Draws the camera, overhead and 3D views |
| `guide.py` | The guided demo and the automatic photo capture |
| `finder.py` | Finds a bill anywhere in a photo with XFeat, in the background |
| `tracker.py` | Follows the bill from frame to frame with optical flow |
| `edges.py` | Moves the drawn outline onto the real paper edge |
| `card.py` | Finds and follows a bank card from its shape |
| `table.py` | Remembers the table itself, so the bill can be covered or moved |
| `lines.py`, `recover.py` | Keep the line on its object, and find the object again after it was moved |
| `segment.py` | Finds the outline of a clicked object with MobileSAM |
| `relief.py` | Gives the live 3D view real heights with Depth Anything 3 |
| `pose.py` | Camera calibration, then live tilt and distance with EPnP |
| `recon.py` | COLMAP, DA3 and VGGT, all converted to mm with the bill |
| `compare.py` | Every method on one line, with a 3D view you can turn |
| `vggt_colab.ipynb` | Runs VGGT on a Colab GPU and saves the result for `compare.py` |
| `check.py`, `check3d.py`, `check_live.py` | Tests with known answers |
| `DEMO.md` | The script for the live demo |

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    mkdir -p models && cd models
    curl -LO https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx/model.onnx
    curl -LO https://huggingface.co/onnx-community/depth-anything-v3-small/resolve/main/onnx/model.onnx_data
    curl -Lo mobilesam_encoder.onnx https://huggingface.co/HRusby/mobilesam-onnx/resolve/main/onnx/vision_encoder.onnx
    curl -Lo mobilesam_decoder.onnx https://huggingface.co/HRusby/mobilesam-onnx/resolve/main/onnx/prompt_encoder_mask_decoder.onnx

These are Depth Anything 3 Small (105 MB) and MobileSAM (44 MB), both Apache 2.0.

## Live webcam

Open `Webcam.command` to use the first camera named iPhone on this Mac, or run
`.venv/bin/python bill.py camera` for the default one. Lay the bill (either side
up) or card on the same flat surface as the object, then click two points. The four charts at the bottom show
the steps of the method with live numbers, and `D` hides them (`charts.py`). `Webcam.command` is also a
watchdog: it starts the app again when it crashes, when it freezes, and when a code file was saved (as soon as you click the window).

Press **G** for the guided demo. It says what to do, checks that it happened and moves on.
[DEMO.md](DEMO.md) has the same steps with what to say.

| Key | Action |
|---|---|
| Click twice | Measure between two points |
| O, then click | Measure the length and width of a whole object |
| 1, 2, 3 | Make the camera, overhead or 3D view the big one. Clicking a small view does the same |
| Drag, scroll | Turn and zoom the 3D view. S keeps it spinning |
| C | Switch between the bill and the card as the ruler |
| R | Start over |
| Space | Pause or resume |
| G | Guided demo. Right arrow skips a step, left arrow goes back |
| M | Take 8 photos while you move the phone, then compare the 3D methods |
| V | Save a full photo to `captures/` |
| H | Help |
| Q | Quit |

The line follows the object. Gray means it was lost and shows the last position.

If the picture is too narrow, pick the 0.5x or 1x camera in the iPhone's own controls, or raise the phone.

### How the live view works

1. **Find.** XFeat matches the photo to our scans of both sides of both bills. The bill is
   flattened and matched again, with each spot only allowed to match nearby. A last match
   checks the answer. If the print is still shifted, the answer is thrown away.
2. **Follow.** Optical flow moves the corners to the next frame. Then about 500 spots of print are
   compared with the scan, and each corner is fitted from the print closest to it. A
   creased bill is not one flat sheet, so one fit for the whole bill does not work.
3. **Covered corners.** A corner that shows little print is placed from memory: how the spots still
   in view moved since the whole bill was last visible.
4. **Card.** A card has no print we know, so we look for four straight sides that could be a
   85.60 x 53.98 mm rectangle seen by a camera. It is followed by its print and its edges,
   and an edge under a hand is placed where it was on the table.
5. **The table.** Up to 200 spots on the table are followed too. They keep the line in place while
   the bill is covered or being moved. Half a second after it stops, the bill is trusted again.
6. **3D view.** Depth Anything 3 guesses the height of every pixel, in the background. The ruler
   turns that into mm. It is only for looking: lengths never use it.

A card is flat and stiff, so it is a better ruler than a creased bill.

## Comparing methods in 3D

    .venv/bin/python compare.py photo.jpg
    .venv/bin/python compare.py captures

One photo gives the homography and DA3. A folder of photos of one scene adds DA3
multi-view and COLMAP. Use one folder per scene and take 8 to 15 overlapping photos,
moving the camera between them instead of only turning it. Nothing in the scene may
move. For VGGT, click its name: Colab and the photo folder open, and the result is loaded when it
is downloaded. The link in `compare.py` is private, so upload `vggt_colab.ipynb` to your own Drive and
change it.

Click two points in the photo. Click the name of a method to see its 3D result. Drag to turn
and scroll to zoom.

### How it works

1. Each 3D method gives a depth for every pixel, in its own unknown units.
2. Points on the bill are matched to their true positions in mm. Umeyama's method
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
    .venv/bin/python check_live.py

`check_live.py` runs the real app on drawn video: a still bill in bright and dark light, a moving
phone, a hand over a corner or the card, a bill that is lifted and moved, an object taken away and put back, random
keys, and the whole guided demo. These test the code on one ruler photo and on drawn scenes. They are not an evaluation
on real photos.

## Sources

[Reference scan](https://commons.wikimedia.org/wiki/File:Obverse_of_the_series_2021_%241_Federal_Reserve_Note.jpg) ·
[$1 back](https://commons.wikimedia.org/wiki/File:US_one_dollar_bill,_reverse,_series_2009.jpg) ·
[$100 front](https://commons.wikimedia.org/wiki/File:Obverse_of_the_series_2009_$100_Federal_Reserve_Note.jpg) ·
[$100 back](https://commons.wikimedia.org/wiki/File:New100back.jpg) ·
[XFeat](https://github.com/verlab/accelerated_features) (Apache 2.0, converted to `models/xfeat.onnx`) ·
[MobileSAM](https://github.com/ChaoningZhang/MobileSAM) (Apache 2.0) ·
[Ruler photo](https://yahoo.aleado.com/lot?auctionID=s1105458365) ·
[COLMAP](https://github.com/colmap/colmap) ·
[Depth Anything 3](https://github.com/bytedance-seed/depth-anything-3) ·
[VGGT](https://github.com/facebookresearch/vggt)
