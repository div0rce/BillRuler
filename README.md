# BillRuler

From Terminal on this Mac run

    cd ~/Downloads/BillRuler
    .venv/bin/python bill.py

Click two ruler marks. A third click starts over. Press Q or Escape to quit.
The green outline should follow the bill. Ignore the reading if it misses.
Try the 0 and 10 cm marks along the top edge of the ruler.

Append a photo path or the word camera. In camera mode press Space to freeze a frame.
Use the portrait side of a flat US $1 bill, large and clear, on the same plane as the points.
SIFT matches the print. RANSAC fits a perspective map from bill inches to pixels.
Its inverse converts both clicks to inches. Folds, glare and points far from the bill can increase error.

Run .venv/bin/python check.py for three lengths in the same photo and a negative crop.
The baseline uses the projected top edge as a single scale. These are smoke tests only.
For a fresh environment use python3 -m venv .venv then .venv/bin/pip install opencv-python.

[Reference scan](https://commons.wikimedia.org/wiki/File:Obverse_of_the_series_2021_%241_Federal_Reserve_Note.jpg) · [Ruler photograph](https://yahoo.aleado.com/lot?auctionID=s1105458365)

## Webcam pose

Open Webcam.command. Print checkerboard.png or display it on another flat screen.
Keep the whole 10 by 7 square pattern and white margin visible. Press C once per
stationary view. Collect 10 views across the frame, including left/right and
up/down tilts at different distances. Only camera parameters are saved to camera.npz.
Use the same camera, zoom and resolution. Repeat calibration if these change,
even if the new camera has the same resolution.

Show the bill flat. Tilt is zero when it faces the camera straight on.
Distance is from the camera to the bill center. EPnP and iterative refinement
use the four detected corners. Space freezes the corrected image for measurement.
Points still need to lie on the bill plane.
