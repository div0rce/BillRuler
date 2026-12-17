# BillRuler

Open Webcam.command to use the first camera named iPhone on this Mac.
No checkerboard required. Place the bill face up beside a separate flat object
on a plain contrasting surface. Green outlines the bill. Press A to toggle yellow automatic boxes (off by default live). For rectangles these show estimated
dimensions in inches. Verify the outlines before trusting the numbers.

Space pauses or resumes. Click two points in the camera view. B toggles the overhead
view. R clears the line. Q exits. Slide the object on the same plane as the bill. The line follows visible rectangle
corners or distinct features near your clicks. Gray shows the last position while tracking recovers. Press R to clear.
Weak feature coverage suppresses
readings. Shadows, raised objects, clipped edges and glare can cause errors.

For a saved photo, run these commands in Terminal

    cd ~/Downloads/BillRuler
    .venv/bin/python bill.py ruler.jpg

SIFT matches the print. RANSAC fits a perspective map from bill inches to pixels.
Its inverse converts both clicks to inches. Folds, glare and points far from the bill can increase error.

Run .venv/bin/python check.py for three lengths in the same photo and a negative crop.
The baseline uses the projected top edge as a single scale. These are smoke tests only.
For a fresh environment use python3 -m venv .venv then .venv/bin/pip install opencv-python==5.1.0.95.

[Reference scan](https://commons.wikimedia.org/wiki/File:Obverse_of_the_series_2021_%241_Federal_Reserve_Note.jpg) · [Ruler photograph](https://yahoo.aleado.com/lot?auctionID=s1105458365)

## Webcam pose

Run .venv/bin/python pose.py separately with the default camera. Print checkerboard.png or display it on another flat screen.
Keep the whole 10 by 7 square pattern and white margin visible. Press C once per
stationary view. Collect 10 views across the frame, including left/right and
up/down tilts at different distances. Only camera parameters are saved to camera.npz.
Use the same camera, zoom and resolution. Repeat calibration if these change,
even if the new camera has the same resolution.

Show the bill flat. Tilt is zero when it faces the camera straight on.
Distance is from the camera to the bill center. EPnP and iterative refinement
use the four detected corners. Space freezes the corrected image for inspection.
Points still need to lie on the bill plane.

Press B with a clear bill to lock overhead framing. Press B again to return to
the camera. Moving outside the original frame can leave black borders.

Two clicks select a line. BillRuler remembers visible features near the line
to find it again after a gap. Blank or repetitive surfaces may lose tracking.
Check the endpoints after recovery. Press Space to select points on a still frame.
