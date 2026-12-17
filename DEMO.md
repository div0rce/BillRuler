# Demo script

Before you start: lay out the $100 bill, the bank card, a key or pen, and a small flat-topped box.
Open `Webcam.command`, wait for the green outline, then press **G**.

The app shows the same step numbers as this script. It ticks a step off when it happened and
moves on by itself. If something is in the way, it says what. Click **Skip** or **Back** (or use the
arrow keys) at any time, so you can never get stuck.

| Step | You do | You say |
|---|---|---|
| 1 | Lay a bill or a card flat on the table | It is the ruler, because its size is always the same: a US bill is 155.96 by 66.29 mm, a bank card 85.60 by 53.98 mm. A bill is found by its print with XFeat, an open-source network. |
| 2 | Click both ends of an object | Two clicks give the length in mm. A homography turns pixels into mm on the table, so the tilt of the phone does not matter. |
| 3 | Move the phone around slowly | The line stays on the object. Optical flow follows about 500 spots of print on the bill, or the four edges of the card. |
| 4 | Press **L**, then click 3 points | For something that is not straight, like a crack. The lines connect and add up. Click the first point again, and you also get the area inside. |
| 5 | Press **O**, then click a box | MobileSAM, an open-source network, finds the outline. Depth Anything 3 guesses how high it stands, and the ruler turns both into mm. The height is a guess, so it says about. |
| 6 | Press **P**, then paint over an object | Brush over the damage. Ten points of the stroke go to MobileSAM, and we keep the shape that covers the stroke best. |
| 7 | Press **2** | This is the same photo through a different 3x3 matrix: straight down, like a floor plan. |
| 8 | Press **3**, then drag to turn it | The blue shape is the phone. Its distance comes from the size of the ruler in the picture, within about 5%. |
| 9 | Move the ruler to another spot | The app also follows spots on the table itself. So the lines stay while the ruler moves, and when it lies still it is trusted again. |
| 10 | Press **C** | Only with a bill and a card on the table, else click Skip. A card has no known print, so the app looks for four straight sides with the right shape. A card cannot crease. |
| 11 | Press **M**, then move the phone around | It takes 8 photos from different places. Then it compares our homography with COLMAP, the classical 3D method, and DA3 and VGGT, the new AI methods. |

## The charts at the bottom (press D to hide them)

They show what the computer works out right now, in the order of the method.

| Chart | What to say |
|---|---|
| 1 Feature matching | The bill laid flat. Each dot is a detail of the print. Green was found in the camera picture, red was not. Cover part of the bill: those dots turn red, and the rest still finds it. |
| 1 Card shape test | Only with a card. A card has no known print, so we ask: for which focal length are its sides at a right angle and in the right ratio? The lowest point is the answer. |
| 2 Homography | How many mm one pixel is worth at each spot. Far away (yellow) a pixel covers more table. The 3 x 3 numbers are the homography H. |
| 3 Camera pose | The tilt of the phone, worked out from H and the camera matrix K. 45 degrees is the goal in the proposal. |
| 4 Result | Green is our length, orange is the simple method with one scale. Tilt the phone: orange moves away, green stays. The two gray lines are 5% above and below ours. |

In the comparison window:

| Chart | What to say |
|---|---|
| 1 Depth | What the selected method thinks is near (yellow) and far (purple). |
| 2 Test on the ruler | Each method measures the ruler itself. We know its true length, so this is a real error. |
| 3 Height along your line | How high the surface is between your two points. The homography always says 0. |
| 4 When does flat fail? | A point at height h, seen by a camera at height c, looks c / (c - h) times too big. Each dot is what one method says about your points. Above 5% the app switches to 3D. |

## In the comparison window

COLMAP needs a minute or two. Start talking while it works.

1. Click both ends of something flat. All methods should roughly agree.
2. Click both ends of the top of the box. The homography reads too long, because it assumes everything
   is flat. The app notices that and switches to a 3D method.
3. Click the name of a method to see its 3D result. The homography looks smeared: that is its assumption.
4. Click **VGGT**. Colab and the photo folder open. In Colab choose Runtime > Run all, then pick the photos.
   The app finds vggt.npz in Downloads and shows it by itself. Do this once before the demo: it is
   saved with the photos, so `python compare.py captures/<folder>` shows VGGT at once.

If something goes wrong: **R** starts over, **H** shows all keys.
