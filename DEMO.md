# Demo script

Before you start: lay out the $100 bill, the bank card, a key or pen, and a small flat-topped box.
Open `Webcam.command`, wait for the green outline, then press **G**.

The app shows the same step numbers as this script. It ticks a step off when it happened and
moves on by itself. Right arrow skips a step, left arrow goes back.

| Step | You do | You say |
|---|---|---|
| 1 | Lay the bill flat on the table | Every US bill is 155.96 by 66.29 mm, so it can be the ruler. The app finds it by matching its print with XFeat, an open-source network. |
| 2 | Click both ends of an object | Two clicks give the length in mm. A homography turns pixels into mm on the table, so the tilt of the phone does not matter. |
| 3 | Press **O**, then click a flat object | One click gives length and width. MobileSAM, an open-source network, finds the outline, and the bill turns it into mm. It works on any object, because it was not trained on a fixed list. |
| 4 | Move the phone around slowly | The line stays on the object. Optical flow follows about 500 spots of print on the bill. |
| 5 | Press **2** | This is the same photo through a different 3x3 matrix: straight down, like a floor plan. |
| 6 | Press **3**, then drag to turn it | Depth Anything 3, an open-source network, gives the shapes, and the bill turns them into mm. The blue shape is the phone. Lengths do not use this depth, only the table matrix. |
| 7 | Lift the bill off the table | One bill is one flat surface. The app follows the table separately, so it knows the bill left it. |
| 8 | Put the bill on top of a box | Now the bill is a height gauge. Compare the number with a real ruler. |
| 9 | Lay the bill back on the table | It sees that the bill is flat on the table again. |
| 10 | Press **C** | A bank card works too. It has no known print, so the app looks for four straight sides with the right shape. A card cannot crease. |
| 11 | Press **C** again | Back to the bill. Front and back of the $1 and the $100 work. |
| 12 | Press **M**, then move the phone around | It takes 8 photos from different places. Then it compares our homography with COLMAP, the classical 3D method, and DA3, a new AI method. VGGT is too big for this Mac, so its result comes from Colab. |

In the comparison window, click both ends of something flat, then both ends of the top of the box.
On the table all methods agree. On the box the homography reads too long, because it assumes
everything is flat. The app notices that and switches to a 3D method.

If something goes wrong: **R** starts over, **H** shows all keys.
