# Demo script

Before you start: lay out the $100 bill, the bank card, a key or pen, and a small flat-topped box.
Open `Webcam.command`, wait for the green outline, then press **G**.

The app shows the same step numbers as this script. It ticks a step off when it happened and
moves on by itself. Right arrow skips a step, left arrow goes back.

| Step | You do | You say |
|---|---|---|
| 1 | Lay a bill or a card flat on the table | It is the ruler, because its size is always the same: a US bill is 155.96 by 66.29 mm, a bank card 85.60 by 53.98 mm. A bill is found by its print with XFeat, an open-source network. |
| 2 | Click both ends of an object | Two clicks give the length in mm. A homography turns pixels into mm on the table, so the tilt of the phone does not matter. |
| 3 | Press **O**, then click a flat object | One click gives length and width. MobileSAM, an open-source network, finds the outline, and the bill turns it into mm. It works on any object, because it was not trained on a fixed list. |
| 4 | Move the phone around slowly | The line stays on the object. Optical flow follows about 500 spots of print on the bill. |
| 5 | Press **2** | This is the same photo through a different 3x3 matrix: straight down, like a floor plan. |
| 6 | Press **3**, then drag to turn it | Depth Anything 3, an open-source network, gives the shapes, and the bill turns them into mm. The blue shape is the phone. Lengths do not use this depth, only the table matrix. |
| 7 | Move the ruler to another spot | The app also follows spots on the table itself. So the line stays while the ruler moves, and when it lies still it is trusted again. |
| 8 | Press **C** | Now the other ruler. A card has no known print, so the app looks for four straight sides with the right shape. A card cannot crease. |
| 9 | Press **C** again | And back. Front and back of the $1 and the $100 work. |
| 10 | Press **M**, then move the phone around | It takes 8 photos from different places. Then it compares our homography with COLMAP, the classical 3D method, and DA3 and VGGT, the new AI methods. |

## In the comparison window

COLMAP needs a minute or two. Start talking while it works.

1. Click both ends of something flat. All methods should roughly agree.
2. Click both ends of the top of the box. The homography reads too long, because it assumes everything
   is flat. The app notices that and switches to a 3D method.
3. Click the name of a method to see its 3D result. The homography looks smeared: that is its assumption.
4. Click **VGGT**. Colab and the photo folder open. In Colab choose Runtime > Run all, then pick the photos.
   The result shows up by itself after a few minutes. Do this once before the demo: it is saved, so
   reopening that folder shows VGGT at once.

If something goes wrong: **R** starts over, **H** shows all keys.
