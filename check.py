from bill import cv, np, detect, measure

# The real ruler photo: three known lengths, and a crop with no bill in it.
photo = cv.imread("ruler.jpg")
result = detect(cv.resize(photo, (800, 800)))
assert result is not None
assert detect(photo[760:]) is None  # ruler only
ticks = [(57, 533), (287, 530), (517, 527), (749, 525)]  # 0, 5, 10, 15 cm
errors = []
for i, end in enumerate(ticks[1:], 1):
    lengths = np.array(measure(result, [ticks[0], end])) * 2.54
    print(f"{5*i} cm: corrected {lengths[0]:.2f}, baseline {lengths[1]:.2f}")
    errors.append(abs(lengths / (5*i) - 1) * 100)
print("Median error (%) corrected, baseline:", np.median(errors, axis=0))
print("Within 5%:", (np.array(errors) <= 5).sum(axis=0))

from pose import grid, calibrate, pose
from bill import size

# Calibration and EPnP recover a made-up camera and known tilts.
K = np.array([[750.,0,400],[0,750,300],[0,0,1]])
views = [cv.projectPoints(grid, np.array([.06*i, .25*(-1)**i, .03*i]),
                          np.array([-4., -2., 15+i/3]), K, None)[0] for i in range(-5,5)]
error, estimated, dist = calibrate(views, (800,600))
assert error < .01 and np.allclose(estimated, K, atol=.1)
xyz = np.float64([[0,0], [1,0], [1,1], [0,1]]) * size - size/2
for angle in (0, 30, 45):
    corners = cv.projectPoints(np.c_[xyz, np.zeros(4)], np.array([np.radians(angle),0.,0.]),
                               np.array([0.,0.,16.]), K, None)[0][:,0]
    reading = pose(corners, size, estimated)
    print(angle, reading)
    assert np.allclose(reading, (angle,16), atol=.1)

from bill import ref, render, objects, framing, overhead
# A drawn 3.4 x 2.1 inch card is measured correctly at 0, 25 and 45 degrees.
locked = None
scene = np.full((600,800), 150, np.uint8)
scene[300:561,93:707] = cv.resize(ref,(614,261))
cv.rectangle(scene,(200,40),(540,250),20,-1)
for angle in (0, 25, 45):
    R = cv.Rodrigues(np.array([np.radians(angle),0.,0.]))[0]
    H = K @ np.column_stack((R[:,:2], [0,0,10]-R[:,:2]@[4,3])) @ np.diag([.01,.01,1])
    photo = cv.cvtColor(cv.warpPerspective(scene,H,(800,600)), cv.COLOR_GRAY2BGR)
    result = detect(photo)
    assert result and result[2] >= .32
    box, length, width = next(objects(photo,result))
    print(angle, length, width)
    assert np.allclose([length,width],[3.4,2.1],rtol=.05)
    if locked is None:
        locked = overhead(framing(photo.shape, result), (800, 600))
    assert locked is not None
    view, _ = render(photo,result,locked,[], [])
    rows, cols = np.where((view[:,:,0] < 35) & (view[:,:,1] < 35) & (view[:,:,2] < 35) & (view[:,:,0] > 10) & (np.indices(view.shape[:2])[0] < 255))
    if angle == 0:
        card_center = [cols.mean(), rows.mean()]
    assert np.linalg.norm(np.array([cols.mean(), rows.mean()])-card_center) < 4
    green = np.where((view[:,:,1] > 200) & (view[:,:,0] < 130))
    center = np.array([green[1].mean(), green[0].mean()])
    if angle == 0:
        origin = center
    assert np.linalg.norm(center-origin) < 1
    assert np.array_equal(render(photo,result,None,[],[])[0][0], photo[0])

from bill import stabilize, smooth_boxes, bill_plane
# Smoothing removes jitter, but a real jump goes straight through.
tracked = result
positions = []
for dx in [2, -2] * 10:
    corners = result[1] + dx
    sample = cv.getPerspectiveTransform(corners, bill_plane), corners, .6
    tracked = stabilize(tracked, sample)
    positions.append(tracked[1][0,0])
    assert np.allclose(cv.perspectiveTransform(tracked[1][None], tracked[0])[0], bill_plane, atol=.001)
print("Corner jitter (pixels):", 2, "->", np.std(positions))
assert np.std(positions) < .6
jump = (result[0], result[1]+30, .6)
assert stabilize(tracked, jump) is jump
assert stabilize(tracked, None) is None
old = [(box, length, width)]
new = [(np.roll(box, 2, axis=0)+.04, length+.04, width)]
stable = next(smooth_boxes(old, new))
assert np.max(abs(stable[0]-box)) < .01 and 0 < stable[1]-length < .01
assert not list(smooth_boxes(old, []))

from bill import follow
# A clicked line follows the card as it slides.
def card(x):
    frame = scene.copy()
    frame[:280] = 150
    cv.rectangle(frame,(x,40),(x+340,250),20,-1)
    return cv.cvtColor(frame,cv.COLOR_GRAY2BGR)

before = card(200)
old = detect(before)
boxes = list(objects(before, old))
points = cv.perspectiveTransform(np.float32([[[270,125],[430,125]]]), old[0])[0]
clicks = list(points)
for x in [*range(220, 321, 20), *range(321, 331)]:
    after = card(x)
    new = detect(after)
    boxes, clicks = follow(before, after, old, new, boxes, clicks)
    assert len(boxes) == 1 and len(clicks) == 2
    projected = cv.perspectiveTransform(np.float32([clicks]), np.linalg.inv(new[0]))[0]
    assert np.allclose(projected, [[x+70,125],[x+230,125]], atol=2)
    before, old = after, new
assert follow(before, card(900), old, old, boxes, clicks) == ([], [])

from bill import reacquire
# The line survives a partly covered card and is found again after a jump.
covered = card(350)
cv.rectangle(covered, (300,0),(750,80),(100,100,100),-1)
_, line = follow(before, covered, old, old, boxes, clicks)
assert len(line) == 2
assert np.allclose(np.array(line)-clicks, [.2,0], atol=.02)
returned = list(objects(card(160), old))
line = reacquire(boxes, returned, clicks)
assert np.allclose(np.array(line)-clicks, [-1.7,0], atol=.03)
assert not reacquire(boxes, returned*2, clicks)

from bill import extract, remember, relocate
# Remembered features find the line again after the object turns 15 degrees.
for color, shape in [((100,100,100),'circle'), ((10,40,150),'triangle'), ((150,90,0),'square')]:
    image = np.full((300,500,3),220,np.uint8)
    if shape == 'circle':
        cv.circle(image,(140,150),88,color,-1)
    elif shape == 'triangle':
        cv.fillConvexPoly(image,np.int32([[140,30],[20,240],[260,240]]),color)
    else:
        cv.rectangle(image,(50,60),(230,240),color,-1)
    cv.putText(image,'472', (93,163),0,1.4,(255,255,255),3)
    ends = np.float32([[75,150],[205,150]])
    memory = remember(extract(image), np.eye(3), ends, image.shape)
    assert memory is not None
    rotation = cv.getRotationMatrix2D((140,150),15,1)
    rotation[0,2]+=180
    moved = cv.warpAffine(image,rotation,(500,300))
    found = relocate(memory,extract(moved),np.eye(3))
    assert len(found)==2 and np.allclose(found,cv.transform(ends[None],rotation)[0],atol=3), (shape,found)

# Every side of both bills, and a blank card, seen at an angle on a plain brown desk.
from card import CARD, find_card
from finder import find
from tracker import scans
seen = np.float32([[230,180],[560,240],[520,400],[170,320]])
for side in scans:
    print_ = cv.imread(side + ".jpg")
    h, w = print_.shape[:2]
    M = cv.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]), seen)
    desk = np.full((600,800,3), (70,110,150), np.uint8)
    cv.warpPerspective(cv.GaussianBlur(print_, (0,0), 1.2), M, (800,600), desk, borderMode=cv.BORDER_TRANSPARENT)
    got = find(desk)
    assert got[3] == side and np.abs(got[1] - seen).max() < 2, side
    assert find_card(desk) is None, "a bill is not a card"
# A real camera (focal length 800 pixels) tilted 35 degrees, 10 inches away.
t = np.radians(35)
H = np.array([[800,0,400],[0,800,300],[0,0,1]]) @ [[1,0,-CARD[0]/2], [0,np.cos(t),-CARD[1]/2], [0,np.sin(t),10]]
truth = cv.perspectiveTransform(np.float32([[[0,0],[CARD[0],0],CARD,[0,CARD[1]]]]), H)[0]
desk = np.full((600,800,3), (70,110,150), np.uint8)
cv.fillConvexPoly(desk, np.int32(truth.round()), (200,200,200), cv.LINE_AA)
inverse, corners = find_card(desk)
error = min(np.abs(np.roll(corners, 2*k, axis=0) - truth).max() for k in (0, 1))
print("card corner error (pixels):", error.round(2))
assert error < 1.5
