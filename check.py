from bill import cv, np, detect, measure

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

from depth import preview
pair = preview(photo)
assert pair.shape == (560, 1120, 3)
assert np.array_equal(pair[:, :560], cv.resize(photo, (560, 560)))
assert pair[32:, 560:].std() > 5
