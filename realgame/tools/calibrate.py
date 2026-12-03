"""Draw every layout box on a screenshot so you can check positions.
Usage: python -m tools.calibrate shots/latest.png
"""
import sys

import cv2

from bc import layout, vision

path = sys.argv[1] if len(sys.argv) > 1 else "shots/latest.png"
img = cv2.imread(path)
h, w = img.shape[:2]
out = img.copy()
for name, (x0, y0, x1, y1) in layout.ALL_BOXES.items():
    p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
    cv2.rectangle(out, p0, p1, (0, 0, 255), 2)
    label = f"{name} v={vision.brightness(img, (x0, y0, x1, y1)):.2f}"
    cv2.putText(out, label, (p0[0] + 3, p0[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
cv2.imwrite("shots/calibrated.png", out)
print("wrote shots/calibrated.png")
