"""Save a screenshot to shots/latest.png (and a timestamped copy)."""
import os
import time

import cv2

from bc.device import Device

os.makedirs("shots", exist_ok=True)
img = Device().screenshot()
cv2.imwrite("shots/latest.png", img)
cv2.imwrite(f"shots/shot-{int(time.time())}.png", img)
print("saved shots/latest.png", img.shape[1], "x", img.shape[0])
