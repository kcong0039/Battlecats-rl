"""Print what the bot sees, once a second. Use it to tune LIT_THRESHOLD in bc/vision.py."""
import time

from bc import layout, vision
from bc.device import Device

dev = Device()
while True:
    img = dev.screenshot()
    slots = " ".join(f"{vision.brightness(img, b):.2f}" for b in layout.SLOTS)
    print(f"in_battle={vision.in_battle(img)}  slots[{slots}]  "
          f"wallet={vision.brightness(img, layout.WALLET):.2f}  cannon={vision.brightness(img, layout.CANNON):.2f}")
    time.sleep(1)
