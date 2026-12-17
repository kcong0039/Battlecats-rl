"""Talk to the Android emulator over ADB: grab screenshots, send taps.

Speed matters (the agent decides 3 times a second, like in training):
  - screenshots use raw `screencap` (no PNG encoding on the phone): ~0.1-0.2 s for 2400x1080 on an emulator.
    Making the emulator screen smaller (e.g. `adb shell wm size 1600x720`) roughly halves that.
  - taps go through one long-lived `adb shell`, so we don't pay to start adb for every tap, and each
    `input tap` runs in the background on the phone so a slow one doesn't hold up the next screenshot.
"""
import subprocess
import time

import numpy as np


class AdbDevice:
    def __init__(self, serial=None):
        self.base = ["adb"] + (["-s", serial] if serial else [])
        self.shell = subprocess.Popen(self.base + ["shell"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, text=True)
        self.size = None
        self.t0 = None

    def screenshot(self):
        raw = subprocess.run(self.base + ["exec-out", "screencap"], check=True, capture_output=True).stdout
        w, h = int.from_bytes(raw[0:4], "little"), int.from_bytes(raw[4:8], "little")
        px = np.frombuffer(raw[len(raw) - w * h * 4:], np.uint8).reshape(h, w, 4)
        img = np.ascontiguousarray(px[..., 2::-1])            # RGBA -> BGR
        if h > w:                                             # framebuffer came back portrait: turn it
            img = np.ascontiguousarray(np.rot90(img))
        self.size = (img.shape[1], img.shape[0])
        return img

    def tap(self, x, y):
        self.shell.stdin.write(f"input tap {int(x)} {int(y)} &\n")
        self.shell.stdin.flush()

    def start_clock(self):
        self.t0 = time.time()

    def frame(self):
        """Game frames since the battle started (the game runs at 30 frames a second)."""
        return int((time.time() - self.t0) * 30) if self.t0 else 0

    def close(self):
        try:
            self.shell.stdin.write("exit\n")
            self.shell.stdin.flush()
        except Exception:
            pass
