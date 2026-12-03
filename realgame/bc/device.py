"""ADB wrapper: grab screenshots and send taps to the emulator."""
import subprocess
import time

import cv2
import numpy as np


class Device:
    def __init__(self, serial: str | None = None):
        self.base = ["adb"] + (["-s", serial] if serial else [])
        self.size = None  # (width, height) in pixels, filled on first screenshot

    def _run(self, *args, **kw):
        return subprocess.run(self.base + list(args), check=True, capture_output=True, **kw)

    def screenshot(self) -> np.ndarray:
        """Return the screen as a BGR image (landscape)."""
        png = self._run("exec-out", "screencap", "-p").stdout
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Screenshot failed. Is the emulator running? Try `adb devices`.")
        if img.shape[0] > img.shape[1]:
            # Battle Cats is landscape; rotate if the framebuffer comes back portrait.
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        self.size = (img.shape[1], img.shape[0])
        return img

    def tap(self, fx: float, fy: float):
        """Tap at a point given as fractions (0-1) of screen width and height."""
        if self.size is None:
            self.screenshot()
        w, h = self.size
        self._run("shell", "input", "tap", str(int(fx * w)), str(int(fy * h)))

    def tap_box(self, box):
        x0, y0, x1, y1 = box
        self.tap((x0 + x1) / 2, (y0 + y1) / 2)


if __name__ == "__main__":
    d = Device()
    t = time.time()
    img = d.screenshot()
    print(f"screen {d.size}, screenshot took {time.time() - t:.2f}s")
