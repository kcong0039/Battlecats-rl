"""A fake phone backed by BCU, for testing the whole real-game loop without the real game.

screenshot() renders the battle with BCU's painter (same art and UI as the game) at a fixed camera, the way the
real phone would look if you zoomed out and left the camera alone; tap(x, y) is turned into the matching action
(deploy slot, worker cat, cannon) by checking which button box was hit. Every screenshot moves the battle on by
`frames_per_shot` game frames (10 = the agent's training pace; raise it to mimic a slow phone).
It also returns BCU's true state, so test runs can score the perception against the truth.
"""
import os
import tempfile

import cv2

from . import AGENT, layout  # noqa: F401
from bcenv import Bridge


class SimDevice:
    def __init__(self, meta, lay, size=None, zoom=0.0, scroll=1.0, frames_per_shot=10, seed=1):
        self.meta, self.lay = meta, lay
        self.W, self.H = size or meta["size"]
        self.zoom, self.scroll = zoom, scroll
        self.fps = frames_per_shot
        self.b = Bridge(os.environ["BCU_CP"], os.environ["BCU_HOME"])
        mc, m, st, star = meta["stage"]
        self.b.send(f"reset {seed} {mc} {m} {st} {star} {meta['treasures']} {','.join(meta['lineup'])}")
        self.s = self.b.recv()
        self.pending = -1
        self.path = os.path.join(tempfile.gettempdir(), f"simdev_{os.getpid()}.png")
        self.started = False
        self.cam = None

    def screenshot(self):
        if self.started:
            self.b.send(f"step {self.pending} {self.fps}")
            self.s = self.b.recv()
            self.pending = -1
        self.started = True
        self.b.send(f"snap {self.path} {self.W} {self.H} {self.zoom} {self.scroll}")
        self.cam = self.b.recv()
        return cv2.imread(self.path)

    def tap(self, x, y):
        fx, fy = x / self.W, y / self.H
        hit = lambda b: b and b[0] <= fx <= b[2] and b[1] <= fy <= b[3]
        for k, box in enumerate(self.lay["slots"]):
            if hit(box):
                self.pending = k
                return
        if hit(self.lay["wallet"]):
            self.pending = 10
        elif hit(self.lay["cannon"]):
            self.pending = 11

    def start_clock(self):
        pass

    def frame(self):
        return self.s["time"]

    def truth(self):
        return self.s

    def close(self):
        self.b.close()
