"""Battlefield camera: where a world position (what BCU and the agent use) shows up on screen.

The game draws the battlefield with one zoom factor `siz` and one horizontal scroll `pos` (pixels):
    screen_x = (world_x * 0.32 + 200) * siz + pos
BCU copies this from the game (page/battle/BattleBox.java, BBPainter.getX). The zoom has limits that depend on
the screen size and the stage length; fully pinched out is the smallest `siz`. Working in these formulas means
the screen reader can say "an enemy at pixel column 700" and we can turn that into "an enemy 40% of the way to
our base", which is what the agent's lane map needs.
"""
from dataclasses import dataclass

RATIO, OFF = 0.32, 200
MIN_H, MAX_H = 510, 510 * 3


def zoom_limits(w, h, stage_len):
    """(min_siz, max_siz) for a w x h battle screen (BBPainter.getReulatedSiz)."""
    max_w = int(stage_len * RATIO + OFF * 2)

    def reg(size):
        if size * MIN_H > h:
            size = h / MIN_H
        if size * MAX_H < h:
            size = h / MAX_H
        if size * max_w < w:
            size = w / max_w
        return size
    return reg(0.0), reg(float("inf"))


@dataclass
class Camera:
    siz: float
    pos: float

    def to_screen(self, x):
        return (x * RATIO + OFF) * self.siz + self.pos

    def to_world(self, sx):
        return ((sx - self.pos) / self.siz - OFF) / RATIO

    @staticmethod
    def from_json(d, scale=1.0):
        """From the bridge's snap reply; `scale` rescales to another image width (e.g. the screen reader's)."""
        return Camera(d["siz"] * scale, d["pos"] * scale)


def zoomed_out(w, h, stage_len, scroll=1.0):
    """Camera when fully pinched out, scrolled `scroll` of the way toward our base (1 = cat base at the right)."""
    lo, _ = zoom_limits(w, h, stage_len)
    max_w = int(stage_len * RATIO + OFF * 2)
    return Camera(lo, scroll * min(0.0, w - max_w * lo))


def solve(stage_len, ebase_world, ubase_world, e_sx, u_sx, w, h):
    """Camera from where the bases are seen on screen (either may be None). Both seen: exact zoom + scroll.
    One seen: assume fully zoomed out (what play.py asks for) and solve the scroll. None: None."""
    if e_sx is not None and u_sx is not None and abs(u_sx - e_sx) > 50:
        siz = (u_sx - e_sx) / ((ubase_world - ebase_world) * RATIO)
        return Camera(siz, e_sx - (ebase_world * RATIO + OFF) * siz)
    lo, _ = zoom_limits(w, h, stage_len)
    if e_sx is not None:
        return Camera(lo, e_sx - (ebase_world * RATIO + OFF) * lo)
    if u_sx is not None:
        return Camera(lo, u_sx - (ubase_world * RATIO + OFF) * lo)
    return None
