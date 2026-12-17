"""Read numbers off the screen: money ("1432/7500¢") and base HP ("40000/40000" above each base).

The game draws numbers with its own digit images, and BCU uses the very same images, so we learn each digit's
shape from rehearsal frames (where BCU tells us the true number) and read the real screen by template matching:
  1. mask the text color (yellow for money, white-with-black-outline for base HP),
  2. split the mask into glyphs (connected blobs, left to right),
  3. scale each glyph to 12x18 and pick the closest learned template.
Readings are checked for sense (the number after "/" must be a max we know is possible), so a bad read is
dropped instead of fed to the agent.
"""
import json
import os

import cv2
import numpy as np

GW, GH = 12, 18


def soften(crop):
    """Rehearsal frames are JPEGs, phone screenshots are lossless: a light blur makes both look alike."""
    return cv2.GaussianBlur(crop, (3, 3), 0)


def mask_yellow(crop):
    crop = soften(crop)
    b, g, r = [crop[..., i].astype(int) for i in range(3)]
    return ((r > 170) & (g > 140) & (b < 140) & (r - b > 70)).astype(np.uint8)


def mask_white(crop):
    lo = crop.min(2)
    white = (lo > 175).astype(np.uint8)
    dark = (crop.max(2) < 80).astype(np.uint8)
    near_dark = cv2.dilate(dark, np.ones((3, 3), np.uint8))
    # keep white blobs that touch a dark outline (clouds have none)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
    keep = np.zeros(n, bool)
    if n > 1:
        touch = np.bincount(lab[near_dark > 0].ravel(), minlength=n)
        keep = touch > 0
        keep[0] = False
    return keep[lab].astype(np.uint8)


MASKS = {"yellow": mask_yellow, "white": mask_white}


def glyphs(mask, min_h_frac=0.45):
    """Connected blobs left to right, merged when they overlap in x (e.g. the two dots of a broken glyph).
    Returns [(x0, y0, x1, y1)] in mask pixels, only blobs at least min_h_frac of the tallest one."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = [[x, y, x + w, y + h] for x, y, w, h, a in st[1:] if a >= 3]
    boxes.sort()
    merged = []
    for bx in boxes:
        if merged and bx[0] < merged[-1][2] - 1:
            m = merged[-1]
            merged[-1] = [min(m[0], bx[0]), min(m[1], bx[1]), max(m[2], bx[2]), max(m[3], bx[3])]
        else:
            merged.append(bx)
    if not merged:
        return []
    hmax = max(b[3] - b[1] for b in merged)
    return [b for b in merged if b[3] - b[1] >= min_h_frac * hmax or b[2] - b[0] >= 0.5 * hmax]


def norm(mask, box):
    """Glyph -> GW x GH, scaled by its height and centered, so a narrow "1" stays narrow and a "0" stays round."""
    x0, y0, x1, y1 = box
    g = mask[y0:y1, x0:x1].astype(np.float32)
    h, w = g.shape
    nw = max(1, min(GW, int(round(w * GH / h))))
    g = cv2.resize(g, (nw, GH), interpolation=cv2.INTER_AREA)
    out = np.zeros((GH, GW), np.float32)
    o = (GW - nw) // 2
    out[:, o:o + nw] = g
    return out.ravel()


class DigitReader:
    """Template digit reader for one text style ("yellow" money or "white" base HP)."""
    def __init__(self, style):
        self.style = style
        self.sums, self.counts = {}, {}
        self.chars, self.T = [], None

    # ---- learning from rehearsal frames ----
    def harvest(self, crop, text):
        """Learn glyph shapes from a crop whose true text is known. Returns True if the glyph count matched."""
        m = MASKS[self.style](crop)
        bs = glyphs(m)
        if len(bs) != len(text):
            return False
        for ch, b in zip(text, bs):
            v = norm(m, b)
            self.sums[ch] = self.sums.get(ch, 0) + v
            self.counts[ch] = self.counts.get(ch, 0) + 1
        return True

    def finish(self):
        self.chars = sorted(self.sums)
        self.T = np.stack([self.sums[c] / self.counts[c] for c in self.chars]) if self.chars else None

    def to_json(self):
        return {"style": self.style, "chars": self.chars, "T": self.T.round(4).tolist() if self.T is not None else []}

    @staticmethod
    def from_json(d):
        r = DigitReader(d["style"])
        r.chars, r.T = d["chars"], np.array(d["T"], np.float32) if d["T"] else None
        return r

    # ---- reading ----
    def read_boxes(self, mask, boxes):
        out = ""
        for b in boxes:
            v = norm(mask, b)
            out += self.chars[int(((self.T - v) ** 2).sum(1).argmin())]
        return out

    def read(self, crop):
        if self.T is None:
            return ""
        m = MASKS[self.style](crop)
        return self.read_boxes(m, glyphs(m))

    def find_rows(self, crop):
        """All rows of glyphs in a crop (for text whose position we only roughly know): [(text, (x0,y0,x1,y1))]."""
        m = MASKS[self.style](crop)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        blobs = sorted([[x, y, x + w, y + h] for x, y, w, h, a in st[1:] if a >= 3 and 4 <= h <= 60], key=lambda b: b[0])
        rows = []
        for b in blobs:
            cy, hh = (b[1] + b[3]) / 2, b[3] - b[1]
            for r in rows:
                last = r[-1]
                if abs((last[1] + last[3]) / 2 - cy) < 0.35 * hh + 1 and -1 <= b[0] - last[2] < 2.5 * hh + 3:
                    r.append(b)
                    break
            else:
                rows.append([b])
        out = []
        for r in rows:
            if len(r) < 3:
                continue
            box = (min(b[0] for b in r), min(b[1] for b in r), max(b[2] for b in r), max(b[3] for b in r))
            sub = m[box[1]:box[3], box[0]:box[2]]
            bs = glyphs(sub)
            out.append((self.read_boxes(sub, bs) if self.T is not None else "?" * len(bs), box, len(bs)))
        return out


def parse_pair(text, valid_max=None):
    """"1432/7500c" -> (1432, 7500), or None if it doesn't look right."""
    t = text.rstrip("c")
    if t.count("/") != 1:
        return None
    a, b = t.split("/")
    if not a.isdigit() or not b.isdigit():
        return None
    a, b = int(a), int(b)
    if a > b or (valid_max is not None and b not in valid_max):
        return None
    return a, b


def save(readers, path):
    json.dump({k: r.to_json() for k, r in readers.items()}, open(path, "w"))


def load(path):
    return {k: DigitReader.from_json(v) for k, v in json.load(open(path)).items()}
