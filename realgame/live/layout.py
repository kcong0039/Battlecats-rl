"""Where the buttons and numbers are on the battle screen, as fractions of (width, height).

The default is BCU's battle screen at 20:9 with both rows of cats shown (measured from BCU frames; BCU copies
the game's layout). Your phone may differ a little: run `python -m live.calibrate shot.png` on a screenshot of a
battle, check the boxes, and save a corrected profile to layout.json (play.py --layout layout.json).
Boxes are (x0, y0, x1, y1).
"""
import json

_SW, _SP = 94 / 1200, 112 / 1200          # slot width and spacing (BCU 1200x540)
BCU_20x9 = {
    "rows": 2,                             # 2 = both rows of 5 visible; 1 = one row plus a row-swap button
    "slots": [[(328 / 1200 + i * _SP), y0, (328 / 1200 + i * _SP) + _SW, y1]
              for (y0, y1) in ((380 / 540, 453 / 540), (460 / 540, 533 / 540)) for i in range(5)],
    "swap": None,                          # with rows == 1: where to tap to flip to the other row
    "wallet": [0.0, 425 / 540, 130 / 1200, 1.0],
    "cannon": [1070 / 1200, 430 / 540, 1.0, 1.0],
    "money": [880 / 1200, 0.0, 1.0, 58 / 540],
    "wallet_tap": None, "cannon_tap": None,  # where to tap, as (x, y) fractions; None = center of the box
    "read_slots": True,                    # False: lit/dim from money + tracked cooldowns instead of button looks
    "read_cannon": True,                   # False: cannon charge from time since it last fired
}


def load(path=None):
    if not path:
        return dict(BCU_20x9)
    d = dict(BCU_20x9)
    d.update(json.load(open(path)))
    return d


def tap_point(lay, name, w, h):
    p = lay.get(name + "_tap")
    if p:
        return int(p[0] * w), int(p[1] * h)
    return center(lay[name], w, h)


def px(box, w, h):
    x0, y0, x1, y1 = box
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def crop(img, box):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = px(box, w, h)
    return img[y0:y1, x0:x1]


def center(box, w, h):
    x0, y0, x1, y1 = px(box, w, h)
    return (x0 + x1) // 2, (y0 + y1) // 2
