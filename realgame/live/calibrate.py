"""Check the button/number boxes against a real screenshot.

    python -m live.calibrate --grab                       # save a screenshot from the emulator to shot.png
    python -m live.calibrate shot.png [--layout layout.json] [--pack packs/moon1]

Writes shot_boxes.png with every box drawn and labeled. If a box is off, copy layout.py's BCU_20x9 numbers into
layout.json, fix the fractions (x0, y0, x1, y1 of width/height), and run again. With --pack it also prints what
the HUD reader sees (money, lit buttons, cannon), which is the quickest way to tell if the real game looks like BCU.
"""
import argparse
import json

import cv2

from . import layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shot", nargs="?", default="shot.png")
    ap.add_argument("--grab", action="store_true")
    ap.add_argument("--serial", default=None)
    ap.add_argument("--layout", default=None)
    ap.add_argument("--pack", default=None)
    a = ap.parse_args()
    if a.grab:
        from .device import AdbDevice
        img = AdbDevice(a.serial).screenshot()
        cv2.imwrite(a.shot, img)
        print(f"saved {a.shot} ({img.shape[1]}x{img.shape[0]})")
    img = cv2.imread(a.shot)
    h, w = img.shape[:2]
    lay = layout.load(a.layout)
    out = img.copy()
    boxes = {f"slot{i}": b for i, b in enumerate(lay["slots"])}
    boxes.update({k: lay[k] for k in ("wallet", "cannon", "money", "swap") if lay.get(k)})
    for name, b in boxes.items():
        x0, y0, x1, y1 = layout.px(b, w, h)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255), 2)
        cv2.putText(out, name, (x0 + 3, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    for t in ("wallet", "cannon"):
        x, y = layout.tap_point(lay, t, w, h)
        cv2.circle(out, (x, y), 14, (0, 255, 0), 4)
        cv2.putText(out, t + " tap", (x - 40, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    name = a.shot.rsplit(".", 1)[0] + "_boxes.png"
    cv2.imwrite(name, out)
    print(f"wrote {name}")
    if a.pack:
        from .hud import Hud
        meta = json.load(open(f"{a.pack}/meta.json"))
        hud = Hud(a.pack, lay)
        print("money text read:", repr(hud.dig["money"].read(layout.crop(img, lay["money"]))),
              "->", hud.money(img, {v[0] for v in meta["worker"].values()}))
        print("slots lit:", hud.slots_lit(img), " cannon charged:", hud.cannon_ready(img))


if __name__ == "__main__":
    main()
