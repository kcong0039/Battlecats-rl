"""Read the HUD: money, base HP, which deploy buttons are lit, whether the cannon is charged.

    python -m live.hud packs/itf1_moon        # learn this stage pack's HUD (after rehearse.py)

  money       digits.py templates on the money box (top right)
  base HP     digits.py templates on the white text above each base; we look near where the camera says the base
              is and only accept "N/MAX" with MAX equal to that base's known max HP
  buttons     k-nearest-neighbours on tiny 12x12 crops of each deploy slot ("lit" = affordable and cooled down)
              and of the cannon ("charged"). Each slot gets its own examples, because every cat icon looks different.
"""
import os
import sys

import cv2
import numpy as np

from . import digits, layout
from .camera import Camera
from .fieldnet import load_pack

BASE_HP_WIN = (-0.13, 0.09, 0.18, 0.62)     # search window around a base: x from base-13% to base+9% of width,
                                             # y from 18% to 62% of height


def tiny(crop, n=12):
    return cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0


def base_window(img, sx):
    h, w = img.shape[:2]
    x0, x1 = int(max(0, sx + BASE_HP_WIN[0] * w)), int(min(w, sx + BASE_HP_WIN[1] * w))
    y0, y1 = int(BASE_HP_WIN[2] * h), int(BASE_HP_WIN[3] * h)
    if x1 - x0 < 10:
        return None, (0, 0)
    return img[y0:y1, x0:x1], (x0, y0)


class KNN:
    def __init__(self, X=None, y=None, k=5):
        self.X, self.y, self.k = X, y, k

    def __call__(self, v):
        if self.X is None or len(self.X) == 0:
            return None
        d = ((self.X - v) ** 2).sum(1)
        idx = np.argpartition(d, min(self.k, len(d) - 1))[:self.k]
        return bool(self.y[idx].mean() > 0.5)


class Hud:
    def __init__(self, pack, lay):
        self.lay = lay
        z = np.load(os.path.join(pack, "hud.npz"), allow_pickle=True)
        self.dig = digits.load(os.path.join(pack, "digits.json"))
        self.slot_knn = [KNN(z[f"slot{i}_X"], z[f"slot{i}_y"]) for i in range(10)]
        self.cannon_knn = KNN(z["cannon_X"], z["cannon_y"])

    def money_text(self, img):
        return self.dig["money"].read(layout.crop(img, self.lay["money"]))

    def money(self, img, valid_max=None):
        p = digits.parse_pair(self.money_text(img), valid_max)
        return p if p and p[1] >= 500 else None

    def base_hp(self, img, sx, max_hp):
        if sx is None or "base" not in self.dig:
            return None
        win, _ = base_window(img, sx)
        if win is None:
            return None
        den = str(max_hp)
        for text, box, n in self.dig["base"].find_rows(win):
            p = digits.parse_pair(text, {max_hp})
            if p:
                return p[0]
            # units often cover the end of the text: accept "N/MAX" if at least the first 3 digits of MAX are there
            if text.count("/") == 1:
                num, rest = text.split("/")
                if num.isdigit() and len(rest) >= 3 and rest[:3] == den[:3] and int(num) <= max_hp \
                        and len(num) <= len(den):
                    return int(num)
        return None

    def slots_lit(self, img):
        return [self.slot_knn[i](tiny(layout.crop(img, b))) for i, b in enumerate(self.lay["slots"])]

    def cannon_ready(self, img):
        return self.cannon_knn(tiny(layout.crop(img, self.lay["cannon"])))


def learn(pack, lay=None, log=print):
    """Learn digit templates and button looks from a stage pack's frames; test them on the last battle."""
    lay = lay or layout.load()
    meta, labels = load_pack(pack)
    battles = np.array([l["battle"] for l in labels])
    test = battles == battles.max()
    money, base = digits.DigitReader("yellow"), digits.DigitReader("white")
    feats = {f"slot{i}": ([], []) for i in range(10)}
    feats["cannon"] = ([], [])
    imgs = {}
    ok_m = ok_b = 0
    for j, l in enumerate(labels):
        img = cv2.imread(os.path.join(pack, l["frame"]))
        if test[j]:
            imgs[j] = img
            continue
        ok_m += money.harvest(layout.crop(img, lay["money"]), f"{l['money']}/{l['maxMoney']}c")
        cam = Camera(**l["cam"])
        for b in ("ebase", "ubase"):
            win, _ = base_window(img, cam.to_screen(l[b][2]))
            if win is None:
                continue
            text = f"{max(l[b][0], 0)}/{l[b][1]}"
            rows = [r for r in base.find_rows(win) if r[2] == len(text)]
            if len(rows) == 1:
                x0, y0, x1, y1 = rows[0][1]
                ok_b += base.harvest(win[y0:y1, x0:x1], text)
        for i, (p, c, mc) in enumerate(l["slots"]):
            lit = p >= 0 and c == 0 and l["money"] >= p
            feats[f"slot{i}"][0].append(tiny(layout.crop(img, lay["slots"][i])))
            feats[f"slot{i}"][1].append(lit)
        feats["cannon"][0].append(tiny(layout.crop(img, lay["cannon"])))
        feats["cannon"][1].append(l["cannon"] >= l["maxCannon"])
    money.finish()
    base.finish()
    n_train = int((~test).sum())
    log(f"digits learned: money from {ok_m}/{n_train} frames ({''.join(money.chars)}), "
        f"base HP from {ok_b} base labels ({''.join(base.chars)})")
    digits.save({"money": money, "base": base}, os.path.join(pack, "digits.json"))
    rng = np.random.default_rng(0)
    arrays = {}
    for k, (X, y) in feats.items():
        X, y = np.array(X, np.float32), np.array(y, bool)
        if len(X) > 600:                                  # keep the bank small, balanced-ish
            keep = rng.choice(len(X), 600, replace=False)
            X, y = X[keep], y[keep]
        arrays[f"{k}_X"], arrays[f"{k}_y"] = X, y
    np.savez_compressed(os.path.join(pack, "hud.npz"), **arrays)

    # ---- check on the held-out battle ----
    hud = Hud(pack, lay)
    worker_max = {v[0] for v in meta["worker"].values()}
    m_ok = b_ok = b_n = b_none = s_ok = s_n = c_ok = 0
    for j, img in imgs.items():
        l = labels[j]
        m_ok += hud.money(img, worker_max) == (l["money"], l["maxMoney"])
        cam = Camera(**l["cam"])
        for b in ("ebase", "ubase"):
            sx = cam.to_screen(l[b][2])
            if 0 <= sx < img.shape[1]:
                r = hud.base_hp(img, sx, l[b][1])
                b_n += 1
                b_none += r is None
                b_ok += r == max(l[b][0], 0)
        lit = hud.slots_lit(img)
        for i, (p, c, mc) in enumerate(l["slots"]):
            if p >= 0:
                s_n += 1
                s_ok += lit[i] == (c == 0 and l["money"] >= p)
        c_ok += hud.cannon_ready(img) == (l["cannon"] >= l["maxCannon"])
    n = max(len(imgs), 1)
    res = {"money": m_ok / n, "base_hp": b_ok / max(b_n, 1), "base_hp_unread": b_none / max(b_n, 1),
           "slots": s_ok / max(s_n, 1), "cannon": c_ok / n}
    log(f"held-out battle ({len(imgs)} frames): money read right {res['money']:.0%}, base HP right {res['base_hp']:.0%} "
        f"(unreadable {res['base_hp_unread']:.0%}, wrong {1 - res['base_hp'] - res['base_hp_unread']:.0%}), "
        f"slot lit right {res['slots']:.0%}, cannon right {res['cannon']:.0%}")
    return res


if __name__ == "__main__":
    learn(sys.argv[1])
