"""Screenshot -> the same state dict the BCU bridge sends, so agent/bcenv.Episode can build the agent's observation.

Some things are read from the screen every tick, some are tracked from what we did, some come from the stage pack:
  read      money and max money (digits), base HP (digits, when the base is on screen), unit positions and types
            (fieldnet), which deploy buttons are lit and whether the cannon is charged (hud)
  derived   worker level and upgrade cost (max money tells the worker level: each level has its own wallet size),
            camera (where the bases are seen), pending boss triggers (enemy base HP % vs the stage's thresholds)
  tracked   cooldown left on each slot (frames since we saw that deploy go through), cannon charge, battle time
  not seen  unit HP: the game shows no HP bars, so every unit counts as full HP. The agent was trained with exact
            HP fractions; see README "What the agent can't see" for how to close that gap.
"""
import numpy as np

from . import AGENT  # noqa: F401
from bcenv import BINS
from .camera import Camera, solve, zoom_limits, zoomed_out
from .fieldnet import COLS, FieldReader
from .hud import Hud


class Perceiver:
    def __init__(self, pack, meta, lay, device="cpu"):
        self.meta, self.lay = meta, lay
        self.field = FieldReader(pack, device)
        self.hud = Hud(pack, lay)
        self.worker = {int(k): v for k, v in meta["worker"].items()}            # level -> [max money, upgrade cost]
        self.by_max = {v[0]: k for k, v in self.worker.items()}
        self.chans = self.field.chans[:self.field.K]
        self.key = {n: i for i, n in enumerate(self.chans)}                      # unit type name -> key for Episode
        self.e_world, self.u_world = meta["ebase"][2], meta["ubase"][2]
        self.cam = None
        self.cams = []
        self.pending = {}
        self.wallet_scale = None
        self.money, self.max_money = 0, self.worker.get(1, [0, 0])[0]
        self.ebase, self.ubase = meta["ebase"][1], meta["ubase"][1]
        self.cool_until = [0] * 10                 # game frame when each slot's cooldown ends
        self.cannon_from = 0                       # game frame the cannon started charging
        self.rate = meta.get("cannon_rate") or 1.0
        self.sent_types = False
        self.unread = 0                            # ticks in a row the money could not be read (battle over?)
        self.last = {}

    def level_for(self, max_money):
        """Worker level from the wallet size. Your real treasures can make the wallet bigger or smaller than in the
        rehearsal, so the rehearsal's table is scaled by the first wallet size we see (worker level 1 at the start)."""
        if max_money in self.by_max:
            return self.by_max[max_money]
        if self.wallet_scale is None:
            self.wallet_scale = max_money / max(self.worker.get(1, [max_money])[0], 1)
        return min(self.worker, key=lambda lv: abs(self.worker[lv][0] * self.wallet_scale - max_money))

    def deployed(self, k, frame):
        """We saw slot k's deploy go through at this game frame."""
        self.cool_until[k] = frame + self.meta["slots"][k][1]

    def fired(self, frame):
        self.cannon_from = frame

    def ents(self, density, W):
        """Density map (types x screen columns) -> entity list [dire, key, world pos, hp, max hp]."""
        if self.cam is None:
            return []
        span = max(self.u_world - self.e_world, 1.0)
        sx = (np.arange(COLS) + 0.5) / COLS * W
        world = self.cam.to_world(sx)
        b = np.clip(((world - self.e_world) / span * BINS).astype(int), 0, BINS - 1)
        out = []
        for k, name in enumerate(self.chans):
            acc = np.bincount(b, weights=density[k], minlength=BINS)
            raw = self.meta["types"][name]
            hp = raw[0]
            dire = -1 if name.startswith("u") else 1
            for bi in np.flatnonzero(acc > 0.5):
                pos = self.e_world + (bi + 0.5) / BINS * span
                out += [[dire, k, pos, hp, hp]] * int(round(acc[bi]))
        return out

    def _confirm(self, which, reading, current):
        """Base HP only goes down, and a new value counts only once two readings in a row agree (within 2%):
        one misread digit ("1000" for "300000") would otherwise end the battle in the agent's mind."""
        if reading is None or reading > current:
            return current
        prev = self.pending.get(which)
        self.pending[which] = reading
        if prev is not None and abs(prev - reading) <= 0.02 * max(prev, 1) + 1:
            return min(prev, reading) if reading > 0 or prev == 0 else current
        return current

    def state(self, img, frame):
        h, w = img.shape[:2]
        m = self.meta
        money = self.hud.money(img, None)
        if money:
            self.money, self.max_money = money
            self.unread = 0
        else:
            self.unread += 1
        lv = self.level_for(self.max_money)
        density, e_sx, u_sx = self.field.read(img)
        cam = solve(m["len"], self.e_world, self.u_world, e_sx, u_sx, w, h)
        lo, _ = zoom_limits(w, h, m["len"])
        if cam is not None and not (0.6 * lo <= cam.siz <= 2.5 * lo):
            cam = None                                         # a base was misplaced: ignore this reading
            # you leave the camera alone during play, so one noisy reading shouldn't move it: use the median of
            # the last 30 readings
            self.cams.append((cam.siz, cam.pos))
            self.cams = self.cams[-30:]
            self.cam = Camera(float(np.median([c[0] for c in self.cams])), float(np.median([c[1] for c in self.cams])))
        elif self.cam is None:
            self.cam = zoomed_out(w, h, m["len"], 1.0)
        e_sx = self.cam.to_screen(self.e_world)
        u_sx = self.cam.to_screen(self.u_world)
        read_hp = self.lay.get("read_base_hp", True)     # off when the phone's base-HP font isn't learned yet
        eb = self.hud.base_hp(img, e_sx, m["ebase"][1]) if read_hp and 0 <= e_sx < w else None
        ub = self.hud.base_hp(img, u_sx, m["ubase"][1]) if read_hp and 0 <= u_sx < w else None
        self.ebase = self._confirm("e", eb, self.ebase)
        self.ubase = self._confirm("u", ub, self.ubase)
        if self.lay.get("read_slots", True):
            lit = self.hud.slots_lit(img)
        else:                                   # from money and the cooldowns we tracked
            lit = [p >= 0 and bool(nm) and self.money >= p and frame >= self.cool_until[k]
                   for k, (p, _, nm) in enumerate(m["slots"])]
        slots = []
        for k, (price, maxc, name) in enumerate(m["slots"]):
            if price < 0 or not name:
                slots.append([-1, 0, 0, -1])
                continue
            cool = max(0, self.cool_until[k] - frame)
            if lit[k]:
                cool = 0                                       # the button says it's ready: trust it
            elif cool == 0 and self.money >= price:
                cool = 1                                       # dim but affordable: still cooling down
            slots.append([price, cool, maxc, self.key.get(name, -1)])
        max_c = m["maxCannon"]
        cannon = min(max_c, (frame - self.cannon_from) * self.rate)
        ready = self.hud.cannon_ready(img) if self.lay.get("read_cannon", True) else cannon >= max_c
        if ready:
            cannon = max_c
        elif cannon >= max_c:
            cannon = max_c - 1
        epct = 100.0 * self.ebase / max(m["ebase"][1], 1)
        trig = [t for t in m.get("triggers", []) if epct > t[0]]
        result = 1 if self.ebase <= 0 else -1 if self.ubase <= 0 else 0
        s = {"money": self.money, "maxMoney": self.max_money, "workLv": lv,
             "upgradeCost": self.worker.get(lv, [0, 10 ** 9])[1], "cannon": cannon, "maxCannon": max_c,
             "ebase": [self.ebase, m["ebase"][1], self.e_world], "ubase": [self.ubase, m["ubase"][1], self.u_world],
             "slots": slots, "ents": self.ents(density, w), "triggers": trig, "time": frame, "result": result,
             "types": [], "dmg": 0, "bounty": 0, "lost": 0}
        if not self.sent_types:
            s["types"] = [[i, m["types"][n], n] for i, n in enumerate(self.chans)]
            self.sent_types = True
        self.last = {"lit": lit, "cannon_ready": ready, "e_sx": e_sx, "u_sx": u_sx, "money_read": bool(money)}
        return s
