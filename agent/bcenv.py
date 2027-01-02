"""Battle Cats environment v2: generic across stages and lineups.

Units and enemies are described by what they ARE (HP, DPS, range, speed, traits,
abilities, bounty), never by name, so the agent can transfer what it learns
("tanky floating enemy approaching -> deploy anti-floating cat") to stages and
lineups it has never seen.
"""
import json
import math
import os
import random
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BINS = 48             # battlefield slices from enemy base to cat base
FRAMES_PER_STEP = 10  # 1/3 second of game time per decision
MAX_SECONDS = 600

# ---------------------------------------------------------------- features
def norm_type_features(raw, names):
    """Squash raw unit stats into roughly 0-1 ranges."""
    f = np.array(raw, np.float32)
    out = f.copy()
    idx = {n: i for i, n in enumerate(names)}
    out[idx["hp"]] = math.log1p(f[idx["hp"]]) / 14
    out[idx["dps"]] = math.log1p(f[idx["dps"]]) / 10
    out[idx["range"]] = f[idx["range"]] / 800
    out[idx["speed"]] = f[idx["speed"]] / 40
    out[idx["knockbacks"]] = f[idx["knockbacks"]] / 10
    out[idx["attack_interval"]] = f[idx["attack_interval"]] / 10
    out[idx["value"]] = math.log1p(f[idx["value"]]) / 9
    return np.clip(out, 0, 3)

LANE_EXTRA = 6   # enemy fight state per column (Dec 17): foreswing, backswing, knocked back, frozen, slowed, weakened
N_STATS = 22   # 14 battle stats + 6 about upcoming base-HP triggers (bosses) + 2 about stage restrictions
SLOT_EXTRA = 11   # price, cost, cooldown x2, affordable, ready, empty + 4 meat-shield cover features


class Bridge:
    """One JVM running BCU headless."""
    def __init__(self, cp, home, seed=0, heap="1g"):
        cmd = ["java", f"-Xmx{heap}", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=4", "-Djava.awt.headless=true",
               f"-Dbcu.home={home}", "-cp", cp, "Bridge2"]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        hello = json.loads(self.p.stdout.readline())
        self.feature_names = hello["features"]

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def recv(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("bridge died")
        return json.loads(line)

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def readiness(s):
    """How ready are we for a big wave? 0 = broke, 1 = full wallet, max worker level, cannon charged, all cats ready."""
    usable = [(p, c) for p, c, _, _ in s["slots"] if p >= 0]
    ready = sum(1 for p, c in usable if c == 0) / max(len(usable), 1)
    return float(np.mean([s["money"] / max(s["maxMoney"], 1), s["workLv"] / 8,
                          s["cannon"] / max(s["maxCannon"], 1), ready]))


def trigger_stats(s):
    """Upcoming enemy waves that spawn when the enemy base drops below a % of its HP (e.g. ItF Moon bosses).
    Bridge sends [threshold %, is boss, count, total HP, total DPS] for each pending one, nearest first."""
    trig = s.get("triggers", [])
    if not trig:
        return [1.0, 0.0, 0.0, 0.0, 0.0, readiness(s)]
    thr, boss, _, hp, dps = trig[0]
    ebf = s["ebase"][0] / max(s["ebase"][1], 1)
    return [ebf - thr / 100, float(boss), math.log1p(hp) / 20, math.log1p(dps) / 14, len(trig) / 5, readiness(s)]


class Episode:
    """State + reward bookkeeping for one battle."""
    REWARD_KEYS = ["enemy_base", "own_base", "bounty", "damage_dealt", "cats_lost", "shield_lost", "money_capped",
                   "cannon_idle", "boss_prepared", "wallet_build", "outrange", "interrupt", "cannon_value", "backswing", "cc_window",
                   "cc_chain", "shield_timing", "boss_ready", "win", "loss"]

    lim = {}                                  # stage restrictions (set by VecBattle)

    def __init__(self, scenario, feature_names):
        self.sc = scenario
        self.names = feature_names
        self.ix = {n: i for i, n in enumerate(feature_names)}
        self.types = {}          # key -> normalized feature vector
        self.raw_types = {}
        self.s = None
        self.parts = {k: 0.0 for k in self.REWARD_KEYS}
        self.cannon_t, self.cannon_hit = -10 ** 9, set()   # when our cannon last fired, enemies it knocked back
        self.cc_last = {}                                   # enemy id -> last frame it was frozen / slowed / knocked back

    def absorb(self, s):
        for key, raw, name in s.get("types", []):
            self.raw_types[key] = (raw, name)
            self.types[key] = norm_type_features(raw, self.names)
        self.s = s

    # ---- observation ----
    def obs(self):
        s, F = self.s, len(self.names)
        e_pos, u_pos = s["ebase"][2], s["ubase"][2]
        span = max(u_pos - e_pos, 1.0)
        C = F + 3
        lane = np.zeros((2 * C + LANE_EXTRA, BINS), np.float32)
        for e in s["ents"]:                                # enemy fight state goes after both sides' channels
            if e[0] == 1 and len(e) >= 9:
                b = int(np.clip((e[2] - e_pos) / span * BINS, 0, BINS - 1))
                x = 2 * C
                lane[x + 0, b] += e[6] == 1
                lane[x + 1, b] += e[6] == 2
                lane[x + 2, b] += e[7] == 1
                lane[x + 3, b] += e[8] & 1 > 0
                lane[x + 4, b] += e[8] & 2 > 0
                lane[x + 5, b] += e[8] & 4 > 0
        for dire, key, pos, hp, maxhp, *_ in s["ents"]:
            side = 0 if dire == 1 else C
            b = int(np.clip((pos - e_pos) / span * BINS, 0, BINS - 1))
            frac = hp / max(maxhp, 1)
            lane[side + 0, b] += 1.0                       # how many units
            lane[side + 1, b] += frac                      # how healthy
            lane[side + 2, b] += math.log1p(hp) / 14       # how much HP is there
            lane[side + 3: side + C, b] += frac * self.types[key]
        stats = np.array([
            s["money"] / 5000, s["maxMoney"] / 5000, s["money"] / max(s["maxMoney"], 1), s["workLv"] / 8,
            s["upgradeCost"] / 5000, float(s["money"] > s["upgradeCost"] and s["workLv"] < 8),
            s["cannon"] / max(s["maxCannon"], 1), float(s["cannon"] >= s["maxCannon"]),
            s["ebase"][0] / s["ebase"][1], s["ubase"][0] / s["ubase"][1],
            math.log1p(s["ebase"][1]) / 16, s["time"] / (MAX_SECONDS * 30),
            len([e for e in s["ents"] if e[0] == 1]) / 20, len([e for e in s["ents"] if e[0] == -1]) / 20,
            *trigger_stats(s),
            # stage restrictions the deploys must respect: max cats on the field (and are we at it), one row only
            self.lim.get("num", 0) / 20,
            float(self.lim.get("num", 0) > 0 and len([e for e in s["ents"] if e[0] == -1]) >= self.lim["num"]),
        ], np.float32)
        slots = np.zeros((10, F + SLOT_EXTRA), np.float32)
        for k, (price, cool, maxc, key) in enumerate(s["slots"]):
            if price < 0 or key < 0:
                slots[k, F + 6] = 1.0  # empty / unusable slot
                continue
            slots[k, :F] = self.types[key]
            slots[k, F:] = [price / 5000, math.log1p(price) / 9, cool / max(maxc, 1), maxc / 900,
                            float(s["money"] >= price), float(s["money"] >= price and cool == 0), 0.0,
                            *self.cover(key)]
        return {"lane": lane, "stats": stats, "slots": slots}

    def outranged_share(self, s):
        """Share of our attacking cats' DPS that comes from cats outranging every enemy that could hit them:
        an enemy is within the cat's range in front of it, and no enemy's range reaches the cat."""
        ix = self.ix
        enemies = [(p, self.raw_types[k][0]) for d, k, p, *_ in s["ents"] if d == 1 and k in self.raw_types]
        if not enemies:
            return 0.0
        safe = total = 0.0
        for d, k, p, *_ in s["ents"]:
            if d == 1 or k not in self.raw_types:
                continue
            raw = self.raw_types[k][0]
            gaps = [p - ep for ep, _ in enemies if ep <= p]          # enemies in front of this cat (lower pos)
            if not gaps or min(gaps) > raw[ix["range"]]:
                continue                                             # nothing to hit: not attacking
            dps = max(raw[ix["dps"]], 0.0)
            total += dps
            if all(p - ep > er[ix["range"]] for ep, er in enemies if ep <= p):
                safe += dps
        return safe / total if total > 0 else 0.0

    def cover(self, key):
        """Would this cat be protected if deployed now? It walks up until the enemy front is in its range,
        so it stands about `range` behind the front. Meat shield = our cats between it and the enemy front.
        Returns [shield HP, shield count, seconds the shield lasts vs the front enemies' DPS, outranged]."""
        s, ix = self.s, self.ix
        raw = self.raw_types[key][0]
        rng_ = max(raw[ix["range"]], 1.0)
        enemies = [(e[2], e[1], e[3]) for e in s["ents"] if e[0] == 1]
        if not enemies:
            return [0.0, 0.0, math.log1p(60) / 5, 0.0]
        front = max(p for p, _, _ in enemies)            # enemies walk toward our base (higher pos)
        stand = front + rng_
        shield = [(p, hp) for d, _, p, hp, *_ in s["ents"] if d != 1 and front - 50 <= p < stand]
        shield_hp = sum(hp for _, hp in shield)
        near = [(k2, hp) for p, k2, hp in enemies if p >= front - 400]
        dps = sum(self.raw_types[k2][0][ix["dps"]] for k2, _ in near if k2 in self.raw_types)
        reach = max((self.raw_types[k2][0][ix["range"]] for k2, _ in near if k2 in self.raw_types), default=0.0)
        secs = shield_hp / max(dps, 1.0)
        return [math.log1p(shield_hp) / 14, len(shield) / 10, math.log1p(min(secs, 600)) / 6.5, min(reach / rng_, 3) / 3]

    def mask(self):
        s = self.s
        m = np.zeros(13, bool)
        m[0] = True
        for k, (price, cool, _, _) in enumerate(s["slots"]):
            m[1 + k] = price >= 0 and cool == 0 and s["money"] >= price
        m[11] = s["workLv"] < 8 and s["money"] > s["upgradeCost"]
        m[12] = s["cannon"] >= s["maxCannon"]
        return m

    # ---- reward: everything a player watches ----
    def reward(self, prev, s):
        eb = (prev["ebase"][0] - s["ebase"][0]) / s["ebase"][1]
        ub = (prev["ubase"][0] - s["ubase"][0]) / s["ubase"][1]
        r = {}
        r["enemy_base"] = 1.0 * eb                                  # push the enemy base (small: winning is what counts)
        r["own_base"] = -5.0 * ub                                   # protect your base
        r["bounty"] = 0.5 * s["bounty"] / max(s["maxMoney"], 1000)  # money earned from kills
        r["damage_dealt"] = 0.3 * s["dmg"] / max(s["ebase"][1], 1)  # hurting enemies at all (small: don't farm)
        r["cats_lost"] = -0.5 * s["lost"] / max(s["maxMoney"], 1000)  # money thrown away on dying cats (>=200c only)
        # k4f: a tiny cost for cheap cats (meat shields, <200c) dying, so it doesn't over-shield and drain the wallet
        # halved Dec 17 (it averaged -1.7 a battle, nearly as much as losing real cats)
        r["shield_lost"] = -0.075 * s.get("lost_cheap", 0) / 1000
        # k4f (Dec 17): outranging matters most. Of this step's damage, the share dealt by cats that have an
        # enemy in range but that no enemy can reach pays again, 3x the damage_dealt rate (0.6 -> 0.9 on Dec 17
        # after phase 1 showed outrange flat at ~1 a battle).
        r["outrange"] = 0.9 * s["dmg"] / max(s["ebase"][1], 1) * self.outranged_share(s) if s["dmg"] > 0 else 0.0
        capped = s["maxMoney"] > 0 and s["money"] >= 0.98 * s["maxMoney"]
        ready = sum(1 for p, c, _, _ in s["slots"] if p >= 0 and c == 0)
        r["money_capped"] = -(0.01 + 0.002 * ready) if capped else 0.0   # wasted income + idle cooldowns
        enemies = any(e[0] == 1 for e in s["ents"])
        r["cannon_idle"] = -0.005 if (s["cannon"] >= s["maxCannon"] and enemies) else 0.0
        # Boss awareness: some stages hold back a boss / big army until the enemy base drops below X% HP.
        # Crossing that line prepared (full wallet, maxed worker, cannon and cats ready) pays; crossing it broke costs.
        before = {t[0]: t for t in prev.get("triggers", [])}
        after = {t[0] for t in s.get("triggers", [])}
        r["boss_prepared"] = 0.0
        for thr, t in before.items():
            if thr not in after and s["result"] == 0:
                r["boss_prepared"] += (3.0 if t[1] else 1.0) * (readiness(prev) - 0.5)
        # While a trigger is still pending, investing in the wallet (worker level) is a good use of time.
        # Worker levels (more income, bigger wallet) pay off in every battle; a bit more before a boss trigger.
        # k4f (Dec 17): it almost never upgraded (P ~0.05% when affordable). Bigger reward, but for SMART upgrades:
        #   0.5 a level (0.75 while a boss trigger is pending), up from 0.1 / 0.15,
        #   x timing: full in the first 60 s, falling to 0.3x by 4 min (a late level has little time to pay back),
        #   x safety: 0.3x if our base was hit this step (money should go to defense then),
        #   x waste: 1.3x if the wallet was nearly full (that income would have been lost anyway).
        lv = s["workLv"] - prev["workLv"]
        if lv > 0:
            secs = s["time"] / 30
            timing = 1.0 if secs <= 60 else max(0.3, 1.0 - 0.7 * (secs - 60) / 180)
            safety = 0.3 if ub > 0 else 1.0
            waste = 1.3 if prev["maxMoney"] > 0 and prev["money"] >= 0.8 * prev["maxMoney"] else 1.0
            r["wallet_build"] = (0.75 if before else 0.5) * lv * timing * safety * waste
        else:
            r["wallet_build"] = 0.0
        # Phase 2 (k4f, Dec 17): needs the bridge's per-enemy fields [.., id, phase, kb, cc] (phase 1 = foreswing).
        r["interrupt"] = r["cannon_value"] = r["backswing"] = r["cc_window"] = 0.0
        if s["ents"] and len(s["ents"][0]) >= 9:
            pe = {e[5]: e for e in prev["ents"] if e[0] == 1 and len(e) >= 9}
            big = max((e[4] for e in pe.values()), default=1)
            if prev.get("maxCannon", 0) and prev["cannon"] >= prev["maxCannon"] and s["cannon"] < prev["cannon"]:
                self.cannon_t, self.cannon_hit = s["time"], set()            # we just fired the cannon
            by_cannon = s["time"] - self.cannon_t <= 60                      # within 2 s of firing
            for e in s["ents"]:
                if e[0] != 1 or e[7] != 1 or e[5] not in pe or pe[e[5]][7] == 1:
                    continue                                                 # only enemies newly knocked back
                if pe[e[5]][6] == 1:     # it was winding up an attack: interrupted (3x if our cannon did it)
                    r["interrupt"] += (0.03 + 0.07 * e[4] / max(big, 1)) * (3.0 if by_cannon else 1.0)
                if by_cannon and e[5] not in self.cannon_hit and len(self.cannon_hit) < 10:
                    self.cannon_hit.add(e[5])
                    r["cannon_value"] += 0.03                                # each enemy the shot knocks back
            r["interrupt"] = min(r["interrupt"], 0.4)
            # Phase 3 (Dec 18): damage landed on big enemies (>=30% of the biggest one's HP) while they can't
            # answer: in their backswing / waiting to attack again ("backswing"), or frozen, slowed or knocked
            # back ("cc_window", what rushers and kamikazes are for). Paid on top of damage_dealt.
            eb_hp = max(s["ebase"][1], 1)
            for e in s["ents"]:
                o = pe.get(e[5]) if e[0] == 1 else None
                if o is None or e[4] < 0.3 * big or o[3] <= e[3]:
                    continue
                hit = (o[3] - e[3]) / eb_hp
                if o[6] == 2 and not (o[7] or o[8] & 3):
                    r["backswing"] += 0.3 * hit
                elif o[7] or o[8] & 3:
                    r["cc_window"] += 1.0 * hit
        # Phase 4 (Dec 19):
        # cc_chain: a big enemy put under crowd control again within 1 s of the last one wearing off
        # (freeze -> slow -> knockback ... keeps it from ever attacking). Up to 0.12 per chain, 0.3 a step.
        # shield_timing: a cheap cat (< 200c, a meat shield) sent out just as a strong enemy is about to reach
        # our front line pays a little (0.01, at most 0.6 a battle); one sent out with no enemy near costs 0.01.
        # boss_ready: when a boss trigger fires, our 3 most expensive cats being off cooldown pays
        # (they are what answers the boss), on top of boss_prepared's overall readiness.
        r["cc_chain"] = r["shield_timing"] = r["boss_ready"] = 0.0
        if s["ents"] and len(s["ents"][0]) >= 9:
            for e in s["ents"]:
                if e[0] != 1:
                    continue
                under = e[7] == 1 or e[8] & 3 > 0
                o = pe.get(e[5])
                if under and o is not None and not (o[7] == 1 or o[8] & 3) and e[4] >= 0.3 * big \
                        and s["time"] - self.cc_last.get(e[5], -10 ** 9) <= 30:
                    r["cc_chain"] += 0.04 + 0.08 * e[4] / max(big, 1)
                if under:
                    self.cc_last[e[5]] = s["time"]
            r["cc_chain"] = min(r["cc_chain"], 0.3)
        ix = self.ix
        for k, (o, n) in enumerate(zip(prev["slots"], s["slots"])):
            if not (0 <= o[0] < 200 and o[1] == 0 and n[1] > 0):
                continue                                                     # a cheap cat deployed this step
            cats = [e[2] for e in s["ents"] if e[0] != 1]
            front = min(cats) if cats else s["ubase"][2]
            span = max(s["ubase"][2] - s["ebase"][2], 1.0)
            near = [e for e in s["ents"] if e[0] == 1 and e[1] in self.raw_types]
            threat = any(front - e[2] <= self.raw_types[e[1]][0][ix["range"]] + 250 and e[4] >= 0.3 * big
                         for e in near) if s["ents"] and len(s["ents"][0]) >= 9 else False
            closest = min((front - e[2] for e in near), default=span)
            if threat and self.parts["shield_timing"] + r["shield_timing"] < 0.6:   # capped at 0.6 a battle
                r["shield_timing"] += 0.01                                   # (0.03 uncapped paid ~3.8: spam)
            elif not threat and closest > span / 3:
                r["shield_timing"] -= 0.01
        for thr, t in before.items():
            if thr not in after and s["result"] == 0 and t[1]:
                top = sorted((p, c) for p, c, _, _ in prev["slots"] if p >= 0)[-3:]
                if top:
                    r["boss_ready"] += 1.0 * (sum(c == 0 for _, c in top) / len(top) - 0.5)
        r["win"] = r["loss"] = 0.0
        if s["result"] > 0:
            r["win"] = 30.0 + 5.0 * (1 - s["time"] / (MAX_SECONDS * 30))   # winning is the goal; faster pays a bit more
        elif s["result"] < 0:
            r["loss"] = -10.0
        for k, v in r.items():
            self.parts[k] += v
        return sum(r.values())


# ---------------------------------------------------------------- scenarios
USER_LINEUP = ["0:2", "1:2", "2:2", "3:2", "4:2", "5:2", "6:2", "7:2", "8:2", "25:1"]

# Map collections to train on (BCU ids): main chapters (EoC/ItF/CotC + zombie outbreaks + Aku realms),
# Stories of Legend, Uncanny Legends, and event stages.
COLLECTIONS = ["000003", "000000", "000013", "000001"]
EOC_MAPS = {9, 0, 1, 2}     # Empire of Cats and its zombie outbreaks


# Stage groups that training can focus on (--focus). ItF Moons: Into the Future ch.1-3 "Moon" stages, where
# a boss (and on ch.2/3 a big army) is held back until the enemy base drops below 70-75%.
SOL_STAGES = [8, 8, 8, 8, 6, 8, 8, 8, 8, 6, 8, 8, 8, 6, 6, 8, 8, 6, 6, 8, 6, 6, 6, 6, 8, 8, 8, 6, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 1]   # stages per SoL subchapter (BCU data)
FOCUS = {
    "itfmoons": [("000003", 3, 47, 0), ("000003", 4, 47, 0), ("000003", 5, 47, 0)],
    # CotC Moons (Cat God, warping Shibalien Elites / Star Pengs, starred aliens). The agent can't scratch them yet,
    # so this group is a ladder: every CotC stage in story order, and training climbs it (see FOCUS_LADDERS)
    "cotcmoons": [("000003", m, st, 0) for m in (6, 7, 8) for st in range(48)],
    # mid-to-late Stories of Legend (subchapters 19-49, crown 1), climbed in story order (k4f, Dec 5)
    "solmid": [("000000", m, st, 0) for m in range(18, 49) for st in range(SOL_STAGES[m])],
    # all of Empire of Cats (map 9: stages 0-46 x chapters 1-3 + the 3 Moons) and Into the Future (maps 3-5)
    "eocitf": ([("000003", 9, st, ch) for ch in range(3) for st in range(47)]
               + [("000003", 9, 47, 0), ("000003", 9, 49, 1), ("000003", 9, 50, 2)]
               + [("000003", m, st, 0) for m in (3, 4, 5) for st in range(48)]),
}


def treasures_for(stage, rng):
    """Treasures for this stage: "p:E:I:C:A:S". k4f's rule (Dec 5): the whole current chapter's treasures and
    crystals (as if the player farmed the chapter first), plus every earlier chapter, all superior.
    E, I, C = chapters of Empire of Cats, Into the Future and Cats of the Cosmos treasures (0-3 each); within the
    current chapter, the share of stages before this one. k4f's rule: all of those treasures are superior
    (top quality).
    A, S = ItF / CotC crystals, which weaken aliens (ItF aliens start at 700% strength, each crystal set
    completed takes 100% off; 2 sets per chapter, BCU counts 600 for all 6). Players collect these as they
    clear, so they follow chapter progress without the quality penalty."""
    mc, m, st, star = stage
    q = lambda: 1.0                                      # superior treasures (k4f)
    E = I = C = 0.0
    Ip = Cp = 0.0                                        # raw chapter progress for crystals
    if mc == "000003" and m == 9:                        # Empire of Cats: star picks the chapter; Moons 47/49/50
        ch = 1 if st == 47 else 2 if st == 49 else 3 if st == 50 else star + 1
        E = ch * q()                                     # whole chapter
    elif mc == "000003" and m in (3, 4, 5):              # Into the Future ch.1-3 (Moon = stage 47)
        Ip = m - 3 + 1                                   # whole chapter
        E, I = 3 * q(), Ip * q()
    elif mc == "000003" and m in (6, 7, 8):              # Cats of the Cosmos ch.1-3
        Ip, Cp = 3, m - 6 + 1                            # whole chapter
        E, I, C = 3 * q(), 3 * q(), Cp * q()
    elif mc == "000003" and m in (0, 1, 2):              # zombie outbreaks of EoC: after EoC, during ItF
        Ip = rng.uniform(0, 3)
        E, I = 3 * q(), Ip * q()
    elif mc == "000013":                                 # Uncanny Legends: far beyond the main chapters
        Ip, Cp = 3, 3
        E, I, C = 3 * q(), 3 * q(), 3 * q()
    elif mc == "000000":                                 # Stories of Legend: EoC+ItF done; usual order is CotC
        Ip, Cp = 3, (0 if m < 18 else 2)                 # ch.1-2 before SoL 19-49 (whole chapters, superior)
        E, I, C = 3 * q(), 3 * q(), Cp * q()
    else:                                                # events, other: EoC+ItF done, some CotC
        Ip, Cp = 3, rng.uniform(0, 3)
        E, I, C = 3 * q(), 3 * q(), Cp * q()
    A = 600 * Ip / 3
    if mc == "000003" and m in (6, 7, 8):
        # exact CotC crystal drops: each chapter has 5 anti-Starred-Alien treasure groups on stages 1-5, 10-14,
        # 19-23, 28-32, 37-41 (1-based). A superior treasure takes 20% off (100% per full group, starred aliens
        # start at 1600%). Every crystal from earlier chapters plus those on stages before this one.
        S = 500 * (m - 6 + 1)                            # whole chapter's crystals (k4f, Dec 5)
    else:
        S = 1500 * Cp / 3
    return f"p:{E:.3f}:{I:.3f}:{C:.3f}:{A:.0f}:{S:.0f}"


COTC_CRYSTAL_STAGES = [i for a in (0, 9, 18, 27, 36) for i in range(a, a + 5)]   # 0-based stage ids


# k4f's ItF Moon comp: Mohawk, Eraser, Catellite, Neo Psychocat, Can Can, Catyphoon, Courier, Marinmizu,
# Bazibastra, Bahamut (Crazed form), all lv30. Used for ~30% of focus battles (and as the fixed test lineup);
# the rest use built lineups so the agent doesn't overfit to one team.
# Ladder groups: battles go to the "frontier", the first stages in story order the agent doesn't yet win
# reliably (curriculum win rate p < 0.6 or fewer than 5 tries), plus the next few; stages it keeps failing
# ("walls") are set aside to 20% of ladder battles so they can't block the climb. 15% go to the group's goal
# stages (the Moons) so the agent keeps seeing them.
FOCUS_LADDERS = {"cotcmoons": {"goals": [("000003", m, 47, 0) for m in (6, 7, 8)], "window": 6},
                 # SoL: the "goals" are the ItF Moons, so 15% of SoL-focus battles keep ItF from being forgotten
                 "solmid": {"goals": [("000003", m, 47, 0) for m in (3, 4, 5)], "window": 8, "goal_frac": 0.3,
                            # k4f (Dec 15): it must keep beating all of EoC and ItF -> 15% review battles there
                            "review": "eocitf", "review_frac": 0.15}}


def ladder_pick(group, cur, rng):
    lad = FOCUS_LADDERS[group]
    if rng.random() < lad.get("goal_frac", 0.15):
        # Jan 2 (k4f: more Moon practice): goals it hasn't mastered get most of these battles. Uniform picks gave
        # ch1 Moon (p 1.0) a third of them while ch3 Moon sat at 0.11. Weight 1.1 - p: ch1 ~0.1, ch3 ~1.0.
        g = lad["goals"]
        w = np.array([1.1 - cur.p[cur.index[f]] if f in cur.index else 1.0 for f in g])
        return g[rng.choice(len(g), p=w / w.sum())]
    if "review" in lad and rng.random() < lad["review_frac"] / (1 - lad.get("goal_frac", 0.15)):
        # review: mostly the stages in the review group it doesn't win reliably yet, some of the rest
        rev = FOCUS[lad["review"]]
        w = np.array([(1.05 - cur.p[cur.index[f]]) if f in cur.index and cur.n[cur.index[f]] >= 3 else 1.0
                      for f in rev])
        return rev[rng.choice(len(rev), p=w / w.sum())]
    stages = FOCUS[group]
    p = [cur.p[cur.index[f]] if f in cur.index else 0.5 for f in stages]
    n = [cur.n[cur.index[f]] if f in cur.index else 0 for f in stages]
    ok = [p[i] >= 0.6 and n[i] >= 5 for i in range(len(stages))]
    # a "wall": tried 300+ times and still under 30%. Walls don't hold the ladder up (they'd fill the window and
    # the agent would never see later stages); they get 1 battle in 5 so the agent keeps working on them.
    wall = [n[i] >= 300 and p[i] < 0.3 for i in range(len(stages))]
    # Horizon (Dec 18): stepping over walls let the window run to the end of SoL (subchapter 48), where every
    # stage is hopeless, so most battles taught nothing. Only stages up to `ahead` past the last cleared one count.
    last_ok = max([i for i in range(len(stages)) if ok[i]], default=-1)
    horizon = last_ok + lad.get("ahead", 12)
    walls = [i for i in range(len(stages)) if wall[i] and i <= horizon]
    if walls and rng.random() < 0.2:
        return stages[walls[rng.integers(len(walls))]]
    todo = [i for i in range(len(stages)) if not ok[i] and not wall[i] and i <= horizon][:lad["window"]]
    if not todo:                                   # everything in reach is a wall: work on those
        todo = walls[:lad["window"]]
    front = todo[0] if todo else len(stages)
    done = [i for i in range(front) if ok[i] and rng.random() < 0.1][:2]                 # a little review
    pick = (todo + done) or list(range(len(stages)))
    return stages[pick[rng.integers(len(pick))]]


# Stage-specific lineups found by lineup_search.py (k4f: CotC is diverse, walls need their own teams).
# {"mc,map,stage,star": [[cat specs], ...]}; used in half the battles on that stage.
STAGE_LINEUPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_lineups.json")


def load_stage_lineups():
    try:
        return {tuple(int(x) if i else x for i, x in enumerate(k.split(","))): v
                for k, v in json.load(open(STAGE_LINEUPS_FILE)).items()}
    except (OSError, ValueError):
        return {}


FOCUS_LINEUPS = {
    "itfmoons": ["0:2", "1:2", "376:2", "197:1", "32:2", "267:2", "658:2", "360:1", "359:2", "25:1"],
}


def level_for(stage):
    """k4f's rule: EoC ch.1 = lv10, EoC ch.2-3 = lv20, everything else lv30."""
    mc, m, st, star = stage
    if mc == "000003" and m in EOC_MAPS:
        if m == 9:
            ch = 1 if st == 47 else 2 if st == 49 else 3 if st == 50 else star + 1
        else:
            ch = m + 1                      # outbreak maps 0, 1, 2 = ch.1, 2, 3
        return 10 if ch == 1 else 20
    if mc == "000000":
        # k4f (Dec 18): level cats up as SoL goes on. Subchapters (1-based) 1-25 lv30, 26-32 lv35, 33-40 lv40,
        # 41-49 lv45. The bridge caps each cat at its own max level and puts the rest into plus levels.
        return 30 if m < 25 else 35 if m < 32 else 40 if m < 40 else 45
    return 30


LEVELS = (10, 20, 30, 35, 40, 45)   # every level level_for can return (a lineup catalog is built for each)


def stage_pool(bridge):
    pool = []
    for mc in COLLECTIONS:
        bridge.send(f"maps {mc}")
        maps = bridge.recv().get("maps", [])
        for m, (n, nstars) in enumerate(maps):
            if mc == "000003" and n <= 1:
                continue
            for st in range(n):
                if mc == "000003" and m == 9:
                    if st in (47, 48, 49, 50):
                        continue
                    for star in range(3):
                        pool.append((mc, m, st, star))
                else:
                    for star in range(max(1, nstars)):
                        pool.append((mc, m, st, star))
    pool += [("000003", 9, 47, 0), ("000003", 9, 49, 1), ("000003", 9, 50, 2)]   # the EoC Moons
    pool += [f for f in FOCUS["itfmoons"] if f not in pool]
    return pool


class Curriculum:
    """Favors stages the agent sometimes wins and sometimes loses: that's where it learns most."""
    def __init__(self, pool, rng):
        self.pool, self.rng = pool, rng
        self.p = np.full(len(pool), 0.5)
        self.n = np.zeros(len(pool))
        self.index = {sc: i for i, sc in enumerate(pool)}

    def sample(self):
        w = 0.05 + self.p * (1 - self.p) + 0.3 * (self.n == 0)
        return self.pool[self.rng.choice(len(self.pool), p=w / w.sum())]

    def update(self, sc, won):
        i = self.index.get(sc)
        if i is None:
            return
        self.n[i] += 1
        self.p[i] = 0.9 * self.p[i] + 0.1 * float(won)

    def state(self):
        # stage keys are saved too: the Mac's and the cloud's BCU data can list a different number of stages
        # (5246 vs 5257 in Dec 2026), and matching by position alone silently threw the whole curriculum away
        return {"p": self.p.tolist(), "n": self.n.tolist(), "keys": [",".join(map(str, sc)) for sc in self.pool]}

    def load(self, st):
        if "keys" in st:
            for k, p, n in zip(st["keys"], st["p"], st["n"]):
                sc = tuple(int(x) if i else x for i, x in enumerate(k.split(",")))
                i = self.index.get(sc)
                if i is not None:
                    self.p[i], self.n[i] = p, n
        elif len(st.get("p", [])) == len(self.pool):
            self.p, self.n = np.array(st["p"]), np.array(st["n"])
        else:
            print("curriculum: saved stage list doesn't match this BCU install (%d vs %d stages), starting fresh"
                  % (len(st.get("p", [])), len(self.pool)), flush=True)


class VecBattle:
    """N parallel BCU battles; steps them all at once. Restarts any bridge that crashes."""
    def __init__(self, n, cp, home, seed=0, fixed=None, cache_dir="runs/cache", focus=None, focus_frac=0.6):
        from lineups import build_any, load_catalog, load_unitmeta, owned_units, tier_for
        self._owned, self._tier = owned_units, tier_for
        self._build_lineup = build_any
        self.cp, self.home = cp, home
        self.rng = np.random.default_rng(seed)
        self.bridges = [Bridge(cp, home) for _ in range(n)]
        self.names = self.bridges[0].feature_names
        self.fixed = fixed
        self.focus, self.focus_frac = (FOCUS[focus] if focus else None), focus_frac
        self.focus_name = focus
        self.stage_lineups = load_stage_lineups()
        self.focus_lineup = FOCUS_LINEUPS.get(focus) if focus else None
        # A separate big-memory bridge builds the cat catalogs (cached to disk after the first run).
        b0 = Bridge(cp, home, heap="6g")
        b0.send(f"reset 1 000003 9 0 0 max {','.join(u + ':10' for u in USER_LINEUP)}"); b0.recv()
        self.catalogs = {lv: load_catalog(b0, lv, cache_dir) for lv in LEVELS}
        self.unitmeta = load_unitmeta(b0, cache_dir)
        self.cur = Curriculum(stage_pool(b0), self.rng)
        b0.close()
        self.traits_cache = {}
        self.eps = [None] * n
        for i in range(n):
            self._reset(i)

    def _stage_info(self, b, stage):
        key = tuple(stage)
        if key not in self.traits_cache:
            mc, m, st, star = stage
            b.send(f"stageinfo {mc} {m} {st} {star}")
            r = b.recv()
            self.traits_cache[key] = (r.get("traits", [0] * 17), r.get("lim", {}))
        return self.traits_cache[key]

    def _stage_traits(self, b, stage):
        return self._stage_info(b, stage)[0]

    def _stage_lim(self, b, stage):
        """The stage's restrictions (rarity, cost range, one row only, max cats on field, allowed cats)."""
        return self._stage_info(b, stage)[1]

    def _scenario(self, b):
        if self.fixed:
            return self.fixed
        if self.focus and self.rng.random() < self.focus_frac:
            # harder focus stages come up more often (curriculum win rate p)
            if self.focus_name in FOCUS_LADDERS:
                stage = ladder_pick(self.focus_name, self.cur, self.rng)
            else:
                w = np.array([1.1 - self.cur.p[self.cur.index[f]] if f in self.cur.index else 0.6 for f in self.focus])
                stage = self.focus[self.rng.choice(len(self.focus), p=w / w.sum())]
            if self.focus_lineup and self.rng.random() < 0.3:
                return (stage, [u + f":{level_for(stage)}" for u in self.focus_lineup], treasures_for(stage, self.rng))
        else:
            stage = self.cur.sample()
        lv = level_for(stage)
        if tuple(stage) in FOCUS["itfmoons"] and self.rng.random() < 0.3:     # k4f's ItF comp, as in itfmoons training
            return (stage, [u + f":{lv}" for u in FOCUS_LINEUPS["itfmoons"]], treasures_for(stage, self.rng))
        found = self.stage_lineups.get(tuple(stage))
        if found and self.rng.random() < 0.5:                  # a searched team for this stage
            return (stage, list(found[self.rng.integers(len(found))]), treasures_for(stage, self.rng))
        if lv < 30 and self.rng.random() < 0.4:
            lineup = [u + f":{lv}" for u in USER_LINEUP]          # your EoC team
        else:
            owned = self._owned(self.rng, self.unitmeta, self._tier(stage))   # only cats a player could have by now
            lineup = self._build_lineup(self.rng, self.catalogs[lv], self._stage_traits(b, stage), lv, owned,
                                        lim=self._stage_lim(b, stage))
        treasures = treasures_for(stage, self.rng)          # only treasures earned before this stage
        return (stage, lineup, treasures)

    def _respawn(self, i):
        try:
            self.bridges[i].p.kill()
        except Exception:
            pass
        self.bridges[i] = Bridge(self.cp, self.home)

    def _reset(self, i):
        for attempt in range(8):
            try:
                sc = self._scenario(self.bridges[i])
                (mc, m, st, star), lu, tr = sc
                self.bridges[i].send(f"reset {int(self.rng.integers(1 << 62))} {mc} {m} {st} {star} {tr} {','.join(lu)}")
                s = self.bridges[i].recv()
            except Exception:
                self._respawn(i)
                continue
            if "error" not in s and s["ebase"][1] > 0:
                ep = Episode(sc, self.names)
                ep.lim = self._stage_lim(self.bridges[i], sc[0])
                ep.absorb(s)
                self.eps[i] = ep
                return
            self.cur.update(sc[0], False) if attempt > 5 else None
        raise RuntimeError("could not start a battle after 8 tries")

    def observe(self):
        obs = [e.obs() for e in self.eps]
        return ({k: np.stack([o[k] for o in obs]) for k in obs[0]}, np.stack([e.mask() for e in self.eps]))

    def step(self, actions):
        n = len(self.bridges)
        for b, a in zip(self.bridges, actions):
            a = int(a)
            bridge_act = -1 if a == 0 else (a - 1 if a <= 10 else (10 if a == 11 else 11))
            try:
                b.send(f"step {bridge_act} {FRAMES_PER_STEP}")
            except Exception:
                pass
        rewards, dones, infos = np.zeros(n, np.float32), np.zeros(n, bool), []
        for i in range(n):
            try:
                s = self.bridges[i].recv()
            except Exception:
                s = {"error": "bridge died"}
                self._respawn(i)
            ep = self.eps[i]
            if "error" in s:                       # odd stage the engine can't run: drop it, no reward
                rewards[i], dones[i] = 0.0, True
                infos.append(None)
                self._reset(i)
                continue
            prev = ep.s
            ep.absorb(s)
            r = ep.reward(prev, s)
            timeout = s["time"] >= MAX_SECONDS * 30
            done = s["result"] != 0 or timeout
            if timeout and s["result"] == 0:
                r -= 2.0
            rewards[i], dones[i] = r, done
            info = None
            if done:
                self.cur.update(ep.sc[0], s["result"] > 0)
                info = {"result": s["result"], "seconds": s["time"] / 30, "stage": ep.sc[0], "lineup": ep.sc[1],
                        "treasures": ep.sc[2], "parts": dict(ep.parts), "enemy_base_left": s["ebase"][0] / s["ebase"][1]}
                self._reset(i)
            infos.append(info)
        return rewards, dones, infos

    def close(self):
        for b in self.bridges:
            b.close()
