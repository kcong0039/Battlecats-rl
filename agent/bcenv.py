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

N_STATS = 14
SLOT_EXTRA = 7


class Bridge:
    """One JVM running BCU headless."""
    def __init__(self, cp, home, seed=0):
        cmd = ["java", "-Xmx1g", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=4", "-Djava.awt.headless=true",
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


class Episode:
    """State + reward bookkeeping for one battle."""
    REWARD_KEYS = ["enemy_base", "own_base", "bounty", "damage_dealt", "cats_lost", "money_capped",
                   "cannon_idle", "win", "loss"]

    def __init__(self, scenario, feature_names):
        self.sc = scenario
        self.names = feature_names
        self.types = {}          # key -> normalized feature vector
        self.raw_types = {}
        self.s = None
        self.parts = {k: 0.0 for k in self.REWARD_KEYS}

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
        lane = np.zeros((2 * C, BINS), np.float32)
        for dire, key, pos, hp, maxhp in s["ents"]:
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
        ], np.float32)
        slots = np.zeros((10, F + SLOT_EXTRA), np.float32)
        for k, (price, cool, maxc, key) in enumerate(s["slots"]):
            if price < 0 or key < 0:
                slots[k, -1] = 1.0  # empty / unusable slot
                continue
            slots[k, :F] = self.types[key]
            slots[k, F:] = [price / 5000, math.log1p(price) / 9, cool / max(maxc, 1), maxc / 900,
                            float(s["money"] >= price), float(s["money"] >= price and cool == 0), 0.0]
        return {"lane": lane, "stats": stats, "slots": slots}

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
        r["enemy_base"] = 5.0 * eb                                  # push the enemy base
        r["own_base"] = -5.0 * ub                                   # protect your base
        r["bounty"] = 0.5 * s["bounty"] / max(s["maxMoney"], 1000)  # money earned from kills
        r["damage_dealt"] = 1.0 * s["dmg"] / max(s["ebase"][1], 1)  # hurting enemies at all
        r["cats_lost"] = -0.5 * s["lost"] / max(s["maxMoney"], 1000)  # money thrown away on dying cats
        capped = s["maxMoney"] > 0 and s["money"] >= 0.98 * s["maxMoney"]
        ready = sum(1 for p, c, _, _ in s["slots"] if p >= 0 and c == 0)
        r["money_capped"] = -(0.01 + 0.002 * ready) if capped else 0.0   # wasted income + idle cooldowns
        enemies = any(e[0] == 1 for e in s["ents"])
        r["cannon_idle"] = -0.005 if (s["cannon"] >= s["maxCannon"] and enemies) else 0.0
        r["win"] = r["loss"] = 0.0
        if s["result"] > 0:
            r["win"] = 10.0 + 10.0 * (1 - s["time"] / (MAX_SECONDS * 30))  # faster wins pay more
        elif s["result"] < 0:
            r["loss"] = -5.0
        for k, v in r.items():
            self.parts[k] += v
        return sum(r.values())


# ---------------------------------------------------------------- scenarios
USER_LINEUP = ["0:2", "1:2", "2:2", "3:2", "4:2", "5:2", "6:2", "7:2", "8:2", "25:1"]

def stage_pool():
    pool = []
    for st in range(47):
        for star in range(3):
            pool.append(("000003", 9, st, star))               # Empire of Cats ch.1-3
    for st, star in ((47, 0), (49, 1), (50, 2)):
        pool.append(("000003", 9, st, star))                    # the three Moons
    for m in (3, 4, 5, 6, 7, 8):                                # ItF and CotC ch.1-3
        for st in range(48):
            pool.append(("000003", m, st, 0))
    return pool


class Curriculum:
    """Samples stages the agent sometimes wins and sometimes loses (most to learn there)."""
    def __init__(self, pool, rng):
        self.pool, self.rng = pool, rng
        self.p = {sc: 0.5 for sc in pool}
        self.n = {sc: 0 for sc in pool}

    def sample(self):
        w = np.array([0.05 + self.p[s] * (1 - self.p[s]) + (0.3 if self.n[s] == 0 else 0) for s in self.pool])
        i = self.rng.choice(len(self.pool), p=w / w.sum())
        return self.pool[i]

    def update(self, sc, won):
        self.n[sc] += 1
        self.p[sc] = 0.9 * self.p[sc] + 0.1 * float(won)


def random_lineup(rng, swap_prob=0.35):
    lv = int(rng.integers(10, 31))
    lu = [f"{u}:{lv + int(rng.integers(-3, 4))}" for u in USER_LINEUP]
    lu = [f"{x.split(':')[0]}:{x.split(':')[1]}:{max(1, int(x.split(':')[2]))}" for x in lu]
    if rng.random() < swap_prob:   # swap a few cats so it can't memorize one team
        for _ in range(int(rng.integers(1, 4))):
            k = int(rng.integers(0, 10))
            u = int(rng.integers(9, 60))
            lu[k] = f"{u}:{int(rng.integers(0, 3))}:{lv}"
    return lu


class VecBattle:
    """N parallel BCU battles; steps them all at once."""
    def __init__(self, n, cp, home, seed=0, curriculum=True, fixed=None):
        self.rng = np.random.default_rng(seed)
        self.bridges = [Bridge(cp, home) for _ in range(n)]
        self.names = self.bridges[0].feature_names
        self.cur = Curriculum(stage_pool(), self.rng)
        self.fixed = fixed  # (stage tuple, lineup list, treasures) to pin a scenario
        self.eps = [None] * n
        for i in range(n):
            self._reset(i)

    def _scenario(self):
        if self.fixed:
            return self.fixed
        return (self.cur.sample(), random_lineup(self.rng), "none" if self.rng.random() < 0.5 else "max")

    def _reset(self, i):
        for attempt in range(5):
            sc = self._scenario()
            (mc, m, st, star), lu, tr = sc
            self.bridges[i].send(f"reset {int(self.rng.integers(1 << 62))} {mc} {m} {st} {star} {tr} {','.join(lu)}")
            s = self.bridges[i].recv()
            if "error" not in s:
                ep = Episode(sc, self.names)
                ep.absorb(s)
                self.eps[i] = ep
                return
        raise RuntimeError(f"could not start a battle: {s}")

    def observe(self):
        obs = [e.obs() for e in self.eps]
        return ({k: np.stack([o[k] for o in obs]) for k in obs[0]}, np.stack([e.mask() for e in self.eps]))

    def step(self, actions):
        for b, a in zip(self.bridges, actions):
            a = int(a)
            bridge_act = -1 if a == 0 else (a - 1 if a <= 10 else (10 if a == 11 else 11))
            b.send(f"step {bridge_act} {FRAMES_PER_STEP}")
        rewards, dones, infos = np.zeros(len(self.bridges), np.float32), np.zeros(len(self.bridges), bool), []
        for i, b in enumerate(self.bridges):
            s = b.recv()
            ep = self.eps[i]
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
                info = {"result": s["result"], "seconds": s["time"] / 30, "stage": ep.sc[0],
                        "parts": dict(ep.parts), "enemy_base_left": s["ebase"][0] / s["ebase"][1]}
                self._reset(i)
            infos.append(info)
        return rewards, dones, infos

    def close(self):
        for b in self.bridges:
            b.close()
