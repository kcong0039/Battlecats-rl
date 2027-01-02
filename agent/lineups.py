"""Builds a sensible 10-cat lineup for a stage from every cat in the game.

Uses the bridge's `catalog` (every cat form's stats/traits/abilities at a given level)
and the stage's enemy traits (`stageinfo`). The recipe, like a player would:
  - 2 meat shields: cheap, fast cooldown, most HP per money
  - counters for the stage's main enemy traits: cats that target that trait with
    strong / resist / massive / insane damage, or freeze / slow / weaken / knockback
  - 1 long-range cat
  - 2 heavy hitters (raw damage and HP, price matters less)
  - fill the rest with the strongest general attackers
Every score weighs what a player weighs: stats, price, cooldown, and rarity. Lower rarity is preferred
(k4f's rule): Normal/Special/Rare get a bonus, Uber and Legend Rare a penalty, so an Uber only makes the
team when it is clearly better for the job. Cooldown matters through "deploys per minute": a cat you can
only place every 2 minutes is worth less than its stats say.
Picks are sampled from the top few candidates so it trains with many different lineups.
"""
import json
import math
import os

import numpy as np

TRAITS = ["red", "floating", "black", "metal", "angel", "alien", "zombie", "aku", "relic",
          "traitless", "eva", "witch", "baron", "beast", "sage", "villain", "infh"]


# rarity ids: 0 normal, 1 special, 2 rare, 3 super rare, 4 uber rare, 5 legend rare
RARITY_PREF = [1.3, 1.25, 1.15, 1.0, 0.8, 0.7]


def cd_factor(respawn_frames):
    """1.0 for a cat you can redeploy every ~2s; drops for long cooldowns (e.g. ~0.55 at 60s, ~0.45 at 2 min)."""
    return 1.0 / (1.0 + (respawn_frames / 1800.0) ** 0.5 * 0.6)


def rarity(cat):
    return RARITY_PREF[min(max(int(cat[2]), 0), 5)]


class Catalog:
    def __init__(self, units, names, owned=None):
        """owned: {unit id: highest form owned}, or None for every cat in the game."""
        self.units, self.names = units, names
        self.ix = {n: i for i, n in enumerate(names)}
        best = {}
        for uid, form, rarity, feat, price, respawn in units:
            if price <= 0 or feat[0] <= 0:
                continue
            if owned is not None and (uid not in owned or form > owned[uid]):
                continue
            if uid not in best or form > best[uid][1]:          # highest form available
                best[uid] = (uid, form, rarity, np.array(feat, float), price, respawn)
        self.cats = list(best.values())

    def restrict(self, owned):
        return Catalog(self.units, self.names, owned)

    def allowed(self, lim):
        """Only cats the stage's restrictions allow (rarity, cost range, allowed/banned cat group)."""
        if not lim:
            return self
        out = Catalog(self.units, self.names, {})
        rare, lo, hi = lim.get("rare", 0), lim.get("min", 0), lim.get("max", 0)
        cost = lambda c: c[4] / 1.5 * lim.get("pmul", 1.5)     # catalog prices are base x1.5; the stage's own multiplier
        group, gtype = set(lim.get("gunits", [])), lim.get("gtype")
        out.cats = [c for c in self.cats
                    if (not rare or (rare >> c[2]) & 1) and (not lo or cost(c) >= lo) and (not hi or cost(c) <= hi)
                    and (gtype is None or (gtype != 0 or c[0] in group) and (gtype != 2 or c[0] not in group))]
        return out

    def f(self, cat, name):
        return cat[3][self.ix[name]]

    def counters(self, trait):
        """Score cats as counters to one enemy trait."""
        t = self.ix["trait_" + trait]
        out = []
        for c in self.cats:
            if c[3][t] < 1:
                continue
            bonus = sum(self.f(c, k) for k in ("abi_strong_vs", "abi_resist", "abi_massive", "abi_insane_resist",
                                                "abi_insane_damage")) * 1.0
            bonus += sum(self.f(c, k) for k in ("proc_stop", "proc_slow", "proc_weak", "proc_kb", "proc_curse")) * 0.7
            if bonus == 0:
                continue
            score = ((1 + bonus) * math.log1p(self.f(c, "dps")) * math.log1p(self.f(c, "hp")) / math.sqrt(c[4] + 50)
                     * cd_factor(c[5]) * rarity(c))
            out.append((score, c))
        return sorted(out, key=lambda x: -x[0])

    def meat_shields(self):
        # HP bought per money, redeployable fast; knockbacks make a shield survive longer
        out = [(self.f(c, "hp") / (c[4] + 10) * (1 + 0.1 * min(self.f(c, "knockbacks"), 5)) * cd_factor(c[5]) * rarity(c), c)
               for c in self.cats if c[4] <= 450 and c[5] <= 330]
        return sorted(out, key=lambda x: -x[0])

    def long_range(self):
        out = [(math.log1p(self.f(c, "dps")) * math.log1p(self.f(c, "hp")) * self.f(c, "range") / math.sqrt(c[4] + 50)
                * cd_factor(c[5]) * rarity(c), c) for c in self.cats if self.f(c, "range") >= 450]
        return sorted(out, key=lambda x: -x[0])

    def trait_match(self, c, stage_traits):
        """1.3x for a cat whose trait abilities (strong / massive / resist / procs) hit this stage's enemies,
        0.9x for one whose trait abilities only hit enemies that aren't here (paid for a bonus it won't use)."""
        targets = [i for i, n in enumerate(TRAITS) if self.f(c, "trait_" + n) >= 1 and n != "traitless"]
        if not targets:
            return 1.0
        return 1.3 if any(stage_traits[i] > 0 for i in targets) else 0.9

    def heavy_hitters(self):
        """Late-game damage: raw power matters more than price, but cooldown and rarity still count."""
        out = [(self.f(c, "dps") ** 0.5 * math.log1p(self.f(c, "hp")) * (1.15 if self.f(c, "area") else 1)
                / (c[4] + 500) ** 0.25 * cd_factor(c[5]) * rarity(c), c) for c in self.cats if c[4] <= 4500]
        return sorted(out, key=lambda x: -x[0])

    def generalists(self):
        out = [(math.log1p(self.f(c, "dps")) * math.log1p(self.f(c, "hp")) * (1.2 if self.f(c, "area") else 1)
                / math.sqrt(c[4] + 50) * cd_factor(c[5]) * rarity(c), c) for c in self.cats if c[4] <= 4500]
        return sorted(out, key=lambda x: -x[0])


# ---------------------------------------------------------------- what a player would own
# A player challenging a stage only has the cats their progress allows. Tiers:
#   0 EoC ch.1   1 EoC ch.2-3   2 ItF (and zombie outbreaks)   3 CotC, Stories of Legend, events, Uncanny Legends
#   4 Zero Legends (after UL)
# Where each cat comes from is read from the game's data (bridge `unitmeta`): unlock type, source code and how many
# gacha banners carry it. Collab and limited-time cats (in only a few banners, or no permanent source) are never owned.
def tier_for(stage):
    mc, m, st, star = stage
    if mc == "000003":
        if m == 9:
            ch = 1 if st == 47 else 2 if st == 49 else 3 if st == 50 else star + 1
            return 0 if ch == 1 else 1
        if m in (0, 1, 2, 3, 4, 5):
            return 2
        return 3
    if mc in ("034", "000034"):     # Zero Legends: Uncanny Legends is done (Awakened Naala etc. now possible)
        return 4
    return 3            # CotC, SoL, events and Uncanny Legends itself (UL rewards come only after clearing it)


def owned_units(rng, meta, tier):
    """Sample one plausible account's box for a progress tier: {unit id: highest form owned}.
    Free cats are always there; gacha cats are owned with a probability that grows with progress,
    so every battle trains with a slightly different (but realistic) box."""
    rare_p = [0.3, 0.5, 0.7, 0.8, 0.9][tier]
    sr_p = [0.15, 0.25, 0.4, 0.55, 0.7][tier]
    owned, ubers = {}, []
    for uid, rar, how, src, unlock, banners in meta:
        src //= 1000
        if rar == 0:                                    # the 9 basic cats (+ Superfeline at the very end)
            if uid <= 8:
                owned[uid] = 1 if tier <= 1 else 2
            elif tier >= 4:
                owned[uid] = 2
        elif rar == 1 and how == 1:                     # specials bought with XP in the cat base
            owned[uid] = 1 if tier <= 2 else 2
        elif src == 18:                                 # Valkyrie / Bahamut from the EoC story
            if tier >= 1:
                owned[uid] = 1 if tier <= 2 else 2
        elif 91 <= uid <= 99:                           # Crazed cats (Crazed stages); Manic true forms later
            if tier >= 1 and rng.random() < 0.8:
                owned[uid] = 1 if tier <= 2 else 2
        elif 209 <= uid <= 211:                         # Li'l cats
            if tier >= 2 and rng.random() < 0.7:
                owned[uid] = 1 if tier <= 2 else 2
        elif rar in (2, 3) and banners >= 500:          # permanent Rare Cat Capsule pool (in hundreds of banners)
            if rng.random() < (rare_p if rar == 2 else sr_p):
                owned[uid] = (2 if (tier >= 3 or (tier == 2 and rar == 2)) else 1)
        elif src == 10 and how == 0 and rar in (1, 2, 3):   # yearly-event drops (some collab drops slip in here,
            if tier >= 4 and rng.random() < 0.15:           # so only late and rarely)
                owned[uid] = 1
        elif rar == 4 and banners >= 300:               # regular uber pool (Uberfests etc.)
            ubers.append(uid)
        elif src == 16:                                 # legend / advent stage drops (Ururun, Naala...)
            if tier >= 3 and rng.random() < (0.4 if tier == 3 else 0.7):
                owned[uid] = 1 if tier == 3 else 2
        elif rar == 5 and tier >= 4 and rng.random() < 0.03:
            owned[uid] = 2
    n_uber = int(rng.integers(0, [0, 1, 2, 3, 5][tier] + 1))
    for uid in rng.choice(ubers, size=min(n_uber, len(ubers)), replace=False) if n_uber else []:
        owned[int(uid)] = 1 if tier <= 3 else 2
    return owned


def load_unitmeta(bridge, cache_dir):
    path = os.path.join(cache_dir, "unitmeta.json")
    if os.path.exists(path):
        return json.load(open(path))
    bridge.send("unitmeta")
    meta = bridge.recv()["units"]
    os.makedirs(cache_dir, exist_ok=True)
    json.dump(meta, open(path, "w"))
    return meta


def pick(rng, ranked, taken, k=1, top=6):
    chosen = []
    cand = [c for s, c in ranked if c[0] not in taken][:top]
    for _ in range(k):
        cand = [c for c in cand if c[0] not in taken]
        if not cand:
            break
        w = np.linspace(1.0, 0.3, len(cand)); w /= w.sum()
        c = cand[rng.choice(len(cand), p=w)]
        chosen.append(c); taken.add(c[0])
    return chosen


def build_lineup(rng, catalog, stage_traits, level, owned=None, lim=None):
    """lim: the stage's restrictions (bridge `stageinfo`): only allowed cats are picked, and a one-row stage
    ("line") gets a 5-cat team with every role still covered."""
    if owned is not None:
        catalog = catalog.restrict(owned)
    catalog = catalog.allowed(lim)
    size = 5 if lim and lim.get("line") else 10
    small = size == 5
    taken, team = set(), []
    team += pick(rng, catalog.meat_shields(), taken, 2, top=8)
    ranked_traits = [i for i in np.argsort(-np.array(stage_traits)) if stage_traits[i] > 0 and TRAITS[i] != "traitless"]
    for i in ranked_traits[:1 if small else 3]:
        team += pick(rng, catalog.counters(TRAITS[i]), taken, 1 if small else (2 if i == ranked_traits[0] else 1))
    team += pick(rng, catalog.long_range(), taken, 1)
    rerank = lambda ranked: sorted(((sc * catalog.trait_match(c, stage_traits), c) for sc, c in ranked), key=lambda x: -x[0])
    team += pick(rng, rerank(catalog.heavy_hitters()), taken, 1 if small else 2, top=10)
    team += pick(rng, rerank(catalog.generalists()), taken, size - len(team), top=25)
    team = team[:size]
    team.sort(key=lambda c: c[4])          # cheapest first, like most players arrange
    return [f"{c[0]}:{c[1]}:{level}" for c in team]


# ---------------------------------------------------------------- role-based builder (Dec 26)
# k4f chose this after the Dec 20 plateau: build teams the way k4f's ItF comp is built, by role and cost tier,
# instead of one score per slot. That comp, for reference: 2 basic shields (75c spam + 150c tank), a cheap
# alien-killer striker (270c), a ranged slower, three 650-1350c high-DPS attackers, two alien-specialist ubers,
# and one long-range nuke. The old builder picked mostly cheap cats (dps x hp / sqrt(price)), so teams were
# short on real damage, and counters were often weak cats with a matching trait.
# Check at 267.2M (2 teams x 2 battles per stage): ItF hard stages + Moons 28/44 wins vs 19/44 classic (ch1 Moon
# 4/4 vs 0/4, ch3 st38 4/4 vs 0/4), SoL 19-27 walls 2/48 vs 4/48 but more base damage. Training mixes both.
ROLES_FULL = [("shield_spam", 1), ("shield_tank", 1), ("striker", 1), ("cc", 1), ("mid", 3), ("big", 2), ("ranged", 1)]
ROLES_LINE = [("shield_spam", 1), ("striker", 1), ("mid", 2), ("big", 1)]     # one-row stages: 5 cats


def _proc(cat, catalog):
    return sum(catalog.f(cat, k) for k in ("proc_stop", "proc_slow", "proc_weak", "proc_kb", "proc_curse"))


def _vs_stage(cat, catalog, stage_traits):
    """How much this cat's trait-specific abilities help against this stage's enemies (0 = none apply).
    Weighted by how common each trait is on the stage."""
    hit = sum(stage_traits[i] for i, n in enumerate(TRAITS) if n != "traitless" and catalog.f(cat, "trait_" + n) >= 1)
    if hit <= 0:
        return 0.0
    kinds = sum(catalog.f(cat, k) for k in ("abi_strong_vs", "abi_resist", "abi_massive", "abi_insane_resist",
                                             "abi_insane_damage")) + 0.7 * _proc(cat, catalog)
    return min(hit, 1.0) * kinds


def role_scores(catalog, role, stage_traits):
    f = catalog.f
    out = []
    for c in catalog.cats:
        price, cd = c[4], c[5]
        hp, dps, rng_ = f(c, "hp"), max(f(c, "dps"), 0.0), f(c, "range")
        vs = _vs_stage(c, catalog, stage_traits)
        tm = 1.0 + 0.5 * vs                         # trait abilities that apply here
        r = rarity(c)
        if role == "shield_spam":                   # spam: cheapest HP, fastest cooldown
            if price > 200 or cd > 300:
                continue
            s = hp / (price + 20) / (1 + cd / 300)
        elif role == "shield_tank":                 # sturdier wall, still cheap
            if price > 400 or cd > 450:
                continue
            s = hp * (1 + 0.1 * min(f(c, "knockbacks"), 5)) / (price + 100) ** 0.7
        elif role == "striker":                     # cheap, quick-to-redeploy damage, best if it hits the stage's traits
            if price > 600 or cd > 600:
                continue
            s = (dps * hp) ** 0.5 / (price + 100) * tm * (1.3 if vs > 0 else 1.0) * cd_factor(cd)
        elif role == "cc":                          # freezes / slows / weakens / knocks back what's on this stage
            if vs <= 0 or _proc(c, catalog) <= 0 or price > 2000:
                continue
            s = (1 + min(rng_, 500) / 300) * math.log1p(hp) * math.log1p(dps) * tm / (price + 300) ** 0.3 * cd_factor(cd)
        elif role == "mid":                         # the damage core: 500-2000c real attackers
            if not 450 <= price <= 2000:
                continue
            s = dps ** 0.7 * hp ** 0.3 * tm * (1.15 if f(c, "area") else 1.0) / (price + 300) ** 0.4 * cd_factor(cd)
        elif role == "big":                         # expensive hitters (ubers allowed), specialists preferred
            if price < 1200 or price > 4800:
                continue
            s = dps ** 0.6 * hp ** 0.4 * tm * (1.2 if vs > 0 else 1.0) / (price + 1000) ** 0.3 * cd_factor(cd) ** 0.5
        elif role == "ranged":                      # outranges most enemies
            if rng_ < 400:
                continue
            s = dps ** 0.6 * hp ** 0.2 * min(rng_, 800) / 400 * tm / (price + 500) ** 0.3 * cd_factor(cd) ** 0.5
        else:
            raise ValueError(role)
        out.append((s * r, c))
    return sorted(out, key=lambda x: -x[0])


def pick_scored(rng, ranked, taken, k, near=0.75, top=4):
    """Like pick(), but a clear best stays a near-certain pick: only cats within `near` of the best score are
    candidates, weighted by score squared. (Jan 2: with pick()'s flat top-4 sampling the alien specialists on
    ItF Moon 3, e.g. 376 and 360, were left out of most teams even when they scored far above the rest.)"""
    chosen = []
    for _ in range(k):
        cand = [(s, c) for s, c in ranked if c[0] not in taken]
        if not cand:
            break
        best = cand[0][0]
        cand = [(s, c) for s, c in cand[:top] if s >= near * best]
        w = np.array([s * s for s, _ in cand]); w /= w.sum()
        c = cand[rng.choice(len(cand), p=w)][1]
        chosen.append(c); taken.add(c[0])
    return chosen


def build_lineup_roles(rng, catalog, stage_traits, level, owned=None, lim=None):
    if owned is not None:
        catalog = catalog.restrict(owned)
    catalog = catalog.allowed(lim)
    size = 5 if lim and lim.get("line") else 10
    taken, team = set(), []
    for role, k in (ROLES_LINE if size == 5 else ROLES_FULL):
        team += pick_scored(rng, role_scores(catalog, role, stage_traits), taken, k)
    if len(team) < size:                            # a role had no candidate (restrictions, small box): fill
        team += pick(rng, catalog.generalists(), taken, size - len(team), top=25)
    team = team[:size]
    team.sort(key=lambda c: c[4])
    return [f"{c[0]}:{c[1]}:{level}" for c in team]


BUILDERS = {"classic": build_lineup, "roles": build_lineup_roles}


def build_any(rng, catalog, stage_traits, level, owned=None, lim=None):
    """The builder training uses. BC_BUILDER=classic, roles or mix (70% roles,
    30% classic, so the agent keeps seeing varied teams)."""
    which = os.environ.get("BC_BUILDER", "mix")
    if which == "mix":
        which = "roles" if rng.random() < 0.7 else "classic"
    return BUILDERS[which](rng, catalog, stage_traits, level, owned, lim)


def load_catalog(bridge, level, cache_dir):
    path = os.path.join(cache_dir, f"catalog_lv{level}.json")
    if os.path.exists(path):
        units = json.load(open(path))
    else:
        bridge.send(f"catalog {level}")
        units = bridge.recv()["units"]
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(units, open(path, "w"))
    return Catalog(units, bridge.feature_names)
