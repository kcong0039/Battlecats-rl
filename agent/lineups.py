"""Builds a sensible 10-cat lineup for a stage from every cat in the game.

Uses the bridge's `catalog` (every cat form's stats/traits/abilities at a given level)
and the stage's enemy traits (`stageinfo`). The recipe, like a player would:
  - 2 meat shields: cheap, fast cooldown, most HP per money
  - counters for the stage's main enemy traits: cats that target that trait with
    strong / resist / massive / insane damage, or freeze / slow / weaken / knockback
  - 1 long-range cat
  - fill the rest with the strongest general attackers
Picks are sampled from the top few candidates so it trains with many different lineups.
"""
import json
import math
import os

import numpy as np

TRAITS = ["red", "floating", "black", "metal", "angel", "alien", "zombie", "aku", "relic",
          "traitless", "eva", "witch", "baron", "beast", "sage", "villain", "infh"]


class Catalog:
    def __init__(self, units, names):
        self.names = names
        self.ix = {n: i for i, n in enumerate(names)}
        best = {}
        for uid, form, rarity, feat, price, respawn in units:
            if price <= 0 or feat[0] <= 0:
                continue
            if uid not in best or form > best[uid][1]:          # highest form available
                best[uid] = (uid, form, rarity, np.array(feat, float), price, respawn)
        self.cats = list(best.values())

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
            score = (1 + bonus) * math.log1p(self.f(c, "dps")) * math.log1p(self.f(c, "hp")) / math.sqrt(c[4] + 50)
            out.append((score, c))
        return sorted(out, key=lambda x: -x[0])

    def meat_shields(self):
        out = [(self.f(c, "hp") / (c[4] + 10) * (1 + 0.3 * self.f(c, "knockbacks") ** 0), c)
               for c in self.cats if c[4] <= 450 and c[5] <= 330]
        return sorted(out, key=lambda x: -x[0])

    def long_range(self):
        out = [(math.log1p(self.f(c, "dps")) * self.f(c, "range") / math.sqrt(c[4] + 50), c)
               for c in self.cats if self.f(c, "range") >= 450]
        return sorted(out, key=lambda x: -x[0])

    def generalists(self):
        out = [(math.log1p(self.f(c, "dps")) * math.log1p(self.f(c, "hp")) * (1.2 if self.f(c, "area") else 1)
                / math.sqrt(c[4] + 50), c) for c in self.cats if c[4] <= 4500]
        return sorted(out, key=lambda x: -x[0])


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


def build_lineup(rng, catalog, stage_traits, level):
    taken, team = set(), []
    team += pick(rng, catalog.meat_shields(), taken, 2, top=8)
    ranked_traits = [i for i in np.argsort(-np.array(stage_traits)) if stage_traits[i] > 0 and TRAITS[i] != "traitless"]
    for i in ranked_traits[:3]:
        team += pick(rng, catalog.counters(TRAITS[i]), taken, 2 if i == ranked_traits[0] else 1)
    team += pick(rng, catalog.long_range(), taken, 1)
    team += pick(rng, catalog.generalists(), taken, 10 - len(team), top=25)
    team = team[:10]
    team.sort(key=lambda c: c[4])          # cheapest first, like most players arrange
    return [f"{c[0]}:{c[1]}:{level}" for c in team]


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
