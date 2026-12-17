"""Build a winning lineup by letting a frozen agent judge candidates (simple evolutionary search).

Usage: python3 lineup_search.py runs/main/latest.pt --stage 000003,5,47,0 [--box-seed 1] [--gens 5] [--pop 8] [--n 12]

1. The box: the cats a player would own at this stage (lineups.owned_units, sampled with --box-seed).
2. Start: --pop lineups from the lineup builder (different random picks from that box).
3. Each generation, the agent plays every candidate --n times in the simulator (greedy, the way it really plays),
   score = win rate + 0.3 x avg share of enemy base destroyed. The best half survive; each survivor makes a child
   by swapping 1-2 cats for other cats from the box (preferring cats the builder rates highly for this stage).
4. Prints every candidate's score and the final ranking, and writes the best lineups to <ckpt dir>/lineups_<stage>.json.
"""
import argparse, json, os, time
import numpy as np
import torch

import lineups as L
from bcenv import BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA, VecBattle, level_for, treasures_for
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--stage", default="000003,5,47,0")
ap.add_argument("--box-seed", type=int, default=1)
ap.add_argument("--gens", type=int, default=5)
ap.add_argument("--pop", type=int, default=8)
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--envs", type=int, default=4)
ap.add_argument("--seed-lineup", default="", help="id:form,... added to the first generation")
ap.add_argument("--lang", default=os.environ.get("BCU_LANG", ""))
a = ap.parse_args()

mc, m, st, star = a.stage.split(",")
stage = (mc, int(m), int(st), int(star))
lv = level_for(stage)
tre = treasures_for(stage, np.random.default_rng(0))
cache = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "cache")
# VecBattle needs a valid lineup to start; start it on a builder lineup, then swap scenarios per candidate.
rng = np.random.default_rng(a.box_seed)
tmp = VecBattle(1, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=7, fixed=(stage, ["0:1:30"], tre), cache_dir=cache)
catalog, meta = tmp.catalogs[lv], tmp.unitmeta
traits = tmp._stage_traits(tmp.bridges[0], stage)
lim = tmp._stage_lim(tmp.bridges[0], stage)
tmp.close()
owned = L.owned_units(rng, meta, L.tier_for(stage))
box = catalog.restrict(owned).allowed(lim)     # only cats the stage's restrictions allow
print(f"stage {stage} lv{lv} treasures {tre}: box has {len(box.cats)} cats", flush=True)

names = {}
if a.lang and os.path.exists(os.path.join(a.lang, "en-UnitName.txt")):
    for line in open(os.path.join(a.lang, "en-UnitName.txt"), encoding="utf-8-sig"):
        p = line.rstrip("\n").split("\t")
        if p and p[0].isdigit():
            names[int(p[0])] = [x for x in p[1:] if x]
def nm(spec):
    u, f, _ = map(int, spec.split(":"))
    n = names.get(u, [])
    return n[f] if f < len(n) else f"#{u}f{f}"

# candidate pool for mutations: the box's cats ranked by every role the builder uses
pool = {}
for ranked in [box.meat_shields(), box.long_range(), box.heavy_hitters(), box.generalists()] + \
        [box.counters(L.TRAITS[i]) for i, v in enumerate(traits) if v > 0 and L.TRAITS[i] != "traitless"]:
    for r, (sc, c) in enumerate(ranked[:30]):
        pool[(c[0], c[1])] = max(pool.get((c[0], c[1]), 0), 1.0 / (1 + r))
pool_keys = list(pool); pool_w = np.array([pool[k] for k in pool_keys]); pool_w /= pool_w.sum()
price = {(c[0], c[1]): c[4] for c in box.cats}

def mutate(lu):
    lu = list(lu)
    for _ in range(int(rng.integers(1, 3))):
        have = {int(x.split(":")[0]) for x in lu}
        for _ in range(50):
            u, f = pool_keys[rng.choice(len(pool_keys), p=pool_w)]
            if u not in have:
                break
        lu[int(rng.integers(len(lu)))] = f"{u}:{f}:{lv}"
    return sorted(lu, key=lambda x: price.get(tuple(map(int, x.split(":")[:2])), 0))

env = VecBattle(a.envs, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=11,
                fixed=(stage, L.build_lineup(rng, catalog, traits, lv, owned, lim=lim), tre), cache_dir=cache)
F = len(env.names)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA)
load_grown(net, torch.load(a.ckpt, weights_only=False)["net"]); net.eval()

def evaluate(lu):
    env.fixed = (stage, lu, tre)
    for i in range(len(env.bridges)):
        env._reset(i)
    done = []
    obs, mask = env.observe()
    while len(done) < a.n:
        with torch.no_grad():
            logits, _ = net(*(torch.as_tensor(obs[k]) for k in ("lane", "stats", "slots")))
        act = logits.masked_fill(~torch.as_tensor(mask), -1e9).argmax(1)
        _, _, infos = env.step(act.numpy())
        done += [i for i in infos if i]
        obs, mask = env.observe()
    done = done[:a.n]
    win = np.mean([d["result"] == 1 for d in done])
    dmg = np.mean([1 - d["enemy_base_left"] for d in done])
    surv = np.mean([min(d["seconds"] / 300, 1.0) if d["result"] != 1 else 1.0 for d in done])
    return win + 0.3 * dmg + 0.1 * surv, win, dmg   # survival time breaks ties between losing lineups

seen = {}
popl = [L.build_lineup(rng, catalog, traits, lv, owned, lim=lim) for _ in range(a.pop)]
if a.seed_lineup:   # e.g. a comp you already trust, to see if the search can beat it
    popl[-1] = [u + f":{lv}" for u in a.seed_lineup.split(",")]
for g in range(a.gens):
    t0 = time.time()
    for lu in popl:
        key = ",".join(lu)
        if key not in seen:
            seen[key] = evaluate(lu)
        s, w, d = seen[key]
        print(f"gen {g}  score {s:.2f}  win {w:.0%}  base dmg {d:.0%}  | " + ", ".join(nm(x) for x in lu), flush=True)
    ranked = sorted(set(",".join(lu) for lu in popl), key=lambda k: -seen[k][0])
    elite = [k.split(",") for k in ranked[:max(2, a.pop // 2)]]
    popl = elite + [mutate(e) for e in elite]
    print(f"--- gen {g} done in {time.time() - t0:.0f}s, best {seen[ranked[0]][0]:.2f}", flush=True)
env.close()
best = sorted(seen.items(), key=lambda kv: -kv[1][0])[:5]
print("\nBEST LINEUPS")
for k, (s, w, d) in best:
    print(f"score {s:.2f}  win {w:.0%}  base dmg {d:.0%}  | " + ", ".join(nm(x) for x in k.split(",")))
out = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"lineups_{'_'.join(map(str, stage))}.json")
json.dump([{"lineup": k.split(","), "names": [nm(x) for x in k.split(",")], "score": s, "win": w, "base_dmg": d}
           for k, (s, w, d) in best], open(out, "w"), indent=1)
print("saved", out)
