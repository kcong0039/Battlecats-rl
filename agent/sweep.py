"""Play a checkpoint on every stage of a group and report which stages it beats.

    python sweep.py runs/main/latest.pt --group eocitf --n 4 [--shard 0/6] [--out sweep.json]

Each stage gets --n battles with the same setup training uses for it (k4f's levels, treasures, a built team of
cats a player would own by then), and actions are sampled from the policy as in training (--greedy to argmax).
A stage counts as beaten if at least one of the battles is won.
"""
import argparse, json, os, time
import numpy as np
import torch
from bcenv import VecBattle, FOCUS, FOCUS_LINEUPS, level_for, treasures_for, BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--group", default="eocitf")
ap.add_argument("--n", type=int, default=4, help="battles per stage")
ap.add_argument("--envs", type=int, default=4)
ap.add_argument("--shard", default="0/1", help="i/k: only every k-th stage starting at i (to split across machines)")
ap.add_argument("--stages", nargs="*", default=None, help="explicit stages (mc,map,stage,star) instead of a group")
ap.add_argument("--lineup", default="built", help='"built" or a FOCUS_LINEUPS name such as itfmoons')
ap.add_argument("--greedy", action="store_true")
ap.add_argument("--out", default=None)
a = ap.parse_args()

i, k = map(int, a.shard.split("/"))
stages = ([tuple(int(x) if j else x for j, x in enumerate(t.split(","))) for t in a.stages] if a.stages
          else FOCUS[a.group])[i::k]
rng = np.random.default_rng(0)
env = VecBattle(a.envs, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=1, fixed=None,
                cache_dir=os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "cache"))
F = len(env.names)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA)
load_grown(net, torch.load(a.ckpt, weights_only=False, map_location="cpu")["net"]); net.eval()


def name(sc):
    mc, m, st, star = sc
    if mc == "000000":
        return f"SoL {m + 1}-{st + 1}"
    if m == 9:
        return f"EoC ch{star + 1} stage {st + 1}" if st < 47 else f"EoC ch{star + 1} Moon"
    return f"ItF ch{m - 2} stage {st + 1}" + (" (Moon)" if st == 47 else "")


results = []
t0 = time.time()
for sc in stages:
    lv = level_for(sc)
    b = env.bridges[0]
    owned = env._owned(rng, env.unitmeta, env._tier(sc))
    if a.lineup == "built":
        lineup = env._build_lineup(rng, env.catalogs[lv], env._stage_traits(b, sc), lv, owned, lim=env._stage_lim(b, sc))
    else:
        lineup = [u + f":{lv}" for u in FOCUS_LINEUPS[a.lineup]]
    env.fixed = (sc, lineup, treasures_for(sc, rng))
    for j in range(len(env.bridges)):
        env._reset(j)
    eps = []
    obs, mask = env.observe()
    while len(eps) < a.n:
        with torch.no_grad():
            logits, _ = net(*(torch.as_tensor(obs[x]) for x in ("lane", "stats", "slots")))
            logits = logits.masked_fill(~torch.as_tensor(mask), -1e9)
            act = logits.argmax(1) if a.greedy else torch.distributions.Categorical(logits=logits).sample()
        _, _, infos = env.step(act.numpy())
        eps += [e for e in infos if e]
        obs, mask = env.observe()
    eps = eps[:a.n]
    won = sum(e["result"] == 1 for e in eps)
    r = {"stage": ",".join(map(str, sc)), "name": name(sc), "won": int(won), "n": len(eps),
         "base_left": round(float(np.mean([e["enemy_base_left"] for e in eps])), 2), "lineup": lineup}
    results.append(r)
    print(f"{r['name']:<24} won {won}/{len(eps)}  enemy base left {r['base_left']:.2f}   ({time.time() - t0:.0f}s)", flush=True)
env.close()

beaten = [r for r in results if r["won"] > 0]
print(f"\nbeaten {len(beaten)}/{len(results)} stages; not beaten: " +
      (", ".join(r["name"] for r in results if r["won"] == 0) or "none"))
if a.out:
    json.dump(results, open(a.out, "w"), indent=1)
