"""Play a checkpoint greedily on one scenario and report wins, time and reward breakdown.

Usage: python3 evaluate.py runs/v2/latest.pt [--stage 000003,9,50,2] [--level 20] [--treasures none] [--n 20]
"""
import argparse
import os

import numpy as np
import torch

from bcenv import BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA, USER_LINEUP, VecBattle
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--stage", default="000003,9,50,2")
ap.add_argument("--level", type=int, default=20)
ap.add_argument("--treasures", default="auto", help='"auto" = earned before this stage, or none / max / 0-1')
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--envs", type=int, default=4)
ap.add_argument("--lineup", default="yours", help='"yours" (your EoC team) or "built" (auto-built for the stage)')
a = ap.parse_args()

mc, m, st, star = a.stage.split(",")
stage = (mc, int(m), int(st), int(star))
if a.treasures == "auto":
    from bcenv import treasures_for
    a.treasures = treasures_for(stage, np.random.default_rng(0))
    print("treasures:", a.treasures)
fixed = (stage, [u + f":{a.level}" for u in USER_LINEUP], a.treasures)
env = VecBattle(a.envs, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=1, fixed=fixed,
                cache_dir=os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "cache"))
if a.lineup not in ("yours", "built"):     # a named comp (e.g. "itfmoons") or "id:form,id:form,..."
    from bcenv import FOCUS_LINEUPS
    comp = FOCUS_LINEUPS.get(a.lineup) or a.lineup.split(",")
    env.fixed = (stage, [u + f":{a.level}" for u in comp], a.treasures)
    for i in range(len(env.bridges)):
        env._reset(i)
elif a.lineup == "built":     # same lineup builder training uses, for this stage's enemy traits
    built = env._build_lineup(np.random.default_rng(1), env.catalogs[a.level], env._stage_traits(env.bridges[0], stage), a.level,
                              env._owned(np.random.default_rng(1), env.unitmeta, env._tier(stage)),
                              lim=env._stage_lim(env.bridges[0], stage))
    print("lineup:", ",".join(built))
    env.fixed = (stage, built, a.treasures)
    for i in range(len(env.bridges)):
        env._reset(i)
F = len(env.names)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA)
load_grown(net, torch.load(a.ckpt, weights_only=False)["net"]); net.eval()
done_eps = []
obs, mask = env.observe()
while len(done_eps) < a.n:
    with torch.no_grad():
        logits, _ = net(*(torch.as_tensor(obs[k]) for k in ("lane", "stats", "slots")))
        act = logits.masked_fill(~torch.as_tensor(mask), -1e9).argmax(1)
    _, _, infos = env.step(act.numpy())
    done_eps += [i for i in infos if i]
    obs, mask = env.observe()
env.close()
res = np.array([e["result"] for e in done_eps])
wins = [e["seconds"] for e in done_eps if e["result"] == 1]
print(f"{a.stage} lv{a.level} treasures={a.treasures}: won {np.sum(res == 1)}/{len(res)}"
      + (f", average win time {np.mean(wins):.0f}s" if wins else "")
      + f", enemy base left on average {np.mean([e['enemy_base_left'] for e in done_eps]):.2f}")
for k in done_eps[0]["parts"]:
    print(f"  {k:>14}: {np.mean([e['parts'][k] for e in done_eps]):+.2f}")
