"""Run lineup_search.py on every "wall" stage (tried 300+ times, won under 30%) of a focus group and save the
best teams to stage_lineups.json, which training then uses for half the battles on those stages.

Usage: python3 search_walls.py runs/main/latest.pt [--group cotcmoons] [--stages 000003,6,11,0 ...] [--lang ...]
"""
import argparse, json, os, subprocess, sys
import numpy as np
import torch

from bcenv import FOCUS, STAGE_LINEUPS_FILE, Bridge, stage_pool

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--group", default="cotcmoons")
ap.add_argument("--stages", nargs="*", default=None, help="explicit stages instead of the walls")
ap.add_argument("--gens", type=int, default=4)
ap.add_argument("--pop", type=int, default=6)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--envs", type=int, default=4)
ap.add_argument("--keep", type=int, default=2, help="teams kept per stage")
ap.add_argument("--lang", default=os.environ.get("BCU_LANG", ""))
a = ap.parse_args()

if a.stages:
    stages = [tuple(int(x) if i else x for i, x in enumerate(s.split(","))) for s in a.stages]
else:
    b = Bridge(os.environ["BCU_CP"], os.environ["BCU_HOME"]); pool = stage_pool(b); b.close()
    c = torch.load(a.ckpt, weights_only=False)["curriculum"]
    p, n = np.array(c["p"]), np.array(c["n"])
    idx = {s: i for i, s in enumerate(pool)}
    stages = [s for s in FOCUS[a.group] if s in idx and n[idx[s]] >= 300 and p[idx[s]] < 0.3]
print(f"{len(stages)} stages:", stages, flush=True)

found = json.load(open(STAGE_LINEUPS_FILE)) if os.path.exists(STAGE_LINEUPS_FILE) else {}
summary = []
for s in stages:
    key = ",".join(map(str, s))
    cmd = [sys.executable, "lineup_search.py", a.ckpt, "--stage", key, "--gens", str(a.gens), "--pop", str(a.pop),
           "--n", str(a.n), "--envs", str(a.envs), "--lang", a.lang]
    subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"lineups_{'_'.join(map(str, s))}.json")
    best = json.load(open(out))
    good = [b["lineup"] for b in best if b["win"] > 0][:a.keep]
    old = [lu for lu in found.get(key, []) if lu not in good]
    found[key] = (good + old)[:a.keep + 1] or [best[0]["lineup"]]   # new winners first, keep earlier finds
    summary.append((key, best[0]["win"], best[0]["base_dmg"], best[0]["names"]))
    json.dump(found, open(STAGE_LINEUPS_FILE, "w"), indent=1)        # save as we go
print("\nSUMMARY")
for key, w, d, names in summary:
    print(f"{key}: best win {w:.0%}, base dmg {d:.0%} | {', '.join(names)}")
