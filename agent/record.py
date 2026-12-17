"""Record the agent playing a battle in BCU's own battle renderer, as an MP4.

Usage: python3 record.py runs/main/latest.pt --stage 000003,5,47,0 --level 30 --lineup built
       --out videos/itf_moon3.mp4 [--seed 3] [--every 2] [--size 1280x720]
Frames are drawn by BCU's battle painter (same art and UI as the BCU window), one PNG every `--every`
game frames, then joined with ffmpeg. With --every 2 the video plays at 2x speed (30 fps of 15 fps capture).
The top-left caption shows the agent's last decision (wallet / cannon / which cat it deployed).
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from bcenv import BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA, USER_LINEUP, VecBattle
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--stage", default="000003,5,47,0")
ap.add_argument("--level", type=int, default=30)
ap.add_argument("--treasures", default="auto", help='"auto" = earned before this stage, or none / max / 0-1')
ap.add_argument("--lineup", default="built", help='"yours" or "built"')
ap.add_argument("--out", default="videos/battle.mp4")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--every", type=int, default=2)
ap.add_argument("--size", default="1280x720")
ap.add_argument("--lang", default=os.environ.get("BCU_LANG", ""), help="BCU assets/lang folder, for cat names")
ap.add_argument("--sample", action="store_true", help="sample actions like in training instead of the greedy best")
a = ap.parse_args()

mc, m, st, star = a.stage.split(",")
stage = (mc, int(m), int(st), int(star))
if a.treasures == "auto":
    from bcenv import treasures_for
    a.treasures = treasures_for(stage, np.random.default_rng(0))
    print("treasures:", a.treasures)
env = VecBattle(1, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=a.seed,
                fixed=(stage, [u + f":{a.level}" for u in USER_LINEUP], a.treasures),
                cache_dir=os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "cache"))
if a.lineup not in ("yours", "built"):     # a named comp (e.g. "itfmoons") or "id:form,id:form,..."
    from bcenv import FOCUS_LINEUPS
    comp = FOCUS_LINEUPS.get(a.lineup) or a.lineup.split(",")
    env.fixed = (stage, [u + f":{a.level}" for u in comp], a.treasures)
    for i in range(len(env.bridges)):
        env._reset(i)
elif a.lineup == "built":
    built = env._build_lineup(np.random.default_rng(a.seed), env.catalogs[a.level],
                              env._stage_traits(env.bridges[0], stage), a.level,
                              env._owned(np.random.default_rng(a.seed), env.unitmeta, env._tier(stage)),
                              lim=env._stage_lim(env.bridges[0], stage))
    env.fixed = (stage, built, a.treasures)
    env._reset(0)
F = len(env.names)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA)
load_grown(net, torch.load(a.ckpt, weights_only=False)["net"]); net.eval()
torch.manual_seed(a.seed)

frames = tempfile.mkdtemp(prefix="bcframes_")
w, h = a.size.split("x")
b = env.bridges[0]
b.send(f"record {frames} {w} {h} {a.every}"); b.recv()
ep = env.eps[0]
cat_names = {}
if a.lang and os.path.exists(os.path.join(a.lang, "en-UnitName.txt")):
    for line in open(os.path.join(a.lang, "en-UnitName.txt"), encoding="utf-8-sig"):
        p = line.rstrip("\n").split("\t")
        if p and p[0].isdigit():
            cat_names[int(p[0])] = [x for x in p[1:] if x]


def disp(tname):        # "u209f2" -> that cat form's English name
    if tname.startswith("u") and "f" in tname:
        u, f = (int(x) for x in tname[1:].split("f"))
        n = cat_names.get(u, [])
        return n[f] if f < len(n) else f"Cat #{u}"
    return tname


names = []
for price, cool, maxc, key in ep.s["slots"]:
    names.append(disp(ep.raw_types[key][1]) if key >= 0 and key in ep.raw_types else "-")
print("lineup:", ", ".join(names))

info, t, last = None, 0, "start"
obs, mask = env.observe()
while info is None:
    with torch.no_grad():
        logits, value = net(*(torch.as_tensor(obs[k]) for k in ("lane", "stats", "slots")))
        logits = logits.masked_fill(~torch.as_tensor(mask), -1e9)
        act = torch.distributions.Categorical(logits=logits).sample() if a.sample else logits.argmax(1)
    k = int(act[0])
    if k != 0:
        last = f"{t / 3:5.0f}s  " + ("upgrade wallet" if k == 11 else "fire cannon" if k == 12 else f"deploy {names[k - 1]}")
    trig = ep.s.get("triggers", [])
    boss = f"   |   next trigger: base {trig[0][0]}%{' (BOSS)' if trig[0][1] else ''}" if trig else ""
    b.send(f"caption {last}   |   value {float(value[0]):+.1f}{boss}"); b.recv()
    _, _, infos = env.step(act.numpy())
    info = infos[0]
    t += 1
    if info is None:
        obs, mask = env.observe()
env.close()
res = {1: "WIN", -1: "LOSS", 0: "TIMEOUT"}[info["result"]]
print(f"{res} in {info['seconds']:.0f}s, enemy base left {info['enemy_base_left']:.2f}")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(frames, "f%06d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "veryfast", a.out], check=True)
shutil.rmtree(frames)
print("saved", a.out)
