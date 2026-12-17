"""Export a checkpoint for the network visualizer.

Writes <out>/weights.bin (float32, all layers back to back), <out>/model.json (layer shapes,
input names, training stats) and <out>/battle.json (moments from a battle the agent played,
with what it saw, what it chose, and which inputs drove that choice).

Usage: python3 export_viz.py runs/v2/latest.pt out_dir [--stage 000003,9,50,2] [--level 20] [--treasures none]
"""
import argparse
import json
import os

import numpy as np
import torch

from bcenv import BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA, USER_LINEUP, VecBattle
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--stage", default="000003,9,50,2")
ap.add_argument("--level", type=int, default=20)
ap.add_argument("--treasures", default="none")
ap.add_argument("--lang", default=os.environ.get("BCU_LANG", ""))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

ck = torch.load(a.ckpt, weights_only=False)
names = ck["features"]
F = len(names)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA)
load_grown(net, ck["net"]); net.eval()

# ---- display names for units/enemies ----
def load_names(path, prefix):
    out = {}
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8-sig"):
            p = line.rstrip("\n").split("\t")
            if p and p[0].isdigit():
                out[int(p[0])] = [x for x in p[1:] if x]
    return out
units = load_names(os.path.join(a.lang, "en-UnitName.txt"), "u")
enemies = load_names(os.path.join(a.lang, "en-EnemyName.txt"), "e")
def disp(tname):
    if tname.startswith("u"):
        u, f = tname[1:].split("f")
        n = units.get(int(u), [])
        return n[int(f)] if int(f) < len(n) else f"Cat #{u}"
    if tname.startswith("e"):
        n = enemies.get(int(tname[1:]), [])
        return n[0] if n else f"Enemy #{tname[1:]}"
    return tname

# ---- weights ----
layers, blobs, off = [], [], 0
for name, p in net.named_parameters():
    arr = p.detach().numpy().astype(np.float32)
    layers.append({"name": name, "shape": list(arr.shape), "offset": off})
    blobs.append(arr.ravel()); off += arr.size
import base64
# float32, all layers back to back, base64 text (so static hosts serve it as .txt)
open(os.path.join(a.out, "weights.txt"), "w").write(base64.b64encode(np.concatenate(blobs).astype("<f4").tobytes()).decode())
lane_names = []
for side in ("Enemy", "Cat"):
    lane_names += [f"{side}: count", f"{side}: health", f"{side}: total HP"] + [f"{side}: {n}" for n in names]
stat_names = ["Money", "Max money", "Money / max", "Wallet level", "Upgrade cost", "Can upgrade", "Cannon charge",
              "Cannon ready", "Enemy base HP", "Cat base HP", "Enemy base size", "Battle time", "Enemies on field",
              "Cats on field"]
slot_names = names + ["price", "log price", "cooldown left", "cooldown length", "affordable", "ready", "empty"]

# ---- record a battle ----
mc, m, st, star = a.stage.split(",")
lineup = [u + f":{a.level}" for u in USER_LINEUP]
env = VecBattle(1, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=7, fixed=((mc, int(m), int(st), int(star)), lineup, a.treasures),
                cache_dir=os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "cache"))
ep = env.eps[0]
moments, t, info = [], 0, None
while True:
    obs, mask = env.observe()
    lane = torch.tensor(obs["lane"], requires_grad=True)
    stats = torch.tensor(obs["stats"], requires_grad=True)
    slots = torch.tensor(obs["slots"], requires_grad=True)
    logits, val = net(lane, stats, slots)
    lg = logits.masked_fill(~torch.as_tensor(mask), -1e9)
    act = int(lg.argmax(1)[0])
    probs = torch.softmax(lg, 1)[0].detach().numpy()
    s = ep.s
    keep = (t % 30 == 0) or (act != 0 and t % 3 == 0 and len(moments) < 120)
    if keep:
        lg[0, act].backward()
        sal = (lane.grad * lane).detach().numpy()[0]              # grad x input: what pushed this choice
        ents = [[d, disp(ep.raw_types[k][1]), round((p - s["ebase"][2]) / max(s["ubase"][2] - s["ebase"][2], 1), 4),
                 round(hp / max(mh, 1), 3)] for d, k, p, hp, mh, *_ in s["ents"]]
        ch_sal = np.abs(sal).sum(1)
        top = np.argsort(-ch_sal)[:6]
        moments.append({
            "t": round(s["time"] / 30, 1), "money": s["money"], "maxMoney": s["maxMoney"], "workLv": s["workLv"],
            "ebase": round(s["ebase"][0] / s["ebase"][1], 4), "ubase": round(s["ubase"][0] / s["ubase"][1], 4),
            "cannon": round(s["cannon"] / max(s["maxCannon"], 1), 3),
            "action": act, "probs": np.round(probs, 4).tolist(), "value": round(float(val[0]), 3),
            "ents": ents,
            "saliency_bins": np.round(sal.sum(0), 4).tolist(),
            "saliency_top": [[lane_names[c], round(float(sal[c].sum()), 4)] for c in top],
        })
    _, done, infos = env.step(np.array([act]))
    t += 1
    if done[0]:
        info = infos[0]
        break
env.close()
slot_cats = [disp(ep.raw_types[k][1]) if k >= 0 else "(empty)" for _, _, _, k in ep.s["slots"]]

n_params = int(sum(p.numel() for p in net.parameters()))
json.dump({"layers": layers, "n_params": n_params, "step": ck["step"], "bins": BINS,
           "lane_names": lane_names, "stat_names": stat_names, "slot_feature_names": slot_names,
           "actions": ["Wait"] + [f"Deploy {c}" for c in slot_cats] + ["Upgrade wallet", "Fire cannon"],
           "slot_cats": slot_cats},
          open(os.path.join(a.out, "model.json"), "w"), separators=(",", ":"))
json.dump({"stage": a.stage, "level": a.level, "treasures": a.treasures, "result": info["result"],
           "seconds": info["seconds"], "parts": info["parts"], "moments": moments},
          open(os.path.join(a.out, "battle.json"), "w"), separators=(",", ":"))
print("params", n_params, "moments", len(moments), "result", info["result"], "seconds", info["seconds"])
