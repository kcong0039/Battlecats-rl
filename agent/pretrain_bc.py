"""Warm start: teach the network to copy the scripted player (heuristic.py), keeping everything else it knows.

Usage: python3 pretrain_bc.py runs/main/latest.pt --steps 150000 [--focus itfmoons] [--envs 4]
Plays the scripted player in the same scenario mix as training, records (what it saw, what it did),
then trains the policy with cross-entropy and the value head on the scripted player's returns.
Writes the result back to the checkpoint (a copy of the old one is kept as *.before_bc.pt).
"""
import argparse, os, shutil, time
import numpy as np
import torch
import torch.nn.functional as Fn

import heuristic
from bcenv import BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA, VecBattle
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--steps", type=int, default=150000)
ap.add_argument("--envs", type=int, default=4)
ap.add_argument("--focus", default="itfmoons")
ap.add_argument("--epochs", type=int, default=3)
a = ap.parse_args()

env = VecBattle(a.envs, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=int(time.time()),
                cache_dir=os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "cache"), focus=a.focus)
F = len(env.names)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA)
ck = torch.load(a.ckpt, weights_only=False)
load_grown(net, ck["net"])

buf = {k: [] for k in ("lane", "stats", "slots", "mask", "act", "rew", "done")}
obs, mask = env.observe()
wins, n_ep, t0 = 0, 0, time.time()
for t in range(a.steps // a.envs):
    acts = np.array([heuristic.act(ep) for ep in env.eps])
    for k in ("lane", "stats", "slots"):
        buf[k].append(obs[k])
    buf["mask"].append(mask); buf["act"].append(acts)
    rew, done, infos = env.step(acts)
    buf["rew"].append(rew); buf["done"].append(done)
    for i in infos:
        if i:
            n_ep += 1; wins += i["result"] == 1
    obs, mask = env.observe()
    if t % 2000 == 0:
        print(f"collected {t * a.envs} steps, scripted player won {wins}/{n_ep}", flush=True)
env.close()

# discounted returns of the scripted play, as value targets
rew, dn = np.array(buf["rew"]), np.array(buf["done"])
ret = np.zeros_like(rew); g = np.zeros(rew.shape[1])
for t in reversed(range(len(rew))):
    g = rew[t] + 0.999 * g * (1 - dn[t]); ret[t] = g
flat = lambda x: torch.as_tensor(np.asarray(x).reshape(-1, *np.asarray(x).shape[2:]))
D = {k: flat(buf[k]) for k in ("lane", "stats", "slots", "mask", "act")}
D["ret"] = flat(ret).float()
opt = torch.optim.Adam(net.parameters(), lr=3e-4)
N = len(D["act"])
for ep in range(a.epochs):
    perm, tot, acc = torch.randperm(N), 0.0, 0.0
    for i in range(0, N, 512):
        j = perm[i:i + 512]
        logits, v = net(D["lane"][j], D["stats"][j], D["slots"][j])
        logits = logits.masked_fill(~D["mask"][j], -1e9)
        loss = Fn.cross_entropy(logits, D["act"][j].long()) + 0.5 * Fn.mse_loss(v, D["ret"][j])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        tot += loss.item() * len(j); acc += (logits.argmax(1) == D["act"][j]).float().sum().item()
    print(f"epoch {ep + 1}: loss {tot / N:.3f}, matches scripted player {acc / N:.1%}", flush=True)

shutil.copy(a.ckpt, a.ckpt.replace(".pt", ".before_bc.pt"))
ck["net"] = net.state_dict(); ck["opt"] = torch.optim.Adam(net.parameters(), lr=2.5e-4, eps=1e-5).state_dict()
torch.save(ck, a.ckpt)
print("saved", a.ckpt)
