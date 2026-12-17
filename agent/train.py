"""PPO training for the generic Battle Cats agent.

Usage: python3 train.py --envs 8 --out runs/main            # trains forever, Ctrl+C to stop
       python3 train.py --steps 5000000 --envs 8             # stop after 5M steps
It automatically resumes from <out>/latest.pt if that exists, so you can stop and restart any time.
Env vars BCU_CP / BCU_HOME point at the Java bridge and BCU folder (see scripts/setup_mac.sh).
"""
import argparse
import json
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as Fn

from bcenv import BINS, N_STATS, SLOT_EXTRA, LANE_EXTRA, VecBattle
from model import BattleNet, load_grown

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=0, help="0 = train forever")
ap.add_argument("--envs", type=int, default=6)
ap.add_argument("--rollout", type=int, default=512, help="steps per env per update")
ap.add_argument("--out", default="runs/main")
ap.add_argument("--resume", default=None)
ap.add_argument("--fixed", default=None, help='pin one scenario, e.g. "000003,9,50,2" (uses your lineup, lv20, no treasures)')
ap.add_argument("--focus", default=None, help='spend most battles on a stage group, e.g. "itfmoons"')
ap.add_argument("--lr", type=float, default=1e-4, help="learning rate (lower = steadier, less forgetting; was 2.5e-4 until the Dec 2026 plateau)")
ap.add_argument("--focus-frac", type=float, default=0.6, help="share of battles on the focus group")
args = ap.parse_args()
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
os.makedirs(args.out, exist_ok=True)

fixed = None
if args.fixed:
    mc, m, st, star = args.fixed.split(",")
    from bcenv import USER_LINEUP
    fixed = ((mc, int(m), int(st), int(star)), [u + ":20" for u in USER_LINEUP], "none")

env = VecBattle(args.envs, os.environ["BCU_CP"], os.environ["BCU_HOME"], seed=int(time.time()), fixed=fixed,
                cache_dir=os.path.join(args.out, "cache"), focus=args.focus, focus_frac=args.focus_frac)
print(f"{len(env.cur.pool)} stages in the training pool, {len(env.catalogs[30].cats)} cats to build lineups from", flush=True)
F = len(env.names)
_ck0 = args.resume or os.path.join(args.out, "latest.pt")
# network width: BC_WIDTH if set, otherwise whatever the checkpoint we resume from has (1 = small, 2 = wide)
width = (int(os.environ["BC_WIDTH"]) if "BC_WIDTH" in os.environ else
         torch.load(_ck0, weights_only=False, map_location="cpu")["net"]["conv1.weight"].shape[0] // 64
         if os.path.exists(_ck0) else None)
net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA, **({"width": width} if width else {}))
print(f"network width {net.conv1.out_channels // 64}: {sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
start_step = 0
resume = args.resume or (os.path.join(args.out, "latest.pt") if os.path.exists(os.path.join(args.out, "latest.pt")) else None)
if resume:
    ck = torch.load(resume, weights_only=False)
    if ck.get("features") == env.names:
        grown = load_grown(net, ck["net"])
        if not grown:
            opt.load_state_dict(ck["opt"])
            for g in opt.param_groups:
                g["lr"] = args.lr                                  # --lr wins over the saved rate
        start_step = ck["step"]
        env.cur.load(ck.get("curriculum", {}))
        print(f"resumed from {resume} at step {start_step}" + (f" (new inputs added to {grown})" if grown else ""), flush=True)
    else:
        print("checkpoint has different input features; starting fresh", flush=True)


def save(path):
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "features": env.names,
                "curriculum": env.cur.state()}, path + ".tmp")
    os.replace(path + ".tmp", path)

gamma, lam, clip, epochs, mb = 0.999, 0.95, 0.2, 4, 512   # 0.999: looks ~1000 decisions (~5 min) ahead
N, T = args.envs, args.rollout
recent = deque(maxlen=300)
log = open(os.path.join(args.out, "log.jsonl"), "a")


def to_t(o):
    return {k: torch.as_tensor(v) for k, v in o.items()}


step = start_step
obs, mask = env.observe()
t0 = time.time()
update = 0
last_milestone = start_step // 1_000_000
try:
  while (args.steps == 0 or step < args.steps) and not os.path.exists(os.path.join(args.out, "STOP")):
      buf = {k: [] for k in ("lane", "stats", "slots", "mask", "act", "logp", "val", "rew", "done")}
      for t in range(T):
          with torch.no_grad():
              ot = to_t(obs)
              logits, val = net(ot["lane"], ot["stats"], ot["slots"])
              logits = logits.masked_fill(~torch.as_tensor(mask), -1e9)
              dist = torch.distributions.Categorical(logits=logits)
              a = dist.sample()
          rew, done, infos = env.step(a.numpy())
          for k in ("lane", "stats", "slots"):
              buf[k].append(obs[k])
          buf["mask"].append(mask); buf["act"].append(a.numpy()); buf["logp"].append(dist.log_prob(a).numpy())
          buf["val"].append(val.numpy()); buf["rew"].append(rew); buf["done"].append(done)
          for inf in infos:
              if inf:
                  recent.append(inf)
          obs, mask = env.observe()
          step += N
      with torch.no_grad():
          ot = to_t(obs)
          _, last_val = net(ot["lane"], ot["stats"], ot["slots"])
      rew, val, dn = np.array(buf["rew"]), np.array(buf["val"]), np.array(buf["done"])
      adv = np.zeros_like(rew)
      gae = 0
      for t in reversed(range(T)):
          nv = last_val.numpy() if t == T - 1 else val[t + 1]
          delta = rew[t] + gamma * nv * (1 - dn[t]) - val[t]
          gae = delta + gamma * lam * (1 - dn[t]) * gae
          adv[t] = gae
      ret = adv + val
      flat = lambda x: np.asarray(x).reshape(T * N, *np.asarray(x).shape[2:])
      D = {k: torch.as_tensor(flat(buf[k])) for k in ("lane", "stats", "slots", "mask", "act", "logp")}
      D["adv"], D["ret"] = torch.as_tensor(flat(adv)), torch.as_tensor(flat(ret))
      for _ in range(epochs):
          perm = torch.randperm(T * N)
          for i in range(0, T * N, mb):
              j = perm[i:i + mb]
              logits, v = net(D["lane"][j], D["stats"][j], D["slots"][j])
              logits = logits.masked_fill(~D["mask"][j], -1e9)
              dist = torch.distributions.Categorical(logits=logits)
              lp = dist.log_prob(D["act"][j])
              ratio = (lp - D["logp"][j]).exp()
              A = D["adv"][j]; A = (A - A.mean()) / (A.std() + 1e-8)
              pl = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
              vl = Fn.mse_loss(v, D["ret"][j])
              ent = dist.entropy().mean()
              loss = pl + 0.5 * vl - 0.01 * ent
              opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
      update += 1
      if recent:
          res = np.array([r["result"] for r in recent])
          parts = {k: float(np.mean([r["parts"][k] for r in recent])) for k in recent[0]["parts"]}
          rec = {"step": step, "episodes": len(recent), "win": float(np.mean(res == 1)), "loss": float(np.mean(res == -1)),
                 "sps": round((step - start_step) / (time.time() - t0)), "reward_parts": parts,
                 "enemy_base_left": float(np.mean([r["enemy_base_left"] for r in recent]))}
          log.write(json.dumps(rec) + "\n"); log.flush()
          if update % 5 == 0:
              print(f"step {step:>9}  win {rec['win']:.2f}  loss {rec['loss']:.2f}  enemy base left {rec['enemy_base_left']:.2f}  "
                    f"{rec['sps']} steps/s  " + " ".join(f"{k}={v:+.2f}" for k, v in parts.items()), flush=True)
      if update % 20 == 0:
          save(os.path.join(args.out, "latest.pt"))
      if step // 1_000_000 > last_milestone:       # keep a snapshot every million steps
          last_milestone = step // 1_000_000
          save(os.path.join(args.out, f"ckpt_{last_milestone}M.pt"))
except KeyboardInterrupt:
    print('stopping: saving checkpoint...', flush=True)
finally:
    save(os.path.join(args.out, 'latest.pt'))
    env.close()
