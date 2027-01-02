# battlecats-rl

A reinforcement learning agent that learns to play **The Battle Cats**: when to deploy which cat,
when to upgrade the wallet, when to fire the cannon, based on what's on the battlefield.

- **Simulator:** BCU (Battle Cats Ultimate)'s battle engine, run headless from Java. About 200x real time.
- **Network:** PyTorch. A 1D CNN reads the battlefield, plus a shared scorer that rates each cat in your lineup.
- **Learning:** PPO, written out in plain PyTorch in `agent/train.py`.
- **Generalizes:** units are described by stats, traits and abilities, never by name. It trains on many stages and lineups.

**New here? Read [docs/LEARN.md](docs/LEARN.md).** It walks through every piece.

## Quick start (Mac, Apple Silicon)

1. Install Java: `brew install openjdk` and link it:
   `sudo ln -sfn $(brew --prefix)/opt/openjdk/libexec/openjdk.jdk /Library/Java/JavaVirtualMachines/openjdk.jdk`
2. Install BCU: put [BCU-Initializer.jar](https://github.com/battlecatsultimate/bcu-assets/raw/master/jar/BCU-Initializer.jar)
   in `~/BCU`, run `java -jar BCU-Initializer.jar`, and let it finish downloading. Then quit BCU.
3. `pip3 install -r requirements.txt`
4. `scripts/setup_mac.sh ~/BCU`
5. `scripts/train_forever.sh` trains nonstop (resumes after restarts, keeps the Mac awake). Stop with Ctrl+C or `touch agent/runs/main/STOP`.

The first run spends a few minutes building a catalog of every cat (cached afterwards).
Training covers ~5,000 stages (main chapters, zombie outbreaks, Aku, Legend, Uncanny Legends, events) with lineups
built per stage from every cat in the game (`agent/lineups.py`). EoC Ch.1 uses level 10, EoC Ch.2-3 level 20, everything else level 30.

## Layout

| Path | What |
|---|---|
| `bridge/` | Java: runs BCU battles with no window, talks JSON over stdin/stdout |
| `agent/bcenv.py` | Environment: observations, legal-action masks, rewards, stage curriculum |
| `agent/model.py` | The neural network (CNN + slot scorer + value head) |
| `agent/train.py` | PPO training loop (runs forever by default, auto-resumes) |
| `agent/lineups.py` | Builds a lineup for each stage from every cat: meat shields, trait counters, a long-ranger, attackers |
| `scripts/train_forever.sh` | Nonstop training with auto-restart |
| `agent/evaluate.py` | Play a checkpoint on one stage and report results |
| `agent/export_viz.py` | Export a checkpoint for the network visualizer |
| `viz/` | Interactive page showing every layer and weight |
| `realgame/` | Play the real game: rehearse a stage in BCU, learn to read the screen, play over ADB (see realgame/README.md) |

## Fair play

This trains in a fan-made simulator. Automating the real game is against PONOS's terms of
service. If you ever connect it to the real game, use a spare account and stay away from ranked modes.


## Moving a checkpoint between machines

Only one machine should train at a time (two separately trained copies can't be merged).
- `scripts/push_checkpoint.sh` uploads `agent/runs/main/latest.pt` (+ `log.jsonl`) to the `checkpoints` branch.
- `scripts/pull_checkpoint.sh` downloads it into `agent/runs/main/` so `train_forever.sh` resumes from it.
