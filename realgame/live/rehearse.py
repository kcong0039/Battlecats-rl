"""Rehearse a stage in BCU before playing it for real, and record labeled screenshots.

    python -m live.rehearse --stage 000003,9,30,1 --lineup yours --level 20 --ckpt latest.pt --out packs/eoc2_31

Why: the agent never sees pixels. It sees a "lane map" (which unit types stand where, how many), money, cooldowns,
base HP. To play the real game we must rebuild that from a screenshot. BCU draws battles with the game's own
sprites and UI, and it knows the exact truth for every frame, so we let the agent play the stage in BCU a few times
and save (screenshot, truth) pairs with random camera zoom/scroll. fieldnet.py then learns to read unit positions
and types from screenshots, digits.py learns the money/base-HP digits, and hud.py learns what a ready deploy button
looks like, all for exactly this stage's enemies and your lineup.

Output folder ("stage pack"): frames/*.jpg, labels.jsonl (one line per frame), meta.json (stage facts: slot prices
and cooldowns, unit stats, worker-level table, cannon charge time, boss triggers, base HP, stage length).
"""
import argparse
import json
import os

import numpy as np

from . import AGENT  # noqa: F401
from bcenv import FOCUS_LINEUPS, FRAMES_PER_STEP, USER_LINEUP, Bridge, Episode, treasures_for
from .policy import Policy


def parse_lineup(spec, level):
    """"yours" (the EoC team in bcenv), a named comp (bcenv.FOCUS_LINEUPS), or "id:form[:level],..." (10 max)."""
    units = USER_LINEUP if spec == "yours" else FOCUS_LINEUPS.get(spec) or spec.split(",")
    out = [u if u == "-" or u.count(":") == 2 else f"{u}:{level}" for u in units]
    return (out + ["-"] * 10)[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="mc,map,stage,star (BCU ids), e.g. 000003,9,30,1")
    ap.add_argument("--lineup", default="yours")
    ap.add_argument("--level", type=int, default=30)
    ap.add_argument("--treasures", default="auto", help='"auto" = k4f rule (all obtainable, superior), or BCU spec')
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--battles", type=int, default=6)
    ap.add_argument("--size", default="2400x1080", help="your emulator's screen size (landscape)")
    ap.add_argument("--every", type=int, default=2, help="save a frame every N agent steps")
    ap.add_argument("--max-frames", type=int, default=3000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    mc, m, st, star = a.stage.split(",")
    stage = (mc, int(m), int(st), int(star))
    W, H = map(int, a.size.lower().split("x"))
    rng = np.random.default_rng(a.seed)
    lineup = parse_lineup(a.lineup, a.level)
    tr = treasures_for(stage, rng) if a.treasures == "auto" else a.treasures
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)

    b = Bridge(os.environ["BCU_CP"], os.environ["BCU_HOME"])
    b.send(f"stageinfo {mc} {m} {st} {star}")
    info = b.recv()
    policy = Policy(a.ckpt, len(b.feature_names))
    print(f"stage {a.stage}: length {info['len']}, base HP {info['basehp']}, lineup {','.join(lineup)}, "
          f"treasures {tr}, agent width {policy.width}", flush=True)

    meta = {"stage": list(stage), "lineup": lineup, "treasures": tr, "size": [W, H], "len": info["len"],
            "lim": info.get("lim", {}), "features": b.feature_names, "types": {}, "worker": {}, "cannon_rate": None,
            "wins": 0, "battles": 0}
    labels = open(os.path.join(a.out, "labels.jsonl"), "w")
    names = {}                     # bridge type key -> name ("u0f2" = cat 0 form 2, "e12" = enemy 12)
    n_frames = 0
    for battle in range(a.battles):
        b.send(f"reset {int(rng.integers(1 << 62))} {mc} {m} {st} {star} {tr} {','.join(lineup)}")
        s = b.recv()
        if "error" in s:
            raise SystemExit(f"BCU could not start the battle: {s['error']}")
        ep = Episode((stage, lineup, tr), b.feature_names)
        ep.lim = meta["lim"]
        if battle == 0:
            meta.update(slots=[[p, mc_, names.get(k, k)] for p, _, mc_, k in s["slots"]],
                        triggers=s.get("triggers", []), ebase=s["ebase"], ubase=s["ubase"], maxCannon=s["maxCannon"])
        eps_noise = 0.15 if battle % 2 else 0.0       # half the battles a bit random, for more varied scenes
        step, cannon_prev = 0, s["cannon"]
        while True:
            for key, raw, name in s.get("types", []):
                names[key] = name
                meta["types"][name] = raw
            ep.absorb(s)
            if battle == 0 and step == 0:
                meta["slots"] = [[p, mc_, names.get(k, "")] for p, _, mc_, k in s["slots"]]
            meta["worker"][str(s["workLv"])] = [s["maxMoney"], s["upgradeCost"]]
            if meta["cannon_rate"] is None and 0 < s["cannon"] < s["maxCannon"] and cannon_prev == 0:
                meta["cannon_rate"] = s["cannon"] / max(s["time"], 1)       # charge per game frame
            cannon_prev = s["cannon"]
            if step % a.every == 0 and n_frames < a.max_frames:
                zoom = 0.0 if rng.random() < 0.6 else float(rng.uniform(0, 0.4))
                scroll = float(rng.uniform(0, 1))
                path = f"frames/{n_frames:06d}.jpg"
                # 70% of frames over a random background: the real game can show a stage over another background
                # than BCU (EoC Moon 3: blue forest in the game, orange sunset in BCU), and the reader must not care
                bg = -1 if rng.random() < 0.3 else int(rng.integers(1000))
                b.send(f"snap {os.path.abspath(os.path.join(a.out, path))} {W} {H} {zoom:.3f} {scroll:.3f} {bg}")
                cam = b.recv()
                labels.write(json.dumps({
                    "frame": path, "battle": battle, "cam": {"siz": cam["siz"], "pos": cam["pos"]},
                    "ents": [[d, names[k], p, hp, mh] for d, k, p, hp, mh, *_ in s["ents"]],
                    "money": s["money"], "maxMoney": s["maxMoney"], "workLv": s["workLv"],
                    "cannon": s["cannon"], "maxCannon": s["maxCannon"], "ebase": s["ebase"], "ubase": s["ubase"],
                    "slots": [[p, c, mc_] for p, c, mc_, _ in s["slots"]], "time": s["time"]}) + "\n")
                n_frames += 1
            if s["result"] != 0 or s["time"] >= 600 * 30:
                break
            obs, mask = ep.obs(), ep.mask()
            if rng.random() < eps_noise:
                act = int(rng.choice(np.flatnonzero(mask)))
            else:
                act, _ = policy.act(obs, mask, greedy=False, rng=rng)
            bact = -1 if act == 0 else (act - 1 if act <= 10 else (10 if act == 11 else 11))
            b.send(f"step {bact} {FRAMES_PER_STEP}")
            s = b.recv()
            step += 1
        meta["battles"] += 1
        meta["wins"] += int(s["result"] > 0)
        print(f"battle {battle + 1}/{a.battles}: {'win' if s['result'] > 0 else 'loss' if s['result'] < 0 else 'timeout'}"
              f" in {s['time'] / 30:.0f}s, {n_frames} frames saved", flush=True)
        if n_frames >= a.max_frames:
            break
    meta["slots"] = [[p, mc_, nm] for p, mc_, nm in meta["slots"]]
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    b.close()
    print(f"stage pack written to {a.out}: {n_frames} frames, {len(meta['types'])} unit types "
          f"({sum(1 for n in meta['types'] if n.startswith('e'))} enemies)")


if __name__ == "__main__":
    main()
