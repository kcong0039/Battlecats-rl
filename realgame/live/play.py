"""Let the trained agent play a battle in the real game (or on the BCU-backed fake phone, for testing).

    python -m live.play --pack packs/moon1 --ckpt latest.pt                 # real game over ADB
    python -m live.play --pack packs/moon1 --ckpt latest.pt --sim           # fake phone (BCU), scores perception

Before starting (real game): open the stage with the SAME lineup as the pack (same slot order), start the battle,
pinch all the way out, and leave the camera alone. The loop:
  screenshot -> perceive.py builds a BCU-style state -> bcenv.Episode turns it into the agent's observation and
  action mask -> the policy picks wait / deploy slot k / worker cat / cannon -> we tap that button
  -> next screenshot tells us whether the tap worked (a deploy makes the button go dark, a worker level changes
  the wallet size, the cannon button stops flashing).
Ctrl+C stops it. Every tick is logged to --log (JSON lines) so you can see what the agent saw and did.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from . import AGENT, layout  # noqa: F401
from bcenv import Episode
from .perceive import Perceiver
from .policy import Policy, action_name


def tap_for(action, lay, w, h):
    """Screen points to tap for an action id (1-10 slot, 11 wallet, 12 cannon)."""
    if 1 <= action <= 10:
        k = action - 1
        if lay["rows"] == 1:                   # one row on screen: flip rows first for slots 5-9
            pts = []
            if k >= 5 and lay["swap"]:
                pts.append(layout.center(lay["swap"], w, h))
            pts.append(layout.center(lay["slots"][k % 5], w, h))
            return pts
        return [layout.center(lay["slots"][k], w, h)]
    if action == 11:
        return [layout.tap_point(lay, "wallet", w, h)]
    if action == 12:
        return [layout.tap_point(lay, "cannon", w, h)]
    return []


def lane_counts(ents, e_world, u_world, bins=12):
    """Coarse per-side unit counts along the lane, for comparing perception with BCU's truth."""
    out = np.zeros((2, bins))
    span = max(u_world - e_world, 1)
    for d, _, p, *_ in ents:
        out[0 if d == 1 else 1, int(np.clip((p - e_world) / span * bins, 0, bins - 1))] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sim", action="store_true", help="play on the BCU-backed fake phone instead of ADB")
    ap.add_argument("--serial", default=None, help="adb device serial (default: the only one)")
    ap.add_argument("--layout", default=None, help="layout.json from live.calibrate (default: BCU 20:9)")
    ap.add_argument("--tick", type=float, default=1 / 3, help="seconds between decisions (real game)")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of always the top one")
    ap.add_argument("--log", default="play_log.jsonl")
    ap.add_argument("--frames", default=None, help="folder to save each screenshot with the agent's view drawn on")
    ap.add_argument("--sim-frames-per-shot", type=int, default=10)
    ap.add_argument("--sim-scroll", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.pack, "meta.json")))
    lay = layout.load(a.layout)
    stage = tuple(meta["stage"])
    if a.sim:
        from .simdevice import SimDevice
        dev = SimDevice(meta, lay, scroll=a.sim_scroll, frames_per_shot=a.sim_frames_per_shot, seed=a.seed)
    else:
        from .device import AdbDevice
        dev = AdbDevice(a.serial)
    per = Perceiver(a.pack, meta, lay, a.device)
    policy = Policy(a.ckpt, len(meta["features"]))
    ep = Episode((stage, meta["lineup"], meta["treasures"]), meta["features"])
    ep.lim = meta["lim"]
    rng = np.random.default_rng(a.seed)
    log = open(a.log, "w")
    if a.frames:
        os.makedirs(a.frames, exist_ok=True)

    print("waiting for the battle screen (money counter visible)...", flush=True)
    tries = 0
    while True:
        img = dev.screenshot()
        if per.hud.money(img):
            break
        tries += 1
        if tries % 4 == 0:      # say what it sees, so a misread is easy to spot
            print(f"  money box reads {per.hud.money_text(img)!r} (want something like '1234/5000c')", flush=True)
            cv2.imwrite("waiting_shot.png", img)
        time.sleep(0.5)
    dev.start_clock()
    print("battle on. Ctrl+C to stop.", flush=True)

    prev = None          # (action, frame, money, lit before) of the last tap, to confirm it worked
    stats = {"ticks": 0, "taps": 0, "deploys": 0, "money_err": [], "count_err": [], "true_units": []}
    tick_t = time.time()
    try:
        while True:
            img = img if stats["ticks"] == 0 else dev.screenshot()
            frame = dev.frame()
            lit_before = per.last.get("lit")
            ready_before = per.last.get("cannon_ready")
            s = per.state(img, frame)
            # did the last tap work?
            if prev is not None:
                act, f0, money0 = prev
                if 1 <= act <= 10:
                    k = act - 1
                    price = meta["slots"][k][0]
                    went_dark = lay.get("read_slots", True) and lit_before and lit_before[k] and not per.last["lit"][k]
                    # without button reading: a tap on a slot we believed ready and affordable goes through
                    tracked_ok = not lay.get("read_slots", True) and lit_before and lit_before[k]
                    if went_dark or tracked_ok or (per.last["money_read"] and money0 - s["money"] >= 0.6 * price):
                        per.deployed(k, f0)
                        stats["deploys"] += 1
                elif act == 12 and (not lay.get("read_cannon", True) or
                                    (ready_before and not per.last["cannon_ready"])):
                    per.fired(f0)
                prev = None
            if not a.sim and (s["result"] != 0 or per.unread > 15):
                break
            ep.absorb(s)
            obs, mask = ep.obs(), ep.mask()
            act, p = policy.act(obs, mask, greedy=not a.sample, rng=rng)
            for x, y in tap_for(act, lay, img.shape[1], img.shape[0]):
                dev.tap(x, y)
            if act:
                stats["taps"] += 1
                prev = (act, frame, s["money"])
            rec = {"t": round(frame / 30, 2), "act": action_name(act), "p": round(float(p[act]), 3),
                   "money": s["money"], "max": s["maxMoney"], "lv": s["workLv"], "ebase": s["ebase"][0],
                   "ubase": s["ubase"][0], "cannon": round(s["cannon"] / max(s["maxCannon"], 1), 2),
                   "lit": [int(x) for x in per.last["lit"]], "units": [len([e for e in s["ents"] if e[0] == 1]),
                                                                       len([e for e in s["ents"] if e[0] == -1])]}
            if a.sim:                                  # score perception against BCU's truth
                tr = dev.truth()
                rec["true"] = {"money": tr["money"], "ebase": tr["ebase"][0], "ubase": tr["ubase"][0],
                               "units": [len([e for e in tr["ents"] if e[0] == 1]), len([e for e in tr["ents"] if e[0] == -1])]}
                stats["money_err"].append(abs(tr["money"] - s["money"]))
                pc = lane_counts(s["ents"], meta["ebase"][2], meta["ubase"][2])
                tc = lane_counts(tr["ents"], meta["ebase"][2], meta["ubase"][2])
                stats["count_err"].append(np.abs(pc - tc).sum())
                stats["true_units"].append(tc.sum())
                if s["result"] != 0 and "perceived_end" not in stats:
                    stats["perceived_end"] = (s["result"], frame / 30, tr["result"])
                if tr["result"] != 0:
                    s["result"] = tr["result"]
                    break
            log.write(json.dumps(rec) + "\n")
            if a.frames and stats["ticks"] % 3 == 0:
                vis = img.copy()
                cv2.putText(vis, f"t={rec['t']}s {rec['act']} money {s['money']}/{s['maxMoney']} lv{s['workLv']} "
                            f"base {s['ebase'][0]} units e{rec['units'][0]} c{rec['units'][1]}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                for d, k, pos, *_ in s["ents"]:
                    x = int(per.cam.to_screen(pos))
                    cv2.circle(vis, (x, int(0.66 * img.shape[0]) + (8 if d == 1 else -8)), 5,
                               (0, 0, 255) if d == 1 else (255, 0, 0), -1)
                cv2.imwrite(os.path.join(a.frames, f"{stats['ticks']:05d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            stats["ticks"] += 1
            if not a.sim:
                time.sleep(max(0.0, a.tick - (time.time() - tick_t)))
                tick_t = time.time()
    except KeyboardInterrupt:
        print("stopped")
    result = s["result"]
    print(f"battle over: {'WIN' if result > 0 else 'LOSS' if result < 0 else 'ended/unknown'} after "
          f"{dev.frame() / 30:.0f}s, {stats['ticks']} decisions, {stats['taps']} taps, {stats['deploys']} deploys seen")
    if a.sim and stats["money_err"]:
        print(f"perception vs BCU truth: money off by {np.mean(stats['money_err']):.0f} on average, unit counts off by "
              f"{np.mean(stats['count_err']):.1f} per tick (of {np.mean(stats['true_units']):.1f} units on the field)")
        if "perceived_end" in stats:
            r, t, tr = stats["perceived_end"]
            print(f"perception thought the battle ended ({'win' if r > 0 else 'loss'}) at {t:.0f}s; "
                  f"BCU said {'over' if tr else 'still on'} then")
    dev.close()
    return result, stats


if __name__ == "__main__":
    main()
