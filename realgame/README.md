# Playing the real Battle Cats

The agent learned in BCU, where it reads the battle straight from the engine. In the real game all we get is the
screen. So this folder does three things:

1. **Rehearse** the stage in BCU with your real lineup, recording screenshots together with BCU's exact truth.
2. **Learn to read the screen** from those recordings: where each unit stands, money, base HP, which buttons are lit.
3. **Play**: screenshot the emulator, rebuild the same observation the agent trained on, let the agent pick a
   button, tap it over ADB. About 3 decisions a second, like in training.

```
 emulator screen ──adb screencap──> perceive.py ──BCU-style state──> bcenv.Episode ──observation──> policy
      ^                              fieldnet (units)                  (same code as training)        │
      │                              hud + digits (money, base HP,                                    │
      └─────────────adb input tap──── buttons, cannon)  <──────────── wait / deploy k / worker / cannon ┘
```

`live/` is the new code. `bc/` and `tools/` are the older rule-based bot, kept for reference.

## Setup on your Mac (once)

1. **Emulator.** Install Android Studio (free). Device Manager > Create device > Pixel 7 with a **Google Play,
   arm64-v8a** image (runs natively on the M4). Start it, sign in to Play Store, install The Battle Cats.
   Use a spare account: PONOS's terms forbid automation tools, so there's ban risk. Stay out of ranked modes.
2. **ADB.** `brew install android-platform-tools`, then `adb devices` should list `emulator-5554`.
3. **Python.** From the repo: `pip3 install -r requirements.txt opencv-python` (torch picks the M4 GPU by itself).
4. **BCU** is already set up for training (`source env.sh` after `scripts/setup_mac.sh`).
5. Note your emulator's screen size: `adb shell wm size` (Pixel 7: 2400x1080 in landscape).

## Playing a stage

Everything runs from `realgame/` with `source ../env.sh` done.

```bash
# 1. rehearse in BCU (~2-4 min): your lineup in slot order (unit id:form:level), the stage's BCU id
python3 -m live.rehearse --stage 000003,3,47,0 --lineup 0:2:30,1:2:30,376:2:30,197:1:30,32:2:30,267:2:30,658:2:30,360:1:30,359:2:30,25:1:30 \
    --ckpt ../agent/runs/main/latest.pt --size 2400x1080 --battles 10 --out packs/moon1

# 2. learn the screen (~1 min for the HUD, a few minutes for the unit reader on the M4)
python3 -m live.hud packs/moon1
python3 -m live.fieldnet packs/moon1

# 3. in the emulator: open the stage with the SAME lineup, start the battle, pinch all the way out.
#    Check the boxes once per phone:
python3 -m live.calibrate --grab --pack packs/moon1      # writes shot_boxes.png, prints what it reads

# 4. play
python3 -m live.play --pack packs/moon1 --ckpt ../agent/runs/main/latest.pt --frames runs/moon1_frames
```

`--lineup` also takes `yours` (the EoC team in `agent/bcenv.py`) or a named comp such as `itfmoons`. Treasures
default to the project rule (every treasure and crystal obtainable by that stage, superior). If your save differs,
pass `--treasures` with BCU's `p:E:I:C:A:S` string, otherwise prices and enemy strength in the rehearsal won't
match the real game. Stage restrictions are the game's own, so pick a lineup that's legal for the stage.

`play.py` logs every decision to `play_log.jsonl` (what it read, what it did, the action's probability), and with
`--frames` saves screenshots with the agent's view drawn on top: red dots are enemies, blue dots are cats, at the
positions the agent thinks they're at.

## How each piece works (and why)

**Why rehearse per stage?** Recognising all 1,000+ cats and enemies from pixels is a big vision problem. One stage
only has your 10 cats and a handful of enemies, and BCU will draw unlimited labeled examples of exactly those, with
the game's own sprites. So each stage gets its own small reader, trained in minutes. `rehearse.py` lets the agent
play the stage in BCU (half the battles with some random moves for variety) and saves a frame every 2 decisions
at a random camera zoom and scroll, plus everything BCU knows: every unit's type, position and HP, money, base HP,
cooldowns, cannon charge. It also saves stage facts to `meta.json`: slot prices and cooldowns, unit stats, the
worker-level table, cannon charge speed, and the boss triggers.

**Camera math (`camera.py`).** The game (and BCU, which copies it) draws position `x` at screen pixel
`(x * 0.32 + 200) * zoom + scroll`. If we can see where a base is, we can solve for the camera, and then turn any
screen column back into "how far along the lane", which is what the agent's lane map is made of.

**The unit reader (`fieldnet.py`).** A small CNN looks at the battlefield band of the screenshot, squashes it
vertically (units all stand on one ground line, so only the column matters), and outputs, for every unit type in
the stage, a "density" across 128 screen columns: how many of that type stand there. It's the trick crowd-counting
models use: 30 stacked Basic Cats are just a taller bump, no need to box each one. Two extra rows mark the two
bases, which fixes the camera. `perceive.py` maps the columns to the agent's 48 lane bins.

**Numbers (`digits.py`, `hud.py`).** The game draws digits from images, and BCU uses the very same images, so we
learn each digit's shape from rehearsal frames where the true number is known, then read the real screen by
template matching. Money is read every tick. Base HP is read from the text above each base, and only accepted if
it says `N/MAX` with the right MAX and two readings in a row agree. The max money also tells us the worker level,
since each level has its own wallet size.

**Buttons.** Whether a deploy button is lit (affordable and cooled down) and whether the cannon is charged come
from a nearest-neighbour check on a 12x12 thumbnail of the button, against rehearsal examples of that same button.

**What's tracked instead of read.** Cooldown left: when we tap slot k and the button goes dark (or money drops by
its price), we note the frame, and the cooldown counts down from the slot's known cooldown. Cannon charge: from the
last time we saw it fire, at the known charge speed. Battle time: wall clock x 30 frames a second.

## What the agent can't see yet (known gaps)

- **Unit HP.** The game shows no HP bars, so every unit counts as full HP. The agent trained with exact HP
  fractions in its lane map, so it may over-rate a nearly dead enemy. The fix is on the training side: fine-tune
  with an observation that hides HP the same way (frac = 1), so the agent learns to play with what a person sees.
- **Enemy fight state.** Since Dec 17 the agent also sees whether enemies are mid-attack, knocked back, frozen,
  slowed or weakened. The screen reader doesn't read those yet, so those lane channels stay 0 in the real game.
- **Off-screen units.** Fully pinched out, most stages fit on screen. On long ones the far end is cut off, and the
  agent sees no enemies there.
- **Enemies the rehearsal never met.** A boss that only shows up after a base-HP trigger the agent never reached in
  BCU has no examples, so the reader can't see it. Rehearse more battles, or use a stronger lineup in rehearsal.
- **BCU vs real game look.** Same sprites and UI art, but small differences (fonts, effects, button frames) can
  confuse the readers. `calibrate.py --pack` shows quickly whether money and buttons read right on your phone;
  if they don't, send a screenshot to Claude.
- **Menus.** You start the battle yourself; the bot only plays the battle.

## Tested so far

Only in the cloud, against `--sim`, a fake phone that serves BCU frames at 2400x1080 and turns taps into BCU
actions. That checks the whole loop (screen reading, observation, decisions, taps, tap confirmation) against BCU's
truth, but not the look of the real game.

Dec 17 2026, ItF Moon ch.1, k4f's ItF comp at lv30, small (96.7M) network, stage pack from 10 rehearsal battles:
- held-out rehearsal frames: money read right 99%, base HP 79% (the rest unreadable, then the last value is kept),
  buttons and cannon 100%, bases found 99%, unit count off by ~2.8 of ~32 per frame
- playing from pixels on the fake phone: **4/4 wins, average 64 s**. The same agent with BCU's exact state: 4/4,
  average 69 s. Money read exactly every tick; lane counts (12 slices x 2 sides) off by ~10 of ~30 units per tick,
  mostly units put one slice off.

## Files

| File | What |
|---|---|
| `live/rehearse.py` | play the stage in BCU, save labeled screenshots + stage facts (a "stage pack") |
| `live/fieldnet.py` | the unit reader: screenshot -> per-type unit density across the screen |
| `live/digits.py`, `live/hud.py` | money / base HP digits, lit buttons, cannon |
| `live/camera.py` | world position <-> screen pixel |
| `live/perceive.py` | screenshot -> BCU-style state (what bcenv.Episode needs) |
| `live/policy.py` | load a checkpoint, pick actions |
| `live/device.py` | ADB screenshots and taps |
| `live/simdevice.py` | fake phone backed by BCU, for testing |
| `live/play.py` | the game loop |
| `live/calibrate.py` | check button boxes and readings on a real screenshot |
| `live/layout.py` | where the buttons are (fractions of the screen) |
