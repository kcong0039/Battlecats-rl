# How this works: a walkthrough

This explains every piece of the Battle Cats agent, in the order the data flows.
The network is written in **PyTorch** (Python). The game runs in **BCU**
(Battle Cats Ultimate, a fan-made Java remake of the battle engine).
The learning algorithm is **PPO** (Proximal Policy Optimization), written out
by hand in `agent/train.py` so you can read every line of it.

```
 BCU battle engine (Java)  <-- text commands -->  Python env  -->  PyTorch network  -->  action
   bridge/Bridge2.java          stdin/stdout       agent/bcenv.py    agent/model.py
                                                         ^                  |
                                                         +---- reward ------+  (agent/train.py: PPO)
```

---

## 1. Why a simulator instead of the real game

Reinforcement learning works by trial and error, and it needs a lot of trials.
A real battle takes about 3 minutes, so on a phone you'd get about 20 battles an
hour, plus energy costs. The agent needs tens of thousands.

BCU contains a full re-implementation of the battle rules: unit stats, enemy
spawn scripts, knockback, abilities, money, cooldowns. We run it **with no
window** and step it as fast as the CPU allows. A 3-minute battle takes about 1
second, and we run several at once.

## 2. The bridge (Java): `bridge/Bridge2.java`

BCU is a Java program with a GUI. The bridge is a tiny Java program that:

1. Loads BCU's game data without opening any windows (`Boot.java`,
   `HeadlessContext.java`, `NoSound.java`).
2. Creates a battle (`SBCtrl` is BCU's battle controller) for a stage, a lineup
   and treasure settings.
3. Reads commands from stdin and writes JSON to stdout:
   - `reset <seed> <map collection> <map> <stage> <star> <treasures> <lineup>` starts a battle
   - `step <action> <frames>` presses a button, then advances the battle (30 frames = 1 second)

Each reply describes the battle: money, wallet level, cannon charge, base HP,
each lineup slot's price and cooldown, and every unit on the field
(`[side, type, position, hp, maxHp]`).

It also tracks, per step, the things we reward: damage dealt to enemies,
enemies killed, **bounty money** earned from kills, and the **value of cats
lost** (what you paid for cats that died).

### Units are described by what they are, not their names

The first time a unit or enemy type appears, the bridge sends a **feature
vector** for it: HP, DPS, range, speed, area or single attack, long distance,
knockback count, attack interval, value (bounty for enemies, price for cats),
17 trait flags (red, floating, black, metal, angel, alien, zombie, aku, relic,
traitless, eva, witch, baron, beast, sage, villain, infernal), 22 ability flags
(strong against, resist, massive damage, metal killer, zombie killer…) and 32
proc flags (knockback, freeze, slow, crit, wave, surge, weaken, curse, warp,
barrier, shield…).

This is the key to **not overfitting to one stage**. The network never sees
"Doge Dark". It sees "a black enemy with this much HP and this range". So what
it learns about black enemies carries over to every black enemy in the game,
and what it learns about "cats that are strong against black" carries over to
any lineup.

## 3. The environment (Python): `agent/bcenv.py`

This turns the bridge's JSON into numbers for the network, and computes the reward.

### What the network sees (the observation)

**Lane map**: a 2D array of shape `(channels, 48)`. The battlefield, from enemy
base to cat base, is cut into 48 slices. For each slice and each side
(enemies, cats) we add up:
- how many units are there
- how healthy they are
- how much total HP is there
- each unit's feature vector, weighted by its health

So one channel might be "how much *floating enemy* is in this slice", another
"how much *anti-black cat DPS* is in this slice". That's 160 channels × 48 slices.

**Stats** (14 numbers): money, max money, wallet level, upgrade cost, can I
upgrade, cannon charge, cannon ready, both base HPs, battle time, unit counts.

**Slots** (10 × 84): for each lineup slot, that cat's feature vector plus price,
cooldown left, cooldown length, affordable, ready.

**Mask** (13 true/false): which actions are legal right now. You can't deploy a
cat you can't afford or that is cooling down. Illegal actions get probability 0.

### Actions
`0` wait, `1-10` deploy slot 1-10, `11` upgrade wallet, `12` fire cannon.
The agent decides every 1/3 second of game time.

### Rewards: what a real player watches

Every decision gets a reward. Each part is logged separately, so you can see
what the agent is getting better at:

| Part | Reward | Why |
|---|---|---|
| `enemy_base` | +1 × fraction of enemy base HP destroyed | small: damaging the base follows from beating the boss |
| `own_base` | −5 × fraction of your base HP lost | don't lose |
| `bounty` | +0.5 × money from kills ÷ max wallet | farming: stall with a cheap meat shield, kill for money |
| `damage_dealt` | +0.3 × damage to enemies ÷ enemy base HP | hurting enemies at all, early signal (small, so it doesn't farm) |
| `cats_lost` | −0.5 × cost of cats that died ÷ max wallet (cats ≥200¢ only) | wasting money on cats that die for nothing; fodder is meant to die |
| `shield_lost` | −0.075 × cost of cheap cats (<200¢) that died ÷ 1000 (halved Dec 17) | a tiny cost per meat shield, so it shields but does not over-shield and drain the wallet |
| `money_capped` | −0.01 per step at max money, −0.002 per ready slot | income and cooldowns going to waste |
| `cannon_idle` | −0.005 per step the cannon is full while enemies are on the field | use your cannon |
| `wallet_build` | +0.5 per worker level (+0.75 before a boss trigger), × timing (full in the first 60 s, down to 0.3× by 4 min), × 0.3 if our base was hit that step, × 1.3 if the wallet was nearly full | smart upgrades: early, when safe, and with money that would otherwise be wasted (raised Dec 17: it had stopped upgrading at all) |
| `outrange` | +0.9 × damage ÷ enemy base HP × share of attacking DPS from cats no enemy can reach (Dec 17) | outranging: hit from outside the enemy's range |
| `interrupt` | +(0.03 + 0.07 × enemy's HP ÷ biggest enemy's HP) when an enemy winding up an attack (foreswing) gets knocked back, 3× if our cannon fired in the last 2 s; ≤0.4 a step (Dec 17) | interrupt boss attacks, above all with the cannon |
| `cannon_value` | +0.03 per enemy a cannon shot knocks back (up to 10) (Dec 17) | fire the cannon into crowds, not at one peon |
| `backswing` | +0.3 × damage to a big enemy (≥30% of the biggest one's HP) during its backswing / wait between attacks ÷ enemy base HP (Dec 18) | punish recovery frames |
| `cc_window` | +1.0 × damage to a big enemy while it is frozen, slowed or knocked back ÷ enemy base HP (Dec 18) | rushers and kamikazes into crowd-control windows |
| `cc_chain` | +0.04 to 0.12 when a big enemy is crowd-controlled again within 1 s of the last CC wearing off (max 0.3 a step; Dec 19) | chaining freeze / slow / knockback so it never attacks |
| `shield_timing` | +0.01 for a cheap cat (<200¢) sent as a strong enemy nears our front (max 0.6 a battle); −0.01 if no enemy is near (Dec 19) | meat shields at the right moment |
| `boss_ready` | +1.0 × (share of the 3 priciest cats off cooldown − 0.5) when a boss trigger fires (Dec 19) | heavy hitters ready when the boss arrives |
| `win` | +30, plus up to +5 more for winning fast | the goal |
| `loss` | −10 | |
| timeout | −2 | stalling forever |


### Training on many stages: the curriculum
Each battle picks:
- a **stage** from Empire of Cats ch.1-3 (incl. all three Moons), Into the Future ch.1-3, and Cats of the Cosmos ch.1-3
- a **lineup**: yours at a random level 10-30, and 35% of the time with 1-3 cats swapped for random others
- **treasures**: maxed or none, 50/50

Stages aren't picked uniformly. The `Curriculum` class tracks a win rate per
stage and favors stages it wins *sometimes*: that's where it learns the most.
Stages it always wins or always loses come up less.

## 4. The network (PyTorch): `agent/model.py`

```
lane map (160 × 48) --conv1 (64 filters, width 5)--> 64 × 48
                    --conv2 (64 filters, width 5)--> 64 × 48
                    --conv3 (32 filters, width 3)--> 32 × 48 --flatten--> 1536 --> 192
stats (14) ----------------------------------------------------------------> 64
                                                       concat --> "situation" g (256)

each slot (84) --> 64 --> 64 = slot embedding
slot score  = MLP([g, slot embedding]) --> 1 number per slot
wait / wallet / cannon scores = Linear(g)
value (how good is this situation?) = MLP(g)
```

**Why a CNN (convolutional neural network)?** A conv filter slides along the
battlefield and looks at 5 neighboring slices at once. So a filter can learn a
local pattern like "a lot of black-enemy HP right in front of a weak cat front
line", and that detector works at *any* position. Stacking three conv layers
lets later filters combine earlier ones over wider stretches of the field.

**Why score slots with a shared scorer?** The same small network scores every
slot, using that slot's cat description. So it isn't learning "slot 3 is good",
it's learning "a cheap, high-HP, short-range cat is good when a strong enemy is
close". That works for any lineup.

About 525,000 weights in total.

## 5. Learning: PPO, `agent/train.py`

The loop, in plain words:

1. **Play.** Run N battles in parallel for 256 steps each. At every step the
   network outputs a probability for each legal action, and we *sample* one
   (that randomness is how it explores). Store what it saw, what it did, the
   probability it gave that action, the reward, and its value estimate.
2. **Score each decision.** Compute the *advantage*: did things go better or
   worse than the network's own value estimate expected? (Generalized Advantage
   Estimation, `gamma=0.999` so it cares about rewards ~1000 steps ahead, about 5 minutes: long enough to
   see a slow wallet build-up pay off.)
3. **Update.** Nudge the network so actions with positive advantage become more
   likely, and negative ones less. PPO's trick is the **clip**: it refuses to
   change any action's probability by more than ±20% per update, so one lucky
   battle can't wreck what it already knows. At the same time the value head
   learns to predict returns better, and a small entropy bonus keeps it exploring.
4. Repeat millions of times.

The log line shows the win rate over the last 300 battles, and the average of
every reward part, so you can watch it learn to, say, waste less money.

## 5b. Warm start from a scripted player

`heuristic.py` is a simple scripted player (cannon when ready, worker to level 5, spam the 2 cheapest cats,
drop the priciest affordable cat behind them). `pretrain_bc.py` records it playing and trains the network
to copy it (behaviour cloning) before PPO continues, so PPO starts from "plays like a basic human"
instead of rediscovering it.

## 6. Running it

```
# once: install BCU (see README), then
pip3 install -r requirements.txt
scripts/setup_mac.sh ~/BCU
source env.sh
cd agent
python3 train.py --envs 8 --out runs/v2              # train (Ctrl+C any time; checkpoints saved)
python3 evaluate.py runs/v2/latest.pt --stage 000003,9,50,2 --level 20 --treasures none
python3 export_viz.py runs/v2/latest.pt ../viz --lang ~/BCU/assets/lang   # for the visualizer
```

Stage ids: Empire of Cats is map `9` of collection `000003` (stages 0-46, plus
the Moons: 47 = Ch.1, 49 = Ch.2, 50 = Ch.3; star 0/1/2 = Ch.1/2/3).
Into the Future = maps 3-5, Cats of the Cosmos = maps 6-8.

## 6a. Meat shield awareness (slot attention)

Deploying an expensive backliner only pays if something cheap is standing in front of it. Two pieces:
- **Cover features** for every slot (`Episode.cover`): if this cat walked out now it would stop about its
  range behind the enemy front. We add up our cats between that spot and the enemy front (their HP and
  count), estimate how many seconds that shield survives the front enemies' DPS, and whether the front
  enemies outrange it.
- **Slot attention** (`BattleNet.attend`): each slot's cat embedding is a query that attends over the 48
  battlefield columns from the CNN (plus a learned position code). So the scorer for "deploy the 4500¢
  cat" can look exactly at the stretch of field between where it would stand and the enemy front.

## 6b. Watching it play

`agent/record.py` replays a battle with the trained agent and draws every frame with BCU's own battle
painter (the same art and UI as the BCU window, via `bridge/Render.java`), then joins them into an MP4
with ffmpeg. The caption shows each decision, the network's value estimate, and the next base-HP trigger.

```
python3 record.py runs/main/latest.pt --stage 000003,5,47,0 --level 30 --treasures 1 --lineup built \
    --lang ~/Documents/BCU/assets/lang --out videos/itf_moon3.mp4
```

## 6c. Bosses that wait for base damage

Some stages hold back a boss or a big army until the enemy base drops below some % of its HP (ItF Moon
Ch.3: a boss and a 1000%-strength army at 75%). The bridge sends these pending triggers every step, and the
network gets 6 extra stats: how far the base is from the next trigger, whether it's a boss, its total HP and
DPS, how many triggers are left, and a **readiness** score (money, worker level, cannon charge, cats off
cooldown, each 0-1, averaged).

Two rewards teach it to stall and build up first:
- `boss_prepared`: when the base crosses a trigger, `3 × (readiness − 0.5)` for a boss (1× for a normal
  wave). Crossing with a full wallet and everything ready pays; poking the base while broke costs.
- `wallet_build`: +0.05 per worker level bought while a trigger is still pending.

Train with `--focus itfmoons` to spend 60% of battles on ItF Moon Ch.1-3, or `--focus cotcmoons`, a ladder: battles go to the first CotC stages (in story order) the agent does not yet win reliably, plus 15% on the CotC Moons themselves.

## 7. Playing the real game

The agent never sees pixels: it sees the lane map, money, cooldowns and base HP that the bridge hands it. To play
the real game we rebuild exactly that from screenshots of an Android emulator, then reuse `bcenv.Episode` to turn
it into the observation, so the network gets the same kind of input it trained on.

The trick that makes this manageable: BCU draws battles with the game's own sprites and UI, and it knows the truth
for every frame. So before playing a stage for real we **rehearse** it in BCU with your lineup and record
(screenshot, truth) pairs, then train small readers for just that stage: a CNN that outputs how many units of each
type stand in each screen column (`realgame/live/fieldnet.py`), digit templates for money and base HP, and
thumbnails of lit/dim buttons. Camera math (`camera.py`, the game's own formula) turns screen columns back into
lane positions. Things the screen doesn't show well, like cooldowns and cannon charge, are tracked from what we
did. Full walkthrough and setup: [realgame/README.md](../realgame/README.md).

## Things to try once it's working

- Change the reward weights in `Episode.reward` and see how its style changes
  (e.g. make `cats_lost` bigger and it should get stingier).
- Pin one stage with `--fixed 000003,9,50,2` to fine-tune a generalist on a hard stage.
- Look at the visualizer's "what drove this decision" panel to see which enemies and traits it reacts to.
