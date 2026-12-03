# Battle Cats bot

A bot that watches The Battle Cats running in an Android emulator on your Mac,
and plays it by sending taps over ADB. Plan: rule-based bot first, then imitation
learning from your own play, then RL fine-tuning (PPO).

## 1. Set up the emulator (MacBook, Apple Silicon)

1. Install Android Studio (free): https://developer.android.com/studio
2. Android Studio > More Actions > Virtual Device Manager > Create device.
   - Pick a phone such as **Pixel 7**.
   - Pick a system image whose name says **Google Play** and **arm64-v8a**
     (ARM images run natively on M-series chips, so it is fast).
3. Start the emulator, sign in to Google Play, install The Battle Cats.
   Tip: use a spare Google account / fresh save if you want to keep your main save safe.
4. Install ADB and check it can see the emulator:
   ```
   brew install android-platform-tools
   adb devices          # should list emulator-5554
   ```

## 2. Set up Python

```
cd battlecats
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
PyTorch uses the M4's GPU through Apple's "mps" backend automatically.

## 3. Calibrate the screen layout

Start a stage in the game, wait until the deploy buttons show, then:
```
python -m tools.snap                 # saves shots/latest.png
python -m tools.calibrate shots/latest.png   # saves shots/calibrated.png with boxes drawn
```
Open `shots/calibrated.png`. Each box should sit on the thing it is named after.
If one is off, edit the fractions in `bc/layout.py` and run calibrate again.
(Or send the screenshot to Claude and it will fix the numbers.)

## 4. Run the rule-based bot

Start a stage, then:
```
python -m bc.heuristic
```
Ctrl+C stops it. It levels the wallet, keeps cheap meat shields flowing,
deploys stronger cats when affordable, and fires the cannon when charged.
Which slot is which role is set at the top of `bc/heuristic.py`.

## Files
- `bc/device.py`   ADB screenshots and taps
- `bc/layout.py`   where each button is on screen (fractions of width/height)
- `bc/vision.py`   reads the screen: which slots are lit, base HP, battle over
- `bc/heuristic.py` the rule-based bot
- `bc/env.py`      Gymnasium environment for RL (step = act, wait, look)
- `tools/`         screenshot and calibration helpers

## ToS note
PONOS's terms forbid third-party automation tools, so there is some ban risk.
Stick to normal stages, avoid ranked modes, and prefer a spare account.
