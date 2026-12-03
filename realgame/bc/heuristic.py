"""Rule-based bot. Run while a stage is in progress: python -m bc.heuristic"""
import time

from . import layout, vision
from .device import Device

# What each slot in your lineup is. Edit to match your team.
#   "shield"  = cheap meat shield, deploy whenever ready
#   "attacker"= deploy when ready and wallet has been levelled a bit
#   "skip"    = never deploy (e.g. empty slot)
SLOT_ROLES = ["shield", "shield", "attacker", "attacker", "attacker"]

WALLET_LEVELS_WANTED = 3   # level the worker cat this many times early on
TICK = 0.4                 # seconds between decisions


def run():
    dev = Device()
    wallet_levels = 0
    started = time.time()
    print("Bot running. Ctrl+C to stop.")
    while True:
        img = dev.screenshot()
        if not vision.in_battle(img):
            print("Not in battle (stage over or paused). Stopping.")
            break

        ready = vision.slots_ready(img)
        acted = None

        if wallet_levels < WALLET_LEVELS_WANTED and vision.wallet_ready(img):
            dev.tap_box(layout.WALLET)
            wallet_levels += 1
            acted = f"wallet -> level {wallet_levels + 1}"
        elif vision.cannon_ready(img):
            dev.tap_box(layout.CANNON)
            acted = "cannon"
        else:
            # Shields first so attackers are protected, then attackers once the economy is up.
            for role in ("shield", "attacker"):
                if role == "attacker" and wallet_levels < WALLET_LEVELS_WANTED and time.time() - started < 20:
                    continue
                for i, r in enumerate(SLOT_ROLES):
                    if r == role and ready[i]:
                        dev.tap_box(layout.SLOTS[i])
                        acted = f"deploy slot {i} ({role})"
                        break
                if acted:
                    break

        if acted:
            print(f"{time.time() - started:6.1f}s  {acted}")
        time.sleep(TICK)


if __name__ == "__main__":
    run()
