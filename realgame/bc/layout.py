"""Where things are on the battle screen, as fractions of (width, height).

Boxes are (x0, y0, x1, y1). These are starting guesses for a 16:9-ish phone in
landscape. Check them with `python -m tools.calibrate shots/latest.png`.
"""

# Deploy buttons, bottom row of 5 (slot 0 is leftmost).
SLOTS = [
    (0.215 + i * 0.118, 0.80, 0.215 + i * 0.118 + 0.108, 0.98)
    for i in range(5)
]
# The button that flips to the second row of 5 cats (if your lineup has 10).
SWAP_ROW = (0.80, 0.80, 0.86, 0.98)

WALLET = (0.00, 0.78, 0.15, 1.00)   # worker cat level-up, bottom left
CANNON = (0.86, 0.76, 1.00, 1.00)   # cat cannon, bottom right
MONEY = (0.70, 0.02, 0.99, 0.10)    # "123/1500c" counter, top right
PAUSE = (0.00, 0.00, 0.08, 0.12)

# Rough strips for the HP text above each base (enemy base on the left).
ENEMY_BASE_HP = (0.02, 0.20, 0.25, 0.30)
CAT_BASE_HP = (0.75, 0.20, 0.98, 0.30)

ALL_BOXES = {
    **{f"slot{i}": b for i, b in enumerate(SLOTS)},
    "swap": SWAP_ROW, "wallet": WALLET, "cannon": CANNON, "money": MONEY,
    "pause": PAUSE, "enemy_hp": ENEMY_BASE_HP, "cat_hp": CAT_BASE_HP,
}
