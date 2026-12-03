"""A simple scripted player, used to warm-start the network (behaviour cloning) before PPO.

Plays like a basic human: fire the cannon when enemies are out, upgrade the worker to level 5 first,
spam the two cheapest cats nonstop as meat shields, and drop the most expensive affordable cat behind them.
With k4f's ItF comp it beats ItF Moon 1 every time (but not Moon 2/3: that's what PPO is for).
"""


def act(ep):
    s, m = ep.s, ep.mask()
    enemies = any(e[0] == 1 for e in s["ents"])
    if m[12] and enemies:
        return 12                                             # cannon
    if m[11] and s["workLv"] < 5:
        return 11                                             # worker / wallet first
    slots = [(p, k) for k, (p, c, _, _) in enumerate(s["slots"]) if p >= 0]
    by_price = sorted(slots)
    shields = [k for _, k in by_price[:2]]
    if enemies:
        for k in shields:
            if m[1 + k]:
                return 1 + k                                  # meat shields nonstop
        for p, k in reversed(by_price):
            if k not in shields and m[1 + k]:
                return 1 + k                                  # priciest affordable backliner
    if m[11] and s["money"] > 0.8 * s["maxMoney"]:
        return 11
    return 0
