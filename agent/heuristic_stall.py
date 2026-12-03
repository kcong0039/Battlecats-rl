"""Scripted 'stall' player (k4f's Moon 3 plan): don't spam; hold the line with a few meat shields,
pick off early peons with mid-cost cats, max the worker and bank money, then drop the expensive cats.

Roles come from price, so it works for any lineup:
  shields = the 2 cheapest cats, pickers = 250-999c, heavies = 1000c+.
"""
SHIELD_TARGET = 4         # meat shields we try to keep alive on the field
PICKER_TARGET = 2


def counts(s):
    c = {}
    for d, key, *_ in s["ents"]:
        if d != 1:
            c[key] = c.get(key, 0) + 1
    return c


def act(ep, shield_target=SHIELD_TARGET, picker_target=PICKER_TARGET, heavy_worker=6):
    s, m = ep.s, ep.mask()
    enemies = [e for e in s["ents"] if e[0] == 1]
    on = counts(s)
    slots = [(p, k, key) for k, (p, c, _, key) in enumerate(s["slots"]) if p >= 0]
    by_price = sorted(slots)
    shields = by_price[:2]
    pickers = [x for x in by_price[2:] if 250 <= x[0] < 1000]
    heavies = [x for x in by_price[2:] if x[0] >= 1000]
    if m[12] and enemies:
        return 12
    if enemies:
        n_sh = sum(on.get(key, 0) for _, _, key in shields)
        if n_sh < shield_target:
            for p, k, key in shields:
                if m[1 + k]:
                    return 1 + k
        n_pk = sum(on.get(key, 0) for _, _, key in pickers)
        if n_pk < picker_target:
            for p, k, key in sorted(pickers, key=lambda x: -x[0]):
                if m[1 + k]:
                    return 1 + k
    if m[11] and s["workLv"] < 8:
        return 11                                         # bank into the worker while the wall holds
    if enemies and (s["workLv"] >= heavy_worker or s["money"] >= 0.9 * s["maxMoney"]):
        for p, k, key in sorted(heavies, key=lambda x: -x[0]):
            if m[1 + k]:
                return 1 + k
    return 0
