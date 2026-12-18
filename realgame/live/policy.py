"""Load a trained checkpoint and pick actions, exactly as agent/evaluate.py does."""
import numpy as np
import torch

from . import AGENT  # noqa: F401  (puts agent/ on the path)
from bcenv import BINS, LANE_EXTRA, N_STATS, SLOT_EXTRA
from model import BattleNet, load_grown


class Policy:
    def __init__(self, ckpt, n_features):
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["net"]
        width = sd["conv1.weight"].shape[0] // 64          # small net = 1, wide net = 2
        F = n_features
        self.net = BattleNet(2 * (F + 3) + LANE_EXTRA, BINS, N_STATS, F + SLOT_EXTRA, width=width)
        load_grown(self.net, sd)
        self.net.eval()
        self.width = width

    @torch.no_grad()
    def act(self, obs, mask, greedy=True, rng=None):
        """obs: the agent's observation dict for ONE battle; mask: which of the 13 actions are allowed.
        Returns (action, probabilities)."""
        t = [torch.as_tensor(obs[k][None]) for k in ("lane", "stats", "slots")]
        logits, _ = self.net(*t)
        logits = logits[0].masked_fill(~torch.as_tensor(mask), -1e9)
        p = torch.softmax(logits, 0).numpy()
        if greedy:
            return int(p.argmax()), p
        rng = rng or np.random.default_rng()
        return int(rng.choice(len(p), p=p / p.sum())), p


# action ids (same as training): 0 wait, 1-10 deploy slot 0-9, 11 worker cat (wallet), 12 cannon
def action_name(a):
    return "wait" if a == 0 else f"slot{a - 1}" if a <= 10 else "wallet" if a == 11 else "cannon"
