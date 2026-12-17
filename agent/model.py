"""Policy/value network.

  lane map (2 sides x (3 + F) channels x 48 slices)
      -> 1D CNN: learns local battlefield patterns ("tanky black enemy 3 slices from my front line")
  stats (money, wallet, cannon, base HP, time)  -> small MLP
      -> combined "situation" vector g
  each lineup slot (that cat's stats/traits/abilities + price + cooldown) -> slot encoder
  slot attention: each slot's cat "looks" along the battlefield (cross-attention over the 48 CNN columns),
      so the decision to deploy, say, an expensive long-range backliner can focus on whether there is
      enough meat shield between it and the enemy front.
  slot logit = MLP([g, slot, what it attended to])   <- the same scorer for every slot, so it works for ANY lineup
  wait / wallet / cannon logits and the value estimate come from g.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as Fn

WIDTH = int(os.environ.get("BC_WIDTH", "2"))   # BC_WIDTH=1 for the small net; network width multiplier (k4f chose a bigger network on Dec 7 2026 after the SoL plateau)


class BattleNet(nn.Module):
    def __init__(self, lane_ch, bins, n_stats, slot_dim, width=WIDTH):
        super().__init__()
        w = width                                  # 1 = the original size; 2 = twice as wide (Dec 2026)
        self.conv1 = nn.Conv1d(lane_ch, 64 * w, 5, padding=2)
        self.conv2 = nn.Conv1d(64 * w, 64 * w, 5, padding=2)
        self.conv3 = nn.Conv1d(64 * w, 32 * w, 3, padding=1)
        self.lane_fc = nn.Linear(32 * w * bins, 192 * w)
        self.stats_fc = nn.Linear(n_stats, 64 * w)
        self.mix = nn.Linear(192 * w + 64 * w, 256 * w)
        self.slot_enc1 = nn.Linear(slot_dim, 64 * w)
        self.slot_enc2 = nn.Linear(64 * w, 64 * w)
        # attention: query from the slot's cat, keys/values from each battlefield column (CNN features + position)
        self.att_q = nn.Linear(64 * w, 32 * w)
        self.att_k = nn.Linear(32 * w, 32 * w)
        self.att_v = nn.Linear(32 * w, 32 * w)
        self.att_pos = nn.Parameter(torch.randn(bins, 32 * w) * 0.1)
        self.slot_score1 = nn.Linear(256 * w + 64 * w + 32 * w, 128 * w)
        self.slot_score2 = nn.Linear(128 * w, 1)
        self.other = nn.Linear(256 * w, 3)        # wait, wallet, cannon
        self.v1 = nn.Linear(256 * w, 128 * w)
        self.v2 = nn.Linear(128 * w, 1)

    def trunk(self, lane, stats):
        c = Fn.relu(self.conv1(lane))
        c = Fn.relu(self.conv2(c))
        c = Fn.relu(self.conv3(c))                                # (B, 32, bins) battlefield columns
        x = Fn.relu(self.lane_fc(c.flatten(1)))
        s = Fn.relu(self.stats_fc(stats))
        return Fn.relu(self.mix(torch.cat([x, s], 1))), c

    def attend(self, se, cols):
        """Each slot (query) attends over battlefield columns; returns what it saw and where it looked."""
        cols = cols.transpose(1, 2) + self.att_pos                # (B, bins, 32)
        q, k, v = self.att_q(se), self.att_k(cols), self.att_v(cols)
        w = torch.softmax(q @ k.transpose(1, 2) / 32 ** 0.5, dim=2)   # (B, 10, bins)
        return w @ v, w

    def forward(self, lane, stats, slots, return_attention=False):
        g, cols = self.trunk(lane, stats)                         # (B, 256), (B, 32, bins)
        se = Fn.relu(self.slot_enc2(Fn.relu(self.slot_enc1(slots))))  # (B, 10, 64)
        att, w = self.attend(se, cols)                            # (B, 10, 32)
        gg = g.unsqueeze(1).expand(-1, slots.shape[1], -1)
        slot_logits = self.slot_score2(Fn.relu(self.slot_score1(torch.cat([gg, se, att], 2)))).squeeze(2)
        o = self.other(g)
        logits = torch.cat([o[:, :1], slot_logits, o[:, 1:]], 1)  # order: wait, slot0..9, wallet, cannon
        value = self.v2(Fn.relu(self.v1(g))).squeeze(1)
        if return_attention:
            return logits, value, w
        return logits, value


def _blocks(old, new, parts):
    """Map old input indices into a concatenated input whose parts each got wider: parts = [(old, new), ...]."""
    idx, o, n = [], 0, 0
    for po, pn in parts:
        idx += list(range(n, n + po)); o += po; n += pn
    return idx


def load_grown(net, sd):
    """Load a checkpoint into a net that may be bigger than the one that saved it:
    - layers that gained inputs (new stats/features): old weights kept, new input weights zero;
    - a wider net (WIDTH): the old units sit in the first slots; the new units get their usual random input
      weights but ZERO weight into the next layer (and zero attention-query weight), so the wider net computes
      exactly what the old one did at first, and the new units then learn whatever helps.
    Brand-new layers start from their fresh random init. Returns the names of the layers that grew or were added."""
    own, grown = net.state_dict(), []
    sd = dict(sd)
    orig = dict(sd)                                               # shapes as saved (sd gets replaced as we go)
    bins = net.att_pos.shape[0]
    # which input columns of each layer hold the OLD inputs (concatenated inputs widen part by part)
    def old_cols(k, w_old, w_new):
        if k == "mix.weight":
            a = orig["lane_fc.weight"].shape[0]; b = orig["stats_fc.weight"].shape[0]
            return _blocks(w_old, w_new, [(a, net.lane_fc.out_features), (b, net.stats_fc.out_features)])
        if k == "slot_score1.weight":
            g = orig["mix.weight"].shape[0]; e = orig["slot_enc2.weight"].shape[0]; v = orig["att_v.weight"].shape[0]
            return _blocks(w_old, w_new, [(g, net.mix.out_features), (e, net.slot_enc2.out_features),
                                          (v, net.att_v.out_features)])
        if k == "lane_fc.weight" and orig["conv3.weight"].shape[0] != net.conv3.out_channels:
            return list(range(orig["conv3.weight"].shape[0] * bins))     # channel-major flatten: old channels first
        return list(range(w_old))
    for k, w in list(sd.items()):
        if k not in own or own[k].shape == w.shape:
            continue
        nw = own[k].clone()
        if k == "att_pos":
            nw[:, :w.shape[1]] = w
        elif w.dim() == 1:                                        # bias: old units first, new units keep init
            nw[:w.shape[0]] = w
            if k == "att_q.bias":
                nw[w.shape[0]:] = 0
        else:
            r = w.shape[0]
            cols = old_cols(k, w.shape[1], nw.shape[1])
            fresh = nw[r:].clone()
            nw.zero_()
            nw[r:] = fresh                                         # new units: random input weights
            if k == "att_q.weight":
                nw[r:] = 0                                         # ...except queries: keep attention unchanged
            if w.dim() == 2:
                nw[:r, cols] = w
            else:                                                  # conv (out, in, kernel)
                nw[:r, :w.shape[1]] = w
        sd[k] = nw; grown.append(k)
    missing, _ = net.load_state_dict(sd, strict=False)
    return grown + list(missing)
