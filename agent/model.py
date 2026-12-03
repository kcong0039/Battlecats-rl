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
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class BattleNet(nn.Module):
    def __init__(self, lane_ch, bins, n_stats, slot_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(lane_ch, 64, 5, padding=2)
        self.conv2 = nn.Conv1d(64, 64, 5, padding=2)
        self.conv3 = nn.Conv1d(64, 32, 3, padding=1)
        self.lane_fc = nn.Linear(32 * bins, 192)
        self.stats_fc = nn.Linear(n_stats, 64)
        self.mix = nn.Linear(192 + 64, 256)
        self.slot_enc1 = nn.Linear(slot_dim, 64)
        self.slot_enc2 = nn.Linear(64, 64)
        # attention: query from the slot's cat, keys/values from each battlefield column (CNN features + position)
        self.att_q = nn.Linear(64, 32)
        self.att_k = nn.Linear(32, 32)
        self.att_v = nn.Linear(32, 32)
        self.att_pos = nn.Parameter(torch.randn(bins, 32) * 0.1)
        self.slot_score1 = nn.Linear(256 + 64 + 32, 128)
        self.slot_score2 = nn.Linear(128, 1)
        self.other = nn.Linear(256, 3)        # wait, wallet, cannon
        self.v1 = nn.Linear(256, 128)
        self.v2 = nn.Linear(128, 1)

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


def load_grown(net, sd):
    """Load a checkpoint into a net whose layers may have gained inputs since (e.g. new stats).
    Old weights are kept; weights for the new inputs start at zero, so behaviour is unchanged at first.
    Brand-new layers (e.g. the slot attention) start from their fresh random init.
    Returns the names of the layers that grew or were added."""
    own, grown = net.state_dict(), []
    sd = dict(sd)
    for k, w in sd.items():
        if k in own and own[k].shape != w.shape and w.dim() == 2 and own[k].shape[0] == w.shape[0] \
                and own[k].shape[1] > w.shape[1]:
            nw = torch.zeros_like(own[k]); nw[:, :w.shape[1]] = w; sd[k] = nw; grown.append(k)
    missing, _ = net.load_state_dict(sd, strict=False)
    return grown + list(missing)
