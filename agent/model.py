"""Policy/value network.

  lane map (2 sides x (3 + F) channels x 48 slices)
      -> 1D CNN: learns local battlefield patterns ("tanky black enemy 3 slices from my front line")
  stats (money, wallet, cannon, base HP, time)  -> small MLP
      -> combined "situation" vector g
  each lineup slot (that cat's stats/traits/abilities + price + cooldown) -> slot encoder
  slot logit = MLP([g, slot])   <- the same scorer for every slot, so it works for ANY lineup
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
        self.slot_score1 = nn.Linear(256 + 64, 128)
        self.slot_score2 = nn.Linear(128, 1)
        self.other = nn.Linear(256, 3)        # wait, wallet, cannon
        self.v1 = nn.Linear(256, 128)
        self.v2 = nn.Linear(128, 1)

    def trunk(self, lane, stats):
        x = Fn.relu(self.conv1(lane))
        x = Fn.relu(self.conv2(x))
        x = Fn.relu(self.conv3(x))
        x = Fn.relu(self.lane_fc(x.flatten(1)))
        s = Fn.relu(self.stats_fc(stats))
        return Fn.relu(self.mix(torch.cat([x, s], 1)))

    def forward(self, lane, stats, slots):
        g = self.trunk(lane, stats)                               # (B, 256)
        se = Fn.relu(self.slot_enc2(Fn.relu(self.slot_enc1(slots))))  # (B, 10, 64)
        gg = g.unsqueeze(1).expand(-1, slots.shape[1], -1)
        slot_logits = self.slot_score2(Fn.relu(self.slot_score1(torch.cat([gg, se], 2)))).squeeze(2)
        o = self.other(g)
        logits = torch.cat([o[:, :1], slot_logits, o[:, 1:]], 1)  # order: wait, slot0..9, wallet, cannon
        value = self.v2(Fn.relu(self.v1(g))).squeeze(1)
        return logits, value


def load_grown(net, sd):
    """Load a checkpoint into a net whose layers may have gained inputs since (e.g. new stats).
    Old weights are kept; weights for the new inputs start at zero, so behaviour is unchanged at first.
    Returns the names of the layers that grew."""
    own, grown = net.state_dict(), []
    sd = dict(sd)
    for k, w in sd.items():
        if k in own and own[k].shape != w.shape and w.dim() == 2 and own[k].shape[0] == w.shape[0] \
                and own[k].shape[1] > w.shape[1]:
            nw = torch.zeros_like(own[k]); nw[:, :w.shape[1]] = w; sd[k] = nw; grown.append(k)
    net.load_state_dict(sd)
    return grown
