"""Two independently pretrained readers. Only frozen inference below load_reader."""

import numpy as np
import torch as t
from torch import nn

from .format import ACT, DIM, SLOTS

FAMILIES = ("attention", "gru")
INPUT = 4 * DIM + 3 + ACT + 1


def featurize(rows, q):
    x, y = rows[..., :DIM], rows[..., DIM:]
    ok = y.sum(-1) > 0
    q = q[:, None, :].expand_as(x)
    d = x - q
    scalars = t.stack(((x * q).mean(-1), d.square().mean(-1), d.abs().mean(-1)), -1)
    return t.cat((x, q, x * q, d.abs(), scalars, y, ok[..., None].to(x.dtype)), -1), ok


class Attention(nn.Module):
    """Permutation-invariant, query-conditioned multihead matching network."""

    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(INPUT, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 4),
        )
        self.read = nn.Sequential(nn.Linear(4 * ACT, 32), nn.SiLU(), nn.Linear(32, ACT))

    def forward(self, rows, q):
        z, ok = featurize(rows, q)
        weights = self.pair(z).masked_fill(~ok[..., None], -1e4).softmax(1)
        v = weights.transpose(1, 2) @ rows[..., DIM:]
        return self.read(v.flatten(1))


class Recurrent(nn.Module):
    """Sequential gated state rebuilt within each forward, never saved."""

    def __init__(self):
        super().__init__()
        self.core = nn.GRU(INPUT, 64, batch_first=True)
        self.read = nn.Linear(64, ACT)

    def forward(self, rows, q):
        z, _ = featurize(rows, q)
        _, h = self.core(z)
        return self.read(h[0])


def make(family):
    return {"attention": Attention, "gru": Recurrent}[family]()


def load_reader(family, root="weights"):
    net = make(family)
    with np.load(f"{root}/{family}.npz", allow_pickle=False) as z:
        net.load_state_dict({k: t.tensor(z[k]) for k in z.files}, strict=True)
    net.requires_grad_(False)
    net.eval()
    return net


def macs(family):
    # One multiply-accumulate for each product in a dense dot product.
    if family == "attention":
        return SLOTS * (INPUT * 96 + 2 * 96 * 96 + 96 * 4) + 4 * SLOTS * ACT + 16 * 32 + 32 * ACT
    if family == "gru":
        return SLOTS * (INPUT + 64) * 64 * 3 + 64 * ACT
    raise ValueError(family)
