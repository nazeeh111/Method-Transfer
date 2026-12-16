"""Pure frozen batched readout, with reproducible test-time augmentations."""

import numpy as np
import torch as t

from .format import ACT, DIM, F, rng
from .net import load_reader, macs
from .procedure import view


class Reader:
    def __init__(self, family, root="weights"):
        self.net = load_reader(family, root)
        self.family = family
        self.cost = macs(family)
        self.calls = 0
        self.transforms = {}

    def transform(self, j):
        # Transform choice is fixed by pass number, never by episode, label, or method.
        if j not in self.transforms:
            g = rng("transform-v1", j)
            a = g.permutation(ACT)
            self.transforms[j] = (
                g.permutation(DIM),
                g.choice([-1.0, 1.0], DIM).astype(F),
                a,
                np.argsort(a),
            )
        return self.transforms[j]

    @t.inference_mode()
    def __call__(self, code, mem, x, passes=1, bonus=0):
        # Every execution consumes exactly eight slots, including empty slots.
        # An optional partial pass applies to the first bonus queries in each row.
        z = view(code, mem, x)
        b, n = x.shape[:2]
        scores = np.zeros((b, n, ACT), np.float64)
        for j in range(passes + int(bonus > 0)):
            k = n if j < passes else bonus
            rows = z[:, :k]
            q = x[:, :k]
            if j:
                feat, sign, a, inv = self.transform(j)
                rows = np.concatenate((rows[..., feat] * sign, rows[..., DIM + a]), -1)
                q = q[..., feat] * sign
            rows = t.from_numpy(np.ascontiguousarray(rows.reshape(b * k, 8, 12)))
            q = t.from_numpy(np.ascontiguousarray(q.reshape(b * k, DIM)))
            out = self.net(rows, q).softmax(-1).numpy().reshape(b, k, ACT)
            scores[:, :k] += out[..., inv] if j else out
            self.calls += b * k
        scores /= passes
        if bonus:
            scores[:, :bonus] *= passes / (passes + 1)
        return scores.astype(F)
