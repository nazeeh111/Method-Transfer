"""Selection uncertainty on the original, disjoint development set only."""

import numpy as np

from .collect import location
from .design import FAMILIES, METHODS, RUNS, SPLITS, key
from .format import AREA, load, save
from .stats import weights
from .worlds import bank


def stability():
    winner = load("evidence/selection.json")["winner"]
    dev, n = SPLITS["development"]
    values = np.empty((len(METHODS) - 1, RUNS, len(FAMILIES), len(dev), n))
    for f, name in enumerate(dev):
        target = bank("development", name, range(n))[4]
        for j, method in enumerate(METHODS[1:]):
            for i in range(RUNS):
                for k, model in enumerate(FAMILIES):
                    with np.load(
                        location("development", key(model, method, i), name), allow_pickle=False
                    ) as z:
                        x = (z["actions"][0] == target).mean(-1) @ AREA
                        values[j, i, k, f] = x.reshape(n, 4).mean(-1)
    values = values.mean((2, 3))
    assert METHODS[1 + values.mean((1, 2)).argmax()] == winner
    wd, wb = weights(RUNS, n)
    scores = np.stack([((wd @ x) * wb).sum(-1) for x in values])
    counts = np.bincount(scores.argmax(0), minlength=len(values))
    return {
        "reference": winner,
        "counts": dict(zip(METHODS[1:], counts.tolist(), strict=True)),
        "draws": int(counts.sum()),
    }


if __name__ == "__main__":
    save("results/selection_stability.json", stability())
