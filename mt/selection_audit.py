"""Reselect using development only, propagating that choice to paired test draws."""

import numpy as np

from .collect import location
from .design import FAMILIES, METHODS, RUNS, SPLITS, key
from .format import AREA, load, save
from .stats import ENDPOINTS, SEED, endpoints, weights
from .worlds import bank


def reselected(choices, wd, curves):
    """Shared discovery weights, but independent test and development blocks."""
    if len(choices) != len(wd) or curves.shape[1] != wd.shape[1]:
        raise ValueError("incompatible discovery weights")
    n = curves.shape[4]
    # Axis order: method, discovery, reader, task family, block, rotation,
    # practice condition, exam. Preserve all within-block dependence.
    summary = endpoints(curves.mean((2, 3, 5)))
    effects = summary[0] - summary[1:]
    if choices.min() < 0 or choices.max() >= len(effects):
        raise ValueError("unknown development winner")
    wb = np.random.default_rng(SEED + 1).multinomial(n, np.full(n, 1 / n), size=len(wd)) / n
    evaluated = np.empty((len(wd), len(ENDPOINTS)))
    for j, effect in enumerate(effects):
        use = choices == j
        if not use.any():
            continue
        for k in range(len(ENDPOINTS)):
            evaluated[use, k] = ((wd[use] @ effect[..., k]) * wb[use]).sum(1)
    return {
        metric: {
            "bootstrap_mean": float(x.mean()),
            "low": float(np.quantile(x, 0.025)),
            "high": float(np.quantile(x, 0.975)),
            "fraction_positive": float((x > 0).mean()),
        }
        for metric, x in zip(ENDPOINTS, evaluated.T, strict=True)
    }


def stability(curves=None):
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
    choices = scores.argmax(0)
    counts = np.bincount(choices, minlength=len(values))
    result = {
        "reference": winner,
        "counts": dict(zip(METHODS[1:], counts.tolist(), strict=True)),
        "draws": int(counts.sum()),
    }
    if curves is not None:
        result["reselected"] = reselected(choices, wd, curves)
        keep = [j for j, name in enumerate(SPLITS["test"][0]) if name != "sectors"]
        result["unseen_reselected"] = reselected(choices, wd, curves[:, :, :, keep])
    return result


if __name__ == "__main__":
    from .analyze import load_curves
    from .lock import select

    assert select() == load("evidence/selection.json")
    save("results/selection_stability.json", stability(load_curves()))
