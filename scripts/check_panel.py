"""NumPy-only audit of reported learning curves, comparisons and selection.

Invoke as python -m scripts.check_panel after publication. This reads the
world generator and recorded decisions. It does not import the learner, the
donor, the main analysis or the plotting software.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np

from mt.worlds import rule, start

BUDGETS = np.array([0, 1, 2, 4, 8, 16])
TOLERANCE = 2e-12


def read(path):
    return json.loads(Path(path).read_bytes())


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOLERANCE)


def integration(scores):
    return np.trapezoid(scores, BUDGETS, axis=-1) / BUDGETS[-1]


def paired_interval(values):
    """Direct product multinomial resampling, drawing whole rows and columns."""
    rows, blocks = values.shape
    g = np.random.default_rng(81023)
    r = g.multinomial(rows, np.full(rows, 1 / rows), size=10000)
    b = g.multinomial(blocks, np.full(blocks, 1 / blocks), size=10000)
    # Work in counts until the final step, different from the main estimator.
    sample = np.einsum("ij,ki,kj->k", values, r, b, optimize=True) / (rows * blocks)
    return np.array([values.mean(), *np.percentile(sample, [2.5, 97.5])])


@cache
def labels(split, family, size):
    out = []
    for i in range(size):
        public, scored, _, _ = start(split, family, i)
        y = rule(family, scored, public.exam)
        out.extend(np.roll(y, rotation, axis=-1).argmax(-1) for rotation in range(4))
    return np.stack(out)


@cache
def curve(split, family, size, name, root="evidence/rollouts"):
    path = Path(root, split, name, family + ".npz")
    blob = read(path.with_suffix(".json"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != blob["sha256"]:
        raise RuntimeError("action archive changed")
    with np.load(path, allow_pickle=False) as ar:
        pred = ar["actions"]
    if pred.shape != (1 if split == "development" else 2, size * 4, 6, 32):
        raise ValueError("incomplete panel")
    successes = pred == labels(split, family, size)
    scores = successes.reshape(len(pred), size, 4, 6, 32).sum((2, 4)) / 128
    check(scores[0, :, 0], 0.25)
    if len(pred) == 2:
        check(scores[1], 0.25)
    return np.moveaxis(scores, 0, 1)


def panel(spec, split, methods):
    tasks, size = spec["splits"][split]
    nr = spec["runs"]
    models = spec["models"]
    out = np.empty(
        (len(methods), nr, len(models), len(tasks), size, 1 if split == "development" else 2, 6)
    )
    for j, method in enumerate(methods):
        for i in range(nr):
            if method == "raw":
                code = "1111"
            elif method == "idea":
                code = "idea"
            else:
                code = read(f"evidence/procedures/{i:02}-{method}.json")
            for k, reader in enumerate(models):
                e = spec["extras"][reader].get(method, 0)
                for t, family in enumerate(tasks):
                    out[j, i, k, t] = curve(split, family, size, f"{reader}-{code}-{e}")
    return out


def verify(curves, methods, file, restricted=False):
    report = read(file)
    # Preserve paired discoveries and blocks when marginalizing both task
    # families and readers. The control subtraction precedes integration.
    reduced = curves.mean(axis=(2, 3))
    positive, negative = reduced[..., 0, :], reduced[..., 1, :]
    area = integration(positive)
    gain = positive[..., -1] - positive[..., 0]
    benefit = integration(positive - negative)
    for i, name in enumerate(methods):
        info = report["methods"][name]["summary" if restricted else "uncertainty"]
        check(positive[i].mean((0, 1)), [k["mean"] for k in info["checkpoints"]])
        for key, data in [("area", area), ("gain", gain), ("benefit", benefit)]:
            check(data[i].mean(), info[key]["mean"])
            if i:
                want = report["comparisons"][name]["main"][key]
                check(
                    paired_interval(data[0] - data[i]), [want[t] for t in ("mean", "low", "high")]
                )
    print("Matched all curves and 15 paired intervals in", file)


def main():
    selection = read("evidence/selection.json")
    spec = read("splits.json")
    methods = [*spec["methods"], "meta4"]
    dev = panel(spec, "development", methods)
    score = integration(dev).mean((1, 2, 3, 4, 5))
    check(score, [selection["macro"][s] for s in methods])
    for name, subset in (("original", score[1:-1]), ("winner", score[1:])):
        if methods[1 + np.argmax(subset)] != selection[name]:
            raise ValueError("development selection mismatch")
    print("Matched development lock", selection["winner"])
    test = panel(spec, "test", methods)
    verify(test, methods, "results/primary.json")
    keep = [j for j, family in enumerate(spec["splits"]["test"][0]) if family != "sectors"]
    verify(test[:, :, :, keep], methods, "results/unseen.json", restricted=True)


if __name__ == "__main__":
    main()
