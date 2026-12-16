"""Development-only selection. This module never opens a test result."""

from pathlib import Path

import numpy as np

from .collect import location, verify
from .design import FAMILIES, METHODS, ORIGINAL, RUNS, SPLITS, key
from .format import AREA, canonical, digest, load, save
from .worlds import bank


def select():
    entries = {}
    scores = np.empty((len(METHODS), RUNS, len(FAMILIES), 2))
    families, count = SPLITS["development"]
    for j, family in enumerate(families):
        target = bank("development", family, range(count))[4]
        for im, method in enumerate(METHODS):
            for i in range(RUNS):
                for ir, m in enumerate(FAMILIES):
                    tag = key(m, method, i)
                    dest = location("development", tag, family)
                    if str(dest) not in entries:
                        record = verify(dest)
                        with np.load(dest, allow_pickle=False) as raw:
                            pred = raw["actions"][0]
                        assert pred.shape == target.shape
                        curve = (pred == target).mean((0, 2))
                        entries[str(dest)] = {
                            "sha256": record["sha256"],
                            "area": float(curve @ AREA),
                        }
                    scores[im, i, ir, j] = entries[str(dest)]["area"]
    overall = scores.mean((1, 2, 3))
    winner = METHODS[1 + int(overall[1:].argmax())]
    old = ORIGINAL[1 + int(overall[1 : len(ORIGINAL)].argmax())]
    return {
        "winner": winner,
        "original": old,
        "macro": dict(zip(METHODS, overall.tolist())),
        "inputs": entries,
        "spec_sha": digest(Path("splits.json").read_bytes()),
    }


if __name__ == "__main__":
    result = select()
    output = Path("evidence/selection.json")
    if output.is_file() and canonical(load(output)) != canonical(result):
        raise ValueError("selection differs from existing lock")
    save(output, result)
    print(result["macro"], result["winner"])
