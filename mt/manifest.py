"""Materialize task assignments and input digests without any learned policy."""

import argparse
from pathlib import Path

import numpy as np

from .design import SPLITS
from .format import canonical, digest, rng, seed
from .worlds import DEV, TEST, rule, start


def identity(x):
    return digest(x.astype("<f4").tobytes())


def assemble():
    data = []
    by_split = {}
    for split, (families, n) in SPLITS.items():
        seen = set()
        support = DEV if split == "development" else TEST
        for b in range(n):
            common = set()
            control = support[int(rng("independent family", split, b).integers(len(support)))]
            for fam in families:
                public, s, c, alloc = start(split, fam, b)
                x = np.concatenate(
                    [a.reshape(-1, 8) for a in (public.pool, public.exam, public.retest)]
                )
                assert x.shape == (352, 8) and len(np.unique(x, axis=0)) == 352
                y = rule(fam, s, x)
                other = rule(control, c, x)
                assert np.min(np.sort(y, axis=1)[:, -1] - np.sort(y, axis=1)[:, -2]) > 0
                common.add((identity(x), identity(other)))
                data.append(
                    {
                        "split": split,
                        "family": fam,
                        "block": b,
                        "score_seed": seed("rule", fam, s),
                        "independent_family": control,
                        "independent_seed": seed("rule", control, c),
                        "scene_seed": seed("inputs", ("scene", split, b)),
                        "pool_sha": identity(public.pool),
                        "exam_sha": identity(public.exam),
                        "retest_sha": identity(public.retest),
                        "scores_sha": identity(y),
                        "control_sha": identity(other),
                        "informative_copy_by_rotation": alloc.tolist(),
                    }
                )
            assert len(common) == 1
            new = {z.tobytes() for z in x}
            assert seen.isdisjoint(new)
            seen.update(new)
        by_split[split] = seen
    assert by_split["development"].isdisjoint(by_split["test"])
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    path = Path("evidence/worlds.jsonl")
    doc = b"".join(canonical(row) + b"\n" for row in assemble())
    if a.verify or path.exists():
        if path.read_bytes() != doc:
            raise ValueError("generated worlds differ from inventory")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(doc)
    print("matched blocks across splits", len(doc.splitlines()), digest(doc))


if __name__ == "__main__":
    main()
