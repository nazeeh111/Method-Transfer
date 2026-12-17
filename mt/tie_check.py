"""Post-analysis check of the top-two cutoff on scored-rule practice only.

Do not modify any primary policy, submission or receipt. On the actual
reference platform the default argsort selected the larger index in each
observed tie at second place. This diagnostic reverses that tie convention.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import procedure
from .collect import isolate, location, store, verify
from .design import FAMILIES, METHODS, RUNS, SPLITS, extra, key, program
from .diagnostics import finish, instrument
from .format import EYE, digest, load, pick, save
from .play import play
from .reader import Reader
from .stats import contrast
from .worlds import TEST, bank

BASE = Path("evidence/ties")
ORIGINAL = procedure.interpret
N = SPLITS["test"][1]


def low_first(op, y, pred):
    if op != "5":
        return ORIGINAL(op, y, pred)
    idx = np.argsort(-y, axis=-1, kind="stable")[..., :2]
    return EYE[idx].sum(axis=1) * 0.5


def eligible():
    for method in METHODS:
        for i in range(RUNS):
            code = program(method, i)
            if code[1] == "5":
                yield method, i, code


def count_cutoff(x):
    ordered = np.sort(x, axis=-1)
    return int((ordered[..., 1] == ordered[..., 2]).sum())


def sample(reader, method, i, code, env):
    m = reader.family
    tag = key(m, method, i)
    path = BASE / (tag + ".npz")
    if path.exists() and path.with_suffix(".json").exists():
        verify(path)
        return
    if code[1] != "5" or extra(m, method) != 0:
        raise ValueError(code)
    source = location("test", tag, "tree")
    hist = verify(source)
    pool, rule, _, exam = env[:4]
    with np.load(source, allow_pickle=False) as z:
        old = z["indices"][0]
        old_actions = z["actions"][0]
    picked = rule[np.arange(len(old))[:, None], np.arange(16)[None, :], old]
    default = np.sort(np.argsort(picked, axis=-1)[..., -2:], axis=-1)
    high = np.sort(np.argsort(picked, axis=-1, kind="stable")[..., -2:], axis=-1)
    low = np.sort(np.argsort(-picked, axis=-1, kind="stable")[..., :2], axis=-1)
    cutoff = count_cutoff(picked)
    assert np.array_equal(default, high)
    assert int((default != low).any(-1).sum()) == cutoff
    before = instrument(reader)
    with patch.object(procedure, "interpret", low_first):
        outcome = play(reader, code, exam, lambda j: pool[:, j], lambda j, ix: pick(rule[:, j], ix))
    assert procedure.interpret is ORIGINAL
    receipt = finish(
        reader,
        before,
        method=method,
        run=i,
        program=code,
        source_sha=hist["sha256"],
        factual_observations=old.size,
        cutoffs=cutoff,
        convention="lower index first",
        reference_numpy=np.__version__,
        queries_changed=int((old != outcome.indices).sum()),
        actions_changed=int((old_actions != outcome.actions).sum()),
        state_digest=digest(outcome.memory.tobytes()),
    )
    store(path, {"actions": outcome.actions, "indices": outcome.indices}, receipt)
    print(tag, "cutoffs", cutoff, "of", old.size, flush=True)


def summarize(curves):
    from .analyze import reference

    lock = load("evidence/selection.json")
    idx = TEST.index("tree")
    alt = curves.copy()
    checks = {}
    for family in TEST:
        ref = reference(family)
        checks[family] = count_cutoff(ref[1])
        if family != "tree" and checks[family]:
            raise ValueError("another family also requires an intervention")
    report = {"cutoffs_in_pools": checks, "affected": {}, "contrasts": {}}
    gold = reference("tree")[4]
    for method, i, code in eligible():
        arm = report["affected"].setdefault(
            method,
            {
                "runs": [],
                "cutoffs": 0,
                "observations": 0,
                "changed_probes": 0,
                "changed_actions": 0,
            },
        )
        arm["runs"].append(i)
        for j, m in enumerate(FAMILIES):
            tag = key(m, method, i)
            source = location("test", tag, "tree")
            path = BASE / (tag + ".npz")
            meta = verify(path)
            assert meta["program"] == code and meta["source_sha"] == verify(source)["sha256"]
            assert meta["predictions"] == len(gold) * 320
            with np.load(path, allow_pickle=False) as z, np.load(source, allow_pickle=False) as z0:
                assert z["actions"].shape == gold.shape
                probes = z0["indices"][0]
                u = reference("tree")[1][
                    np.arange(len(probes))[:, None], np.arange(16)[None, :], probes
                ]
                assert count_cutoff(u) == meta["cutoffs"]
                assert (z["actions"] != z0["actions"][0]).sum() == meta["actions_changed"]
                assert (z["indices"] != probes).sum() == meta["queries_changed"]
                y = (z["actions"] == gold).mean(-1).reshape(N, 4, 6)
            alt[METHODS.index(method), i, j, idx, :, :, 0, :] = y
            arm["cutoffs"] += meta["cutoffs"]
            arm["observations"] += probes.size
            arm["changed_probes"] += meta["queries_changed"]
            arm["changed_actions"] += meta["actions_changed"]
    # This check only evaluates area and final gain on informative trajectories.
    # No control statistics are taken from the untouched arm of the array.
    for method in dict.fromkeys([lock["winner"], "blind"]):
        contrasts = report["contrasts"][method] = {}
        for label, sel in [
            ("full", list(range(len(TEST)))),
            ("tree", [idx]),
            ("unseen", [j for j, n in enumerate(TEST) if n != "sectors"]),
        ]:
            d = curves[0] - curves[METHODS.index(method)]
            a = alt[0] - alt[METHODS.index(method)]
            contrasts[label] = {}
            for name, values in (("published", d), ("reversed", a), ("change", a - d)):
                stat = contrast(values[:, :, sel])
                contrasts[label][name] = {k: stat[k] for k in ("area", "gain")}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", nargs="+", choices=FAMILIES, default=FAMILIES)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.score:
        from .analyze import load_curves
        from .lock import select

        assert select() == load("evidence/selection.json")
        save("results/ties.json", summarize(load_curves()))
        return
    isolate()
    data = bank("test", "tree", range(N))
    for m in args.model:
        reader = Reader(m)
        for method, i, c in eligible():
            sample(reader, method, i, c, data)


if __name__ == "__main__":
    main()
