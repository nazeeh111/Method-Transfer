"""Supplemental fixed-budget test. Each hypothetical deployment has just one exam.

The primary allocation pays for six exams jointly. Here the search-free
baselines can spend the same savings on one chosen exam. Only that exam's
questions are scored in the hypothetical deployment. The analysis keeps
the original comparator and uses the eight-block paired diagnostic panel.
"""

import argparse
from pathlib import Path

import numpy as np

from .budget import DEV, LIMIT, QUERIES, REUSE
from .collect import isolate, location, store, verify
from .design import FAMILIES, RETENTION_BLOCKS, extra, key, program
from .diagnostics import captured, finish, instrument, validate_history
from .format import ACT, AREA, BUDGETS, CASES, POOL, F, load, save
from .net import macs
from .procedure import empty, write
from .reader import Reader
from .stats import uncertainty
from .worlds import TEST, bank

FIXED = ("raw", "idea")
ROOT = Path("evidence/terminal")


def dose(model, method):
    full, tail = divmod(extra(model, method), CASES)
    return 1 + full, tail


def fixed_price(model, method, row, k):
    """Keep all development work. Drop other test exams and later probes."""
    if k not in BUDGETS:
        raise ValueError("unknown practice budget")
    unit = macs(model)
    passes, tail = dose(model, method)
    d = row["discovery"]
    v = row["development"]
    assert row["extra"] == extra(model, method)
    queries = POOL * k + CASES * passes + tail
    total = d + v + REUSE * queries * unit
    cap = LIMIT + DEV * QUERIES * unit + REUSE * (POOL * k + CASES) * unit
    assert cap - total == row["remainder"] and 0 <= (cap - total) / cap < 0.001
    return {"total": total, "cap": cap, "readout": CASES * passes + tail, "queries": queries}


def destination(m, method, f):
    return ROOT / m / method / (f + ".npz")


def predict(reader, method, f):
    if method not in FIXED:
        raise ValueError("only memory writes independent of the prediction support this replay")
    m = reader.family
    target = destination(m, method, f)
    if target.exists() and target.with_suffix(".json").exists():
        verify(target)
        return
    code = program(method, 0)
    obs, ix, _, base, checksum = captured(m, method, 0, f)
    data = bank("test", f, range(RETENTION_BLOCKS))
    validate_history(data, ix, obs)
    before = instrument(reader)
    state = empty(len(base))
    dummy = np.full((len(base), ACT), 0.25, dtype=F)
    count, tail = dose(m, method)
    actions = []
    for t in range(17):
        if t in BUDGETS:
            x = data[3][:, len(actions)]
            pred = reader(code, state, x, count, tail)
            actions.append(pred.argmax(-1).astype(np.uint8))
        if t < 16:
            state = write(code, state, obs.inputs[:, t], obs.utilities[:, t], dummy)
    assert np.array_equal(state, base)
    entry = finish(
        reader,
        before,
        source_sha=checksum,
        method=method,
        family=f,
        program=code,
        full_passes=count,
        partial_queries=tail,
        blocks=RETENTION_BLOCKS,
    )
    assert entry["predictions"] == len(base) * len(BUDGETS) * (CASES + extra(m, method))
    store(target, {"actions": np.stack(actions, 1)}, entry)
    print("fixed exam", target, entry["predictions"], flush=True)


def prices():
    book = load("evidence/meter.json")
    rows = {}
    for name, rec in book.items():
        method = name.split("-", 1)[1]
        lens = []
        for k in BUDGETS:
            data = [fixed_price(m, method, rec["ledgers"][m], k) for m in FAMILIES]
            total = sum(u["total"] for u in data) // 2
            cap = sum(u["cap"] for u in data) // 2
            lens.append({"probes": k, "cap": cap, "total": total, "gap": 1 - total / cap})
        rows[name] = lens
    return rows


def analyze(curves):
    from .analyze import reference

    n = RETENTION_BLOCKS
    # input [search,reader,family,block,rotation,arm,checkpoint]
    transfer = curves[:, :, :, :n, :, 0, :]
    report = {"prices": prices(), "blocks": n, "budgets": list(BUDGETS)}
    for method in FIXED:
        scores = np.empty((len(FAMILIES), len(TEST), n, 4, len(BUDGETS)))
        for i, m in enumerate(FAMILIES):
            for j, f in enumerate(TEST):
                path = destination(m, method, f)
                rec = verify(path)
                ref = verify(location("test", key(m, method, 0), f))
                assert rec["source_sha"] == ref["sha256"] and rec["program"] == program(method, 0)
                assert (rec["full_passes"], rec["partial_queries"]) == dose(m, method)
                assert rec["model"] == m and rec["family"] == f and rec["method"] == method
                assert rec["macs"] == macs(m) * len(BUDGETS) * n * 4 * (CASES + extra(m, method))
                with np.load(path, allow_pickle=False) as z:
                    gold = reference(f)[4][: n * 4]
                    assert z["actions"].shape == gold.shape
                    scores[i, j] = (z["actions"] == gold).mean(-1).reshape(n, 4, len(BUDGETS))
        assert np.all(scores[..., 0].mean(-1) == 0.25)
        delta = (transfer - scores[None]).mean((1, 2, 4))
        report[method] = {
            "baseline_accuracy": scores.mean((0, 1, 2, 3)).tolist(),
            "delta_by_budget": uncertainty(delta),
            "integrated_delta": uncertainty(delta @ AREA)[0],
            "gain_delta": uncertainty(delta[..., -1] - delta[..., 0])[0],
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="store_true")
    p.add_argument("--model", choices=FAMILIES, nargs="+", default=FAMILIES)
    a = p.parse_args()
    if a.score:
        from .analyze import load_curves
        from .lock import select

        assert select() == load("evidence/selection.json")
        save("results/terminal.json", analyze(load_curves()[0]))
        return
    isolate()
    for m in a.model:
        reader = Reader(m)
        for method in FIXED:
            for f in TEST:
                predict(reader, method, f)


if __name__ == "__main__":
    main()
