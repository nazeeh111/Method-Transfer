"""Play the separately specified, exploratory donor-feedback control.

The recipient path reads the four-digit export only. Identical programmes
with identical prices re-use the primary cache. Always charge a new full
deployment. Selection and native evaluation are unchanged.
"""

import argparse
from pathlib import Path

import numpy as np

from .budget import DEV, QUERIES, REUSE, charge
from .collect import isolate, location, produce, store, verify
from .design import FAMILIES, METHODS, RUNS, SPLITS, program
from .format import AREA, canonical, digest, load, save
from .net import macs
from .reader import Reader
from .replay import mixed_meter
from .stats import contrast
from .worlds import TEST

BASE = Path("evidence/reference_feedback")
TRACES = BASE / "rollouts"
PRIOR = Path("evidence/rollouts")


def export(i):
    return program("transfer", i, BASE / "procedures")


def tag(m, code):
    return f"{m}-{code}-0"


def find(split, m, code, f):
    label = tag(m, code)
    main = location(split, label, f, PRIOR)
    if main.is_file() and main.with_suffix(".json").is_file():
        return main, PRIOR
    return location(split, label, f, TRACES), TRACES


def receipt(path, split, m, code, f, n):
    r = verify(path)
    tasks = n * 4 * (2 if split == "test" else 1)
    if (r["model"], r["program"], r["extra"], r["family"], r["split"], r["blocks"], r["tasks"]) != (
        m,
        code,
        0,
        f,
        split,
        n,
        tasks,
    ):
        raise ValueError("supplemental comparison identity mismatch")
    if r["weights_sha"] != digest(Path("weights", m + ".npz").read_bytes()):
        raise ValueError("reader mismatch")
    if (
        r["macs"] != macs(m) * QUERIES * tasks
        or r["predictions"] != QUERIES * tasks
        or r["api_usd"] != 0
    ):
        raise ValueError("meter mismatch")
    return r


def collect(reader, code):
    m = reader.family
    for split, (families, n) in SPLITS.items():
        for f in families:
            dest, root = find(split, m, code, f)
            if not (dest.exists() and dest.with_suffix(".json").exists()):
                assert root == TRACES
                arrays, r = produce(reader, code, 0, split, f, range(n))
                store(dest, arrays, r)
                print("supplementary", dest, r["predictions"], flush=True)
            receipt(dest, split, m, code, f, n)


def summarize(curves):
    from .analyze import scored
    from .lock import select
    from .worlds import bank

    selection = load("evidence/selection.json")
    assert canonical(select()) == canonical(selection)
    book = load("evidence/meter.json")
    search = load(BASE / "reproduced.json")
    assert len(search) == RUNS
    test = np.empty_like(curves[0])
    rows = []
    verified = {}
    for i, repeat in enumerate(search):
        code = export(i)
        first = program("transfer", i)
        label = f"{i:02}-transfer"
        p = BASE / "discovery" / (label + ".json")
        ledger = load(p)
        assert repeat["run"] == i and repeat["program"] == ledger["program"] == code
        assert repeat["identical_first"] and repeat["original"] == first
        assert repeat["ledger_sha"] == digest(p.read_bytes())
        assert charge(ledger) == repeat["macs"] == book[label]["ledgers"]["attention"]["discovery"]
        billed = mixed_meter(book[label])
        dev = []
        counts = {split: 0 for split in SPLITS}
        costs = {split: 0 for split in SPLITS}
        for j, m in enumerate(FAMILIES):
            for split, (families, n) in SPLITS.items():
                for k, f in enumerate(families):
                    dest, root = find(split, m, code, f)
                    rec = receipt(dest, split, m, code, f, n)
                    counts[split] += rec["tasks"]
                    costs[split] += rec["macs"]
                    if split == "test":
                        test[i, j, k], signature = scored(tag(m, code), f, root)
                        if verified.setdefault(tag(m, code), signature) != signature:
                            raise ValueError("changed independent transcript")
                    else:
                        gold = bank(split, f, range(n))[4]
                        with np.load(dest, allow_pickle=False) as z:
                            dev.append(float((z["actions"][0] == gold).mean((0, 2)) @ AREA))
        assert counts == {"development": DEV, "test": REUSE}
        assert costs["development"] == billed["development"]
        assert costs["test"] == billed["practice"] + billed["scoring"]
        assert sum(costs.values()) + charge(ledger) == billed["total"]
        rows.append(
            {
                "run": i,
                "source": first,
                "reference_feedback": code,
                "changed": code != first,
                "development_area": float(np.mean(dev)),
                "charge": billed["total"],
            }
        )
    primary = curves[0]
    idea = curves[METHODS.index(selection["winner"])]
    blind = curves[METHODS.index("blind")]
    assert np.all(test[:, :, :, :, :, 1, :].mean(4) == 0.25)
    unseen = [j for j, f in enumerate(TEST) if f != "sectors"]
    return {
        "exploratory": True,
        "selection_unchanged": selection["winner"],
        "rows": rows,
        "changed": sum(r["changed"] for r in rows),
        "distinct_submissions": len({r["reference_feedback"] for r in rows}),
        "verified_policies": len(verified),
        "original_minus_reference": contrast(primary - test),
        "unseen_original_minus_reference": contrast((primary - test)[:, :, unseen]),
        "reference_feedback": contrast(test),
        "reference_minus_selected": contrast(test - idea),
        "reference_minus_blind": contrast(test - blind),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", nargs="+", choices=FAMILIES, default=FAMILIES)
    p.add_argument("--available", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.score:
        from .analyze import load_curves

        save("results/reference_feedback.json", summarize(load_curves()))
        return
    isolate()
    readers = [Reader(m) for m in args.model]
    seen = set()
    for i in range(RUNS):
        try:
            code = export(i)
        except FileNotFoundError:
            if args.available:
                continue
            raise
        if code not in seen:
            for reader in readers:
                collect(reader, code)
            seen.add(code)


if __name__ == "__main__":
    main()
