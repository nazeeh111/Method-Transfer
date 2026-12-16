"""Rebuild outputs from receipts without making model calls or network requests."""

import argparse
from pathlib import Path

import numpy as np

from . import (
    account,
    analyze,
    far,
    ledger,
    lock,
    manifest,
    native_stats,
    report,
    selection_audit,
    sensitivity,
)
from .design import METHODS, RUNS, program
from .format import AREA, CASES, canonical, digest, load, rng, save
from .stats import uncertainty


def recorded_source():
    result = {}
    cache = {}
    mapped = {}
    for m in (*METHODS, "random"):
        rows = []
        for i in range(RUNS):
            code = (
                program(m, i)
                if m != "random"
                else "".join(str(x) for x in rng("random program", i).integers(1, 7, 4))
            )
            if code not in cache:
                cache[code] = load("evidence/source_check/" + code + ".json")
            rec = cache[code]
            assert rec["program"] == code and rec["worlds"] == 32
            rows.append(np.asarray(rec["counts"]) / CASES)
        mapped[m] = np.stack(rows)
    for m, a in mapped.items():
        result[m] = {
            "area": uncertainty(a @ AREA)[0],
            "delta": uncertainty((mapped["transfer"] - a) @ AREA)[0],
            "gain": uncertainty(a[:, :, -1] - a[:, :, 0])[0],
        }
    result["physical_macs"] = sum(r["macs"] for r in cache.values())
    return result


def same(path, obj):
    if canonical(load(path)) != canonical(obj):
        raise ValueError("saved result differs from independent computation: " + str(path))


def verify_records():
    data = b"".join(canonical(row) + b"\n" for row in manifest.assemble())
    if digest(data) != digest(Path("evidence/worlds.jsonl").read_bytes()):
        raise RuntimeError("task manifest discrepancy")
    selection = lock.select()
    same("evidence/selection.json", selection)
    same("evidence/meter.json", account.meter())
    return selection


def new_results():
    if not __debug__:
        raise RuntimeError("run Python without -O so all audit assertions are active")
    print("Verifying generator, development choice and costs...", flush=True)
    selection = verify_records()
    winner = selection["winner"]
    analyze.main()
    print("Checking separate transfer to structurally unseen families...", flush=True)
    curves = analyze.load_curves()
    far_report = far.novel(curves, winner, selection["original"])
    save("results/unseen.json", far_report)
    save("results/selection_stability.json", selection_audit.stability(curves))
    save("results/source.json", recorded_source())
    print("Checking native and sensitivity panels...", flush=True)
    save("results/external.json", native_stats.native(winner))
    save("results/external_reinvest.json", native_stats.native(winner, True))
    sensitivity.both_calibrations()
    save("results/resources.json", ledger.physical())
    save("results/searches.json", ledger.search_summary())
    primary = load("results/primary.json")
    joint = all(x["supported"] for x in (primary, far_report))
    supported_readers = {
        k: primary["reader_support"][k] and far_report["reader_support"][k]
        for k in primary["reader_support"]
    }
    save(
        "results/decision.json",
        {
            "full_panel": primary["supported"],
            "unseen_panel": far_report["supported"],
            "pooled": joint,
            "per_reader": supported_readers,
            "both_readers": joint and all(supported_readers.values()),
            "native": load("results/external.json")["corroboration"],
            "references": [winner, selection["original"], "blind"],
        },
    )
    print("Writing tables, CSV and vector figures...", flush=True)
    report.main()


def outputs():
    paths = [
        p
        for d in ["results", "paper/tables", "paper/figures"]
        for p in sorted(Path(d).glob("*"))
        if p.is_file()
    ]
    paths.append(Path("paper/numbers.tex"))
    return {p: digest(p.read_bytes()) for p in paths if p.exists()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check", action="store_true", help="also compare regenerated outputs byte for byte"
    )
    args = ap.parse_args()
    prior = outputs() if args.check else None
    new_results()
    if args.check:
        current = outputs()
        changed = [str(p) for p in set(prior) | set(current) if prior.get(p) != current.get(p)]
        if changed:
            raise RuntimeError("Rebuilt files changed: " + ", ".join(sorted(changed)))
        print("Matched all", len(prior), "files")


if __name__ == "__main__":
    main()
