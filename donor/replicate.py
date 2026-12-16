"""Rerun each frozen donor search in a fresh backend, independent of its ledger.

The repeat may only *verify* a published program. It never overwrites discovery
or exported procedures. Keep a receipt after each six-call search.
"""

import argparse
import copy
import tempfile
import time
from pathlib import Path

from mt.budget import charge
from mt.format import canonical, digest, load, rng, save

from .balanced import ARM, search
from .calibrate import cpu
from .search import ARMS, RUNS, Engine, discover


def stable(record):
    """Remove clocks only. Prompts, token logits, scoring and decisions must match."""
    obj = copy.deepcopy(record)
    obj.pop("wall")
    obj.pop("host_cpu")
    for c in obj["calls"]:
        c.pop("elapsed")
    return digest(canonical(obj))


def repeat(root, run, arm, engine_class=Engine):
    name = f"{run:02}-{arm}.json"
    target = root / "replication" / name
    original_path = root / "discovery" / name
    original = load(original_path)
    fingerprint = stable(original)
    if not original["done"] or load(root / "procedures" / name) != original["program"]:
        raise ValueError("incomplete reference")
    if target.exists():
        prior = load(target)
        if (prior["reference_sha"], prior["repeat_sha"]) != (fingerprint, fingerprint):
            raise ValueError("invalid replication checkpoint")
        return
    # Keep the full independent trace in ignored work storage. Publication of
    # its hash must never depend on deletion privileges or cleanup timing.
    trial = Path(tempfile.mkdtemp(dir="work", prefix="live-")) / "discovery"
    trial.mkdir()
    launch = time.perf_counter()
    parent = time.process_time()
    before = cpu()
    engine = engine_class()
    try:
        if arm == ARM:
            search(engine, trial, run)
        else:
            discover(engine, trial, run, arm)
    finally:
        engine.close()
    child = cpu() - before
    host = time.process_time() - parent
    wall = time.perf_counter() - launch
    updated = load(trial / name)
    value = stable(updated)
    procedure = load(trial.parent / "procedures" / name)
    if fingerprint != value or procedure != original["program"]:
        raise ValueError("the independent model or source trial differed for " + name)
    save(
        target,
        {
            "run": run,
            "arm": arm,
            "procedure": procedure,
            "reference_sha": fingerprint,
            "repeat_sha": value,
            "child_cpu": child,
            "host_cpu": host,
            "cpu": host + child,
            "seconds": wall,
            "api_usd": updated["api_usd"],
            "macs": charge(updated),
            "calls": len(updated["calls"]),
            "source_trials": len(updated["trials"]),
            "step_seconds": [a["elapsed"] for a in updated["calls"]],
        },
    )
    print("Repeated", name, "CPU seconds", round(host + child, 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=RUNS)
    p.add_argument("--available", action="store_true")
    args = p.parse_args()
    root = Path("evidence")
    Path("work").mkdir(exist_ok=True)
    for i in range(args.start, args.stop):
        arms = (*ARMS, ARM)
        for j in rng("replication order", i).permutation(len(arms)):
            arm = arms[j]
            if args.available and not (root / "procedures" / f"{i:02}-{arm}.json").exists():
                continue
            repeat(root, i, arm)


if __name__ == "__main__":
    main()
