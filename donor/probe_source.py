"""Diagnostic only. No score or procedure here can influence discovery or selection."""

import argparse
import time

from mt.budget import TRIAL_COST
from mt.design import RUNS
from mt.format import load, save
from mt.source_audit import BASE, N, inventory, recorded_source

from .source import trial


def audit(code):
    path = BASE / (code + ".json")
    if path.exists():
        return load(path)
    start = time.perf_counter()
    cpu = time.process_time()
    curves = [trial(code, 7889, "source_diag", i)["count"] for i in range(N)]
    out = {
        "program": code,
        "counts": curves,
        "worlds": N,
        "macs": N * TRIAL_COST,
        "api_usd": 0,
        "cpu": time.process_time() - cpu,
        "seconds": time.perf_counter() - start,
    }
    save(path, out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--available", action="store_true")
    a = p.parse_args()
    done = set()
    for i in range(RUNS):
        for codes in inventory(i, a.available).values():
            for code in codes:
                if code not in done:
                    audit(code)
                    done.add(code)
                    print("source diagnostic", code, flush=True)
    if not a.available:
        save("results/source.json", recorded_source())


if __name__ == "__main__":
    main()
