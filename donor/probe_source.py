"""Diagnostic only. No score or procedure here can influence discovery or selection."""

import argparse
import time
from pathlib import Path

import numpy as np

from mt.budget import TRIAL_COST
from mt.design import METHODS, RUNS, program
from mt.format import AREA, CASES, load, rng, save
from mt.stats import uncertainty

from .source import trial

N = 32
BASE = Path("evidence/source_check")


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
    data = {}
    unique = {}
    for i in range(RUNS):
        policies = {"random": "".join(str(x) for x in rng("random program", i).integers(1, 7, 4))}
        for m in METHODS:
            try:
                policies[m] = program(m, i)
            except FileNotFoundError:
                if not a.available:
                    raise
        for m, code in policies.items():
            if code not in unique:
                unique[code] = audit(code)
                print("source diagnostic", code, flush=True)
            data.setdefault(m, []).append(np.asarray(unique[code]["counts"]) / CASES)
    if not a.available:
        result = {}
        target = np.stack(data["transfer"])
        for m, rows in data.items():
            v = np.stack(rows)
            assert len(v) == RUNS
            result[m] = {
                "area": uncertainty(v @ AREA)[0],
                "delta": uncertainty((target - v) @ AREA)[0],
                "gain": uncertainty(v[:, :, -1] - v[:, :, 0])[0],
            }
        result["physical_macs"] = sum(v["macs"] for v in unique.values())
        save("results/source.json", result)


if __name__ == "__main__":
    main()
