"""Compare submissions with the search's own proposals only on new source worlds.

This file is for analysis. No cell of this diagnostic is fed back to a
discovery, recipient, or comparator selection.
"""

from pathlib import Path

import numpy as np

from .budget import TRIAL_COST
from .design import METHODS, RUNS, program
from .format import AREA, CASES, load, rng
from .stats import uncertainty

N = 32
BASE = Path("evidence/source_check")


def proposed(trials):
    if len(trials) != 5 or any(t["part"] != "search" for t in trials):
        raise ValueError("need the five exploratory trials")
    codes = [t["program"] for t in trials]
    # Max uses only a proposal's original, single trial, with stable tie order.
    winner = max(trials, key=lambda t: t["area"])["program"]
    return {"first": [codes[0]], "observed_best": [winner], "proposal_mean": codes}


def inventory(i, available=False):
    rows = {"random": ["".join(str(x) for x in rng("random program", i).integers(1, 7, 4))]}
    for m in METHODS:
        try:
            rows[m] = [program(m, i)]
        except FileNotFoundError:
            if not available:
                raise
    if "transfer" in rows:
        trace = load(f"evidence/discovery/{i:02}-transfer.json")
        assert trace["done"] and [trace["program"]] == rows["transfer"]
        rows.update(proposed(trace["trials"]))
    return rows


def recorded_source():
    cache = {}
    mapped = {}
    for i in range(RUNS):
        for name, codes in inventory(i).items():
            curves = []
            for code in codes:
                if code not in cache:
                    cache[code] = load(BASE / (code + ".json"))
                rec = cache[code]
                assert (
                    rec["program"] == code and rec["worlds"] == N and rec["macs"] == N * TRIAL_COST
                )
                y = np.asarray(rec["counts"]) / CASES
                assert y.shape == (N, len(AREA)) and y.min() >= 0 and y.max() <= 1
                curves.append(y)
            mapped.setdefault(name, []).append(np.mean(curves, axis=0))
    target = np.stack(mapped["transfer"])
    result = {}
    for m, rows in mapped.items():
        a = np.stack(rows)
        result[m] = {
            "area": uncertainty(a @ AREA)[0],
            "delta": uncertainty((target - a) @ AREA)[0],
            "gain": uncertainty(a[:, :, -1] - a[:, :, 0])[0],
        }
    result["unique_programs"] = len(cache)
    result["physical_macs"] = sum(r["macs"] for r in cache.values())
    return result
