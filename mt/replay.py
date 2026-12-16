"""Recompute a deployment ledger and execute a factual/control pair offline.

Requires no donor source, logs, executable, model, account, or network.
"""

import argparse
from pathlib import Path

import numpy as np

from .collect import isolate, location, produce, verify
from .design import FAMILIES, METHODS, extra, key, program
from .format import digest, load
from .reader import Reader
from .worlds import TEST


def independently_price(family, calls, trials):
    """Independently accumulate layer work one token at a time."""
    if family == "attention":
        unit = sum([8 * 40 * 96, 8 * 96**2, 8 * 96**2, 8 * 96 * 4, 8 * 4 * 4, 16 * 32, 32 * 4])
    elif family == "gru":
        unit = 8 * (3 * 64 * 40 + 3 * 64 * 64) + 64 * 4
    else:
        raise ValueError(family)
    # Include full output logits for each of the four decisions.
    token = 1024 * (16 + 8 + 8 + 16) * 128 + 3 * 1024 * 3072
    one = sum(28 * (token + 2 * 16 * 128 * position) for position in range(1, 452)) + 4 * (
        151936 * 1024
    )
    source = sum(8 * 8 + 8 * 4 for _ in range(16 * 8 + 6 * 32))
    d = one * calls + source * trials
    cap = one * 6 + 54 * source
    h = 4096
    dev = 128
    extra = (cap - d) // ((h + dev) * unit)
    base = unit * 320
    spend = base + unit * extra
    return {
        "discovery": d,
        "horizon": h,
        "mac_per_prediction": unit,
        "extra": extra,
        "development": dev * spend,
        "recipient": spend,
        "total": d + (h + dev) * spend,
        "cap": cap + (h + dev) * base,
        "remainder": cap - d - (h + dev) * unit * extra,
    }


def mixed_meter(inputs):
    """Recompute the actual 50:50 horizon from scalar counts alone."""
    rows = [independently_price(model, inputs["calls"], inputs["trials"]) for model in FAMILIES]
    for name, row in zip(FAMILIES, rows, strict=True):
        if inputs["ledgers"][name] != row:
            raise ValueError("ledger mismatch")
    summary = {
        k: sum(row[k] for row in rows) // 2
        for k in ("discovery", "development", "recipient", "total", "cap", "remainder", "horizon")
    }
    summary["practice"] = sum(16 * 8 * 2048 * row["mac_per_prediction"] for row in rows)
    summary["scoring"] = summary["recipient"] * summary["horizon"] - summary["practice"]
    if (
        sum(summary[k] for k in ("discovery", "development", "practice", "scoring"))
        != summary["total"]
    ):
        raise ValueError("stage mismatch")
    return summary


def replay(model, method, i, family, block, whole=False):
    isolate()
    tag = key(model, method, i)
    code = program(method, i)
    inputs = load("evidence/meter.json")[f"{i:02}-{method}"]
    costs = independently_price(model, inputs["calls"], inputs["trials"])
    if costs != inputs["ledgers"][model] or costs["extra"] != extra(model, method):
        raise ValueError("counter disagreement")
    dest = location("test", tag, family)
    log = verify(dest)
    if log["weights_sha"] != digest(Path("weights", model + ".npz").read_bytes()):
        raise ValueError("checkpoint hash mismatch")
    # CPU matrix kernels can change at small batch sizes. An exact isolated
    # replay replaces every other block with copies of the requested block.
    # All 64 positions must then agree, even though their neighbors changed.
    blocks = list(range(log["blocks"])) if whole else [block] * log["blocks"]
    arrays, record = produce(Reader(model), code, costs["extra"], "test", family, blocks)
    with np.load(dest, allow_pickle=False) as stored:
        for name in ("actions", "indices"):
            old = (
                stored[name]
                if whole
                else np.tile(
                    stored[name][:, block * 4 : block * 4 + 4],
                    (1, len(blocks)) + (1,) * (stored[name].ndim - 2),
                )
            )
            if not np.array_equal(arrays[name], old):
                raise RuntimeError(f"{name} did not replay")
        for name in ("memory", "u", "x"):
            if whole:
                np.testing.assert_allclose(arrays[name], stored[name], atol=2e-6, rtol=0)
            elif len(stored[name]) > block * 4:
                old = stored[name][block * 4 : block * 4 + 4]
                np.testing.assert_allclose(arrays[name][:4], old, atol=2e-6, rtol=0)
    if record["macs"] != costs["recipient"] * len(blocks) * 8:
        raise RuntimeError("measured forward count disagrees")

    return {
        "model": model,
        "method": method,
        "program": code,
        "discovery": i,
        "family": family,
        "block": block,
        "predictions": record["predictions"],
        "matches": True,
        "shape": "original cohort" if whole else "isolated block replicated",
        "prediction_digest": digest(arrays["actions"].tobytes()),
        "single_reader_projection": costs,
        "panel_macs": mixed_meter(inputs),
        "donor_loaded": False,
        "api_usd": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=FAMILIES, default="attention")
    ap.add_argument("--method", choices=METHODS, default="transfer")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--family", choices=TEST, default=TEST[0])
    ap.add_argument("--block", type=int, choices=range(64), default=0)
    ap.add_argument(
        "--whole",
        action="store_true",
        help="replay the entire original cohort instead of an isolated block",
    )
    a = ap.parse_args()
    import json

    print(json.dumps(replay(a.model, a.method, a.run, a.family, a.block, a.whole), indent=2))


if __name__ == "__main__":
    main()
