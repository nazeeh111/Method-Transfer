"""Repeat six real prompts in a fresh backend. Separate from discovery and scoring."""

import argparse
import resource
import time
from pathlib import Path

import numpy as np

from mt.format import load, save

from .search import ARMS, Engine


def cpu():
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return c.ru_utime + c.ru_stime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("evidence/backend.json"))
    options = parser.parse_args()
    paths = [Path(f"evidence/discovery/00-{arm}.json") for arm in ARMS]
    jobs = [(p.stem, c) for p in paths for c in [load(p)["calls"][0], load(p)["calls"][-1]]]
    start = time.perf_counter()
    before = cpu()
    engine = Engine()
    rows = []
    try:
        for name, c in jobs:
            actual = engine(c["prompt"], c["draws"])
            row = {
                "name": name,
                "input": actual["input"],
                "padded": actual["padded"],
                "elapsed": actual["elapsed"],
                "output_match": actual["output"] == c["output"],
                "max_abs_logit_difference": float(
                    np.max(np.abs(np.array(actual["logits"]) - np.array(c["logits"])))
                ),
            }
            print(row, flush=True)
            rows.append(row)
    finally:
        engine.close()
    save(
        options.out,
        {
            "fresh_child_cpu": cpu() - before,
            "seconds": time.perf_counter() - start,
            "includes_load_and_teardown": True,
            "replays": rows,
            "api_usd": 0,
        },
    )


if __name__ == "__main__":
    main()
