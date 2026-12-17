"""Exploratory donor control with identical wording and reference-policy feedback.

Always evaluate program 1111 on the actual source instance. Only the
observation summary is substituted. The language model still receives its
own prior digit strings, and controls every submitted instruction. These
records never enter the primary selection or transfer decision.
"""

import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

from mt.budget import charge
from mt.format import digest, load, save
from mt.procedure import RAW

from . import search, source
from .replicate import stable
from .verify import Playback

BASE = Path("evidence/reference_feedback")
ROOT = BASE / "discovery"


def fixed(proposed, run, part, index):
    if part != "search":
        raise ValueError("only source search is supported")
    return source.trial(RAW, run, part, index)


def run(engine, root, i):
    root.mkdir(exist_ok=True, parents=True)
    with patch.object(search, "trial", fixed):
        search.discover(engine, root, i, "transfer")


def verify(i):
    path = ROOT / f"{i:02}-transfer.json"
    actual = load(path)
    original = load(Path("evidence/discovery") / path.name)
    assert actual["run"] == i and actual["done"]
    assert actual["keybook"] == original["keybook"]
    assert actual["arm"] == original["arm"] == "transfer"
    assert len(actual["trials"]) == 5 and all(t["program"] == RAW for t in actual["trials"])
    assert charge(actual) == charge(original)
    for field in ("prompt", "logits", "input", "output", "program", "draws"):
        assert actual["calls"][0][field] == original["calls"][0][field]
    for j, c in enumerate(actual["calls"]):
        assert c["draws"] == original["calls"][j]["draws"]
    with tempfile.TemporaryDirectory(dir="work", ignore_cleanup_errors=True) as tmp:
        target = Path(tmp) / "discovery"
        run(Playback(actual), target, i)
        again = load(target / path.name)
        assert stable(again) == stable(actual)
        assert (
            load(target.parent / "procedures" / path.name)
            == load(BASE / "procedures" / path.name)
            == actual["program"]
        )
    return {
        "run": i,
        "policy": RAW,
        "identical_first": True,
        "calls": len(actual["calls"]),
        "program": actual["program"],
        "original": original["program"],
        "changed": actual["program"] != original["program"],
        "source_trials": len(actual["trials"]),
        "ledger_sha": digest(path.read_bytes()),
        "macs": charge(actual),
        "host_cpu": actual["host_cpu"],
        "seconds": actual["wall"],
        "api_usd": actual["api_usd"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=search.RUNS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    Path("work").mkdir(exist_ok=True)
    if a.verify:
        if not __debug__:
            raise RuntimeError("enable verification assertions")
        rows = [verify(i) for i in range(search.RUNS)]
        result = BASE / "reproduced.json"
        if result.exists() and load(result) != rows:
            raise ValueError("reference feedback record changed")
        if not result.exists():
            save(result, rows)
        print("Exact reference-feedback replays", len(rows))
        return
    engine = search.Engine()
    try:
        for i in range(a.start, a.stop):
            run(engine, ROOT, i)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
