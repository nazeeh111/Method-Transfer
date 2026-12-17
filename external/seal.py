"""Pin the certified numeric inputs and failures, without copying upstream data."""

import argparse
from collections import Counter
from pathlib import Path

from mt.design import EXTERNAL_GIT
from mt.format import canonical, digest, load, save


def summarize(folder):
    records = {}
    successes = {}
    for path in sorted(folder.glob("cell*.status")):
        r = load(path)
        if r["pin"] != EXTERNAL_GIT:
            raise ValueError(path)
        records[path.stem] = r
        if not r["success"]:
            continue
        data = path.with_suffix(".episode")
        if digest(data.read_bytes()) != r["sha256"]:
            raise ValueError(data)
        ep = load(data)
        assert ep["episode_id"] == path.stem
        assert ep["evaluation"]["transition"]["type"] == "compound"
        assert (
            r["family"] == ep["evaluation"]["rule_family"]
            and r["domain"] == ep["provenance"]["domain"]
        )
        assert len(ep["agent_task"]["fields"]) == 8 and "flip_50" in ep["post_branches"]
        successes[path.stem] = r["sha256"]
    cells = Counter((r["domain"], r["family"]) for r in records.values() if r["success"])
    if len(cells) != 16 or max(cells.values()) > 2:
        raise RuntimeError("incomplete cell coverage")
    return {
        "upstream": EXTERNAL_GIT,
        "records": records,
        "successes": successes,
        "cells": {"/".join(k): v for k, v in sorted(cells.items())},
        "seconds": sum(r["seconds"] for r in records.values()),
        "input_sha": digest(canonical(list(successes.values()))),
        "numeric_review_only": True,
        "api_usd": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("work/independent"))
    a = p.parse_args()
    rec = summarize(a.data)
    path = Path("evidence/external.json")
    if path.exists():
        old = load(path)
        assert old["successes"] == rec["successes"]
        assert set(old["records"]) == set(rec["records"])
        for key, trial in rec["records"].items():
            # Preserve the complete acceptance/rejection path. Wall times vary.
            expected = old["records"][key]
            assert {k: v for k, v in trial.items() if k != "seconds"} == {
                k: v for k, v in expected.items() if k != "seconds"
            }, f"changed sampler result at {key}"
    else:
        save(path, rec)
    print("verified", len(rec["successes"]), "episodes in", len(rec["cells"]), "strata")
