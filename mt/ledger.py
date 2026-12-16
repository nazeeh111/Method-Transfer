"""Separate logical deployment charges, study execution, and verification."""

from collections import Counter
from pathlib import Path

from .budget import charge, donor_mac
from .design import FAMILIES, METHODS, RUNS, program
from .format import load, save


def summary(records):
    records = list(records)
    return dict(
        entries=len(records),
        **{
            k: sum(r.get(k, 0) for r in records)
            for k in ["macs", "predictions", "seconds", "cpu", "api_usd"]
        },
    )


def physical():
    arms = [m for m in METHODS if m not in ("raw", "idea")]
    source = [load(f"evidence/discovery/{i:02}-{m}.json") for i in range(RUNS) for m in arms]
    measured = load("evidence/backend.json")
    assert len(measured["replays"]) == 6
    assert all(x["output_match"] for x in measured["replays"])
    models = [load(f"weights/{m}.json") for m in FAMILIES]
    totals = {
        "pretraining": {
            "history": [m["history"][-1] for m in models],
            "seconds": sum(m["history"][-1]["seconds"] for m in models),
            "cpu": sum(m["history"][-1]["cpu"] for m in models),
            "forward_macs": sum(
                (m["steps"] * m["batch"] + len(m["history"]) * 2048) * m["macs"] for m in models
            ),
            "api_usd": sum(m["api_usd"] for m in models),
        },
        "discovery": {
            "seconds": sum(log["wall"] for log in source),
            "cpu_estimate": sum(log["host_cpu"] for log in source)
            + len(source) * measured["fresh_child_cpu"],
            "calls": sum(len(log["calls"]) for log in source),
            "tokens_processed": sum(c["padded"] + 3 for log in source for c in log["calls"]),
            "source_trials": sum(len(log["trials"]) for log in source),
            "macs": sum(charge(log) for log in source),
            "api_usd": sum(log["api_usd"] for log in source),
        },
        "recipient": load("evidence/costs.json")["unique_recipient_runs"],
        "benchmark_generation": {
            "seconds": load("evidence/external.json")["seconds"],
            "api_usd": 0,
        },
        "shape_check": summary(
            q for x in load("evidence/precision.json").values() for q in x.values()
        ),
        "calibration": {
            "cpu": measured["fresh_child_cpu"],
            "seconds": measured["seconds"],
            "macs": 6 * donor_mac(),
            "api_usd": 0,
        },
    }
    for s in (
        "native",
        "native_reinvest",
        "source_check",
        "diagnostics/cross",
        "diagnostics/carry",
        "diagnostics/reset",
        "sweep",
        "profile",
    ):
        totals[s] = summary(load(p) for p in sorted(Path("evidence", s).rglob("*.json")))
        assert totals[s]["entries"] > 0
    # Files in native_reinvest only contain the two separately run baselines.
    # Separate physical computations from costs of repeating a cached deployment.
    x = sum(r.get("macs", 0) for r in totals.values())
    total_usd = sum(r.get("api_usd", 0) for r in totals.values())
    assert total_usd == 0
    return {
        "stages": totals,
        "metered_study_macs": x,
        "model_api_usd": total_usd,
        "excludes": [
            "training backward pass and optimizer operations",
            "pretraining forward arithmetic reported separately",
            "failed pilots, build tools, tests and post-study verification",
            "the data generator and analysis have no neural inference",
        ],
        "time_note": "Stage seconds can overlap. Discovery CPU uses the measured six-call calibration per search. No time estimate is a billed charge.",
    }


def search_summary():
    rows = []
    for i in range(RUNS):
        r = load(f"evidence/discovery/{i:02}-transfer.json")
        blind = program("blind", i)
        tried = [a["program"] for a in r["trials"]]
        rows.append(
            {
                "run": i,
                "unique_proposals": len(set(tried)),
                "submitted": r["program"],
                "novel": r["program"] not in tried,
                "blind": blind,
                "differs": [a != b for a, b in zip(r["program"], blind, strict=True)],
            }
        )
    return {
        "searches": rows,
        "novel": sum(x["novel"] for x in rows),
        "identical": sum(not any(x["differs"]) for x in rows),
        "by_slot": [sum(x["differs"][j] for x in rows) for j in range(4)],
        "programs": {m: dict(Counter(program(m, i) for i in range(RUNS))) for m in METHODS},
    }


if __name__ == "__main__":
    save("results/resources.json", physical())
    save("results/searches.json", search_summary())
