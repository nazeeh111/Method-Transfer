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
    repeat = load("evidence/backend_repeat.json")
    for sample in [measured, repeat]:
        assert len(sample["replays"]) == 6
        assert all(
            x["output_match"] and x["max_abs_logit_difference"] == 0 for x in sample["replays"]
        )
        assert sample["includes_load_and_teardown"] and sample["api_usd"] == 0

    def calibration(sample):
        return {
            "cpu": sample["fresh_child_cpu"],
            "seconds": sample["seconds"],
            "calls": len(sample["replays"]),
            "macs": len(sample["replays"]) * donor_mac(),
            "api_usd": 0,
        }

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
            "cpu_estimate_repeat": sum(log["host_cpu"] for log in source)
            + len(source) * repeat["fresh_child_cpu"],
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
        "calibration": calibration(measured),
        "calibration_repeat": calibration(repeat),
    }
    again = Path("evidence/training_repeat.json")
    if again.is_file():
        models_new = load(again)["models"]
        assert all(
            models_new[f]["sha256"] == m["sha256"] for f, m in zip(FAMILIES, models, strict=True)
        )
        totals["pretraining_repeat"] = {
            "cpu": sum(a["cpu"] for a in models_new.values()),
            "seconds": sum(a["seconds"] for a in models_new.values()),
            "forward_macs": totals["pretraining"]["forward_macs"],
            "api_usd": sum(a["api_usd"] for a in models_new.values()),
        }
    retry = Path("evidence/repeat_recovery.json")
    if retry.is_file():
        rec = load(retry)
        former = load("evidence/discovery/" + rec["id"] + ".json")
        assert rec["calls"] == len(rec["seconds_by_call"]) == 6 and rec["macs"] == charge(former)
        assert rec["decoded"] == [c["program"] for c in former["calls"]]
        totals["verification_retry"] = {**rec, "inference_seconds": sum(rec["seconds_by_call"])}
    repeats = [load(p) for p in sorted(Path("evidence/replication").glob("*.json"))]
    if repeats:
        for row in repeats:
            ref = load(f"evidence/discovery/{row['run']:02}-{row['arm']}.json")
            assert row["reference_sha"] == row["repeat_sha"]
            assert row["macs"] == charge(ref) and row["procedure"] == ref["program"]
            assert row["calls"] == len(row["step_seconds"]) == 6
            assert row["cpu"] == row["host_cpu"] + row["child_cpu"]
        totals["fresh_replication"] = summary(repeats)
        totals["fresh_replication"].update(
            calls=sum(r["calls"] for r in repeats),
            source_trials=sum(r["source_trials"] for r in repeats),
            child_cpu=sum(r["child_cpu"] for r in repeats),
        )
    for s in (
        "native",
        "native_reinvest",
        "source_check",
        "diagnostics/cross",
        "diagnostics/carry",
        "diagnostics/reset",
        "sweep",
        "terminal",
        "profile",
    ):
        totals[s] = summary(load(p) for p in sorted(Path("evidence", s).rglob("*.json")))
        assert totals[s]["entries"] > 0
    overhead = {}
    for m in FAMILIES:
        for method in METHODS:
            label = f"{m}-{method}"
            sample = load(f"evidence/profile/{label}.json")
            assert sample["tasks"] == 32 and sample["model"] == m
            assert sample["program"] == program(method, 0) and sample["family"] == "ridge"
            assert abs(sample["network_cpu"] + sample["other_cpu"] - sample["cpu"]) < 1e-9
            overhead[label] = sample["other_cpu"] / sample["cpu"]
    totals["profile"]["outside_forward_fraction"] = overhead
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
            "both original and verification pretraining forward arithmetic reported separately",
            "failed pilots, interrupted work before a checkpoint, builds, tests and unmetered post-study checks",
            "the data generator and analysis have no neural inference",
        ],
        "time_note": "Stage seconds can overlap. Discovery CPU uses the measured six-call calibration per search. No time estimate is a billed charge.",
    }


def extra_work(primary):
    """Physical work for checks proposed only after the primary results were seen."""
    base = Path("evidence/reference_feedback")
    searches = load(base / "reproduced.json")
    assert len(searches) == RUNS
    d = {
        "reference_discovery": {
            "calls": sum(r["calls"] for r in searches),
            "source_trials": sum(r["source_trials"] for r in searches),
            "seconds": sum(r["seconds"] for r in searches),
            "macs": sum(r["macs"] for r in searches),
            "api_usd": sum(r["api_usd"] for r in searches),
        }
    }
    for k, f in [("cpu_estimate", "backend"), ("cpu_estimate_repeat", "backend_repeat")]:
        d["reference_discovery"][k] = (
            sum(r["host_cpu"] for r in searches)
            + RUNS * load("evidence/" + f + ".json")["fresh_child_cpu"]
        )
    for stage, folder in [
        ("reference_recipient", base / "rollouts"),
        ("cutoff_replay", Path("evidence/ties")),
        ("full_readout_sweep", Path("evidence/readout")),
    ]:
        rows = [load(p) for p in sorted(folder.rglob("*.json"))]
        d[stage] = summary(rows)
        d[stage]["tasks"] = sum(r.get("tasks", 0) for r in rows)
    assert d["full_readout_sweep"]["entries"] == 96
    assert (
        d["reference_discovery"]["calls"] == 72 and d["reference_discovery"]["source_trials"] == 60
    )
    extra = sum(stage["macs"] for stage in d.values())
    usd = sum(stage["api_usd"] for stage in d.values())
    assert usd == 0
    return {
        "stages": d,
        "supplement_macs": extra,
        "combined_metered_macs": primary["metered_study_macs"] + extra,
        "combined_model_api_usd": primary["model_api_usd"] + usd,
        "note": "Metered experimental and diagnostic inference only. Same exclusions as resources.json. Costs are physical, net of cache hits. Logical follow-up charges are in reference_feedback.json.",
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
