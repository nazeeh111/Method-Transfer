"""Aggregate native numerical scores, preserving discovery and task pairing."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .design import EXTERNAL_GIT, FAMILIES, METHODS, RUNS, extra, program
from .format import load, save
from .stats import uncertainty

METRICS = (
    "calibrated_accuracy",
    "action_accuracy",
    "dynamic_post_rule_accuracy",
    "partial_credit_accuracy",
    "mean_utility",
    "mean_regret",
    "cumulative_utility",
)


def native(winner, reinvest=False):
    doc = load("evidence/external.json")
    labels = sorted(doc["cells"])
    ids = sorted(doc["successes"])
    assert len(ids) == sum(doc["cells"].values()) and len(labels) == 16
    values = np.empty((len(METHODS), RUNS, len(FAMILIES), len(labels), len(METRICS)))
    accounting = {}

    @lru_cache(None)
    def get(m, code, budget):
        root = "evidence/native_reinvest" if budget else "evidence/native"
        p = Path(root) / f"{m}-{code}.json"
        data = load(p)
        assert data["input_sha"] == doc["input_sha"] and data["upstream"] == EXTERNAL_GIT
        assert data["model"] == m and data["program"] == code
        assert [e["id"] for e in data["episodes"]] == ids
        assert data["predictions"] == len(ids) * (192 + budget) and data.get("bonus", 0) == budget
        cells = {k: [] for k in labels}
        accounting[str(p)] = {
            k: data[k] for k in ("macs", "cpu", "seconds", "api_usd", "predictions")
        }
        for e in data["episodes"]:
            row = e["metrics"]
            assert (
                row["invalid_calls"],
                row["action_case_count"],
                row["probe_count"],
                row["completion_rate"],
            ) == (0, 96, 12, 1)
            assert np.asarray(e["actions"]).shape == (12, 8) and len(e["probes"]) == 12
            assert max(e["probes"]) < 8 and np.max(e["actions"]) < 4
            assert np.isclose(
                row["calibrated_accuracy"],
                (row["partial_credit_accuracy"] - row["partial_credit_random_baseline"])
                / (1 - row["partial_credit_random_baseline"]),
            )
            cells[e["domain"] + "/" + e["family"]].append([row[k] for k in METRICS])
        return np.stack([np.mean(cells[k], 0) for k in labels])

    for a, method in enumerate(METHODS):
        for i in range(RUNS):
            for r, m in enumerate(FAMILIES):
                values[a, i, r] = get(m, program(method, i), extra(m, method) if reinvest else 0)

    def summary(x):
        report = dict(zip(METRICS, uncertainty(x.mean(1)), strict=True))
        report["readers"] = {m: uncertainty(x[:, j, :, 0])[0] for j, m in enumerate(FAMILIES)}
        report["cells"] = dict(zip(labels, x[..., 0].mean((0, 1)).tolist(), strict=True))
        return report

    result = {m: summary(x) for m, x in zip(METHODS, values, strict=True)}
    result["delta"] = summary(values[0] - values[METHODS.index(winner)])
    result["corroboration"] = result["delta"]["calibrated_accuracy"]["low"] > 0
    result["unique_work"] = {
        k: sum(v[k] for v in accounting.values()) for k in next(iter(accounting.values()))
    }
    result.update(episodes=len(ids), unique_readers=get.cache_info().misses, winner=winner)
    return result


if __name__ == "__main__":
    report = native(load("evidence/selection.json")["winner"])
    save("results/external.json", report)
    save("results/external_reinvest.json", native(report["winner"], True))
    print("native comparison", report["delta"]["calibrated_accuracy"])
