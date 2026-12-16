"""Aggregate native numerical scores, preserving discovery and task pairing."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .budget import DEV, LIMIT, QUERIES, REUSE
from .design import EXTERNAL_GIT, FAMILIES, METHODS, RUNS, extra, program
from .format import load, save
from .net import macs
from .stats import DRAWS, SEED, uncertainty

METRICS = (
    "calibrated_accuracy",
    "action_accuracy",
    "dynamic_post_rule_accuracy",
    "partial_credit_accuracy",
    "mean_utility",
    "mean_regret",
    "cumulative_utility",
)


def native_charge(meter, reinvest):
    """Project native readout to the frozen horizon, preserving original development.

    Each of twelve windows uses eight candidate and eight action predictions.
    This projection is separate from the count of episodes actually evaluated.
    """
    workload = 12 * (8 + 8)
    cap = LIMIT + sum(macs(m) for m in FAMILIES) * (REUSE * workload + DEV * QUERIES) // 2
    rows = []
    for name, record in meter.items():
        method = name.split("-", 1)[1]
        costs = record["ledgers"]
        upfront = costs["attention"]["discovery"]
        assert costs["gru"]["discovery"] == upfront
        development = sum(y["development"] for y in costs.values()) // 2
        practice = sum(macs(m) for m in FAMILIES) * REUSE * 96 // 2
        scoring = 0
        for m in FAMILIES:
            bonus = extra(m, method) if reinvest else 0
            scoring += REUSE // 2 * macs(m) * (96 + bonus)
        total = upfront + development + practice + scoring
        assert total <= cap
        if reinvest:
            assert (cap - total) / cap < 0.001
            # Difference from the primary panel is precisely 128 fewer inputs
            # on each of the H projected native deployments.
            original = sum(y["total"] for y in costs.values()) // 2
            assert original - total == (QUERIES - workload) * REUSE // 2 * sum(
                macs(m) for m in FAMILIES
            )
        rows.append(
            {
                "id": name,
                "discovery": upfront,
                "development": development,
                "practice": practice,
                "scoring": scoring,
                "total": total,
                "remainder": cap - total,
                "residual_fraction": 1 - total / cap,
            }
        )
    return {
        "horizon": REUSE,
        "cap": cap,
        "reinvest": reinvest,
        "rows": rows,
        "worst_gap": max(r["residual_fraction"] for r in rows),
    }


def crossed_sensitivity(delta, labels):
    """Treat domains and rule families as separate sampled factors.

    Preserve the two episodes of each cell and both readers as a block. The
    primary interval instead resamples intact domain-by-rule cells.
    """
    pairs = [label.split("/") for label in labels]
    domains = sorted({d for d, _ in pairs})
    rules = sorted({r for _, r in pairs})
    if pairs != [[d, r] for d in domains for r in rules] or delta.shape[1] != len(labels):
        raise ValueError("expected a complete ordered crossing of domains and rules")
    array = delta.reshape(len(delta), len(domains), len(rules))
    g = np.random.default_rng(SEED + 2)
    w = [g.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n for n in array.shape]
    values = np.einsum("ijr,bi,bj,br->b", array, *w, optimize=True)
    return {
        "mean": float(array.mean()),
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
        "domains": domains,
        "rules": rules,
        "draws": DRAWS,
    }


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
        assert data["macs"] == data["predictions"] * macs(m) and data["api_usd"] == 0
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
    delta = values[0] - values[METHODS.index(winner)]
    result["delta"] = summary(delta)
    result["domain_rule_sensitivity"] = crossed_sensitivity(delta[..., 0].mean(1), labels)
    assert np.isclose(
        result["domain_rule_sensitivity"]["mean"], result["delta"]["calibrated_accuracy"]["mean"]
    )
    result["corroboration"] = result["delta"]["calibrated_accuracy"]["low"] > 0
    result["unique_work"] = {
        k: sum(v[k] for v in accounting.values()) for k in next(iter(accounting.values()))
    }
    result["projection"] = native_charge(load("evidence/meter.json"), reinvest)
    result.update(episodes=len(ids), unique_readers=get.cache_info().misses, winner=winner)
    return result


if __name__ == "__main__":
    report = native(load("evidence/selection.json")["winner"])
    save("results/external.json", report)
    save("results/external_reinvest.json", native(report["winner"], True))
    print("native comparison", report["delta"]["calibrated_accuracy"])
