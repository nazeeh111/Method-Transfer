"""Score only after verifying the development lock. All output is deterministic."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .account import meter, reconcile
from .collect import location, verify
from .design import (
    FAMILIES,
    METHODS,
    RETENTION_BLOCKS,
    RUNS,
    SPLITS,
    key,
    program,
)
from .diagnostics import ROOT
from .format import AREA, canonical, digest, load, save
from .lock import select
from .stats import balance, contrast, gate, paired_thresholds, thresholds, uncertainty
from .worlds import TEST, bank

DEST = Path("results")


@lru_cache(None)
def reference(family):
    return bank("test", family, range(SPLITS["test"][1]))


@lru_cache(None)
def scored(tag, family, root=Path("evidence/rollouts")):
    dest = location("test", tag, family, root)
    log = verify(dest)
    pool, _real, independent, _queries, gold, _, _, alloc = reference(family)
    with np.load(dest, allow_pickle=False) as z:
        pred = z["actions"]
        assert np.array_equal(alloc, z["allocation"])
        assert pred.shape == (2, 256, 6, 32) and pred.max() < 4 and z["indices"].max() < 8
        assert log["verified_pairs"] == 64
        for a in [pred[1], z["indices"][1], pred[0, :, 0]]:
            g = a.reshape(64, 4, *a.shape[1:])
            assert (g == g[:, :1]).all()
        # Rebuild the visible parts of every control trace without a neural reader.
        ix = z["indices"][1]
        idx = (np.arange(256)[:, None], np.arange(16)[None, :], ix)
        visible = digest(
            pool[idx].tobytes() + independent[idx].tobytes() + ix.tobytes() + pred[1].tobytes()
        )
        curve = (pred == gold[None]).mean(-1).transpose(1, 0, 2).reshape(64, 4, 2, 6)
        assert (curve.mean(1)[:, 1] == 0.25).all() and (curve.mean(1)[:, 0, 0] == 0.25).all()
        return curve, (visible, log["control_sha"])


def load_curves():
    data = np.empty((len(METHODS), RUNS, len(FAMILIES), len(TEST), 64, 4, 2, 6))
    verified = {}
    for m, method in enumerate(METHODS):
        for i in range(RUNS):
            for r, model in enumerate(FAMILIES):
                tag = key(model, method, i)
                for j, family in enumerate(TEST):
                    curve, trace = scored(tag, family)
                    data[m, i, r, j] = curve
                    if verified.setdefault(tag, trace) != trace:
                        raise ValueError("control leaked a family or changed across matched blocks")
    save(
        DEST / "controls.json",
        {
            "verified": verified,
            "unique_policies": len(verified),
            "blocks": 64,
            "per_block": 16,
            "exact_control_accuracy": 0.25,
            "exact_cold_accuracy": 0.25,
        },
    )
    return data


def analyze_panel(data, winner):
    summaries = {}
    for m, method in enumerate(METHODS):
        x = data[m]
        means = x.mean((0, 1, 2, 3, 4))
        assert (means[1] == 0.25).all() and means[0, 0] == 0.25
        summaries[method] = {
            "curves": means.tolist(),
            "uncertainty": contrast(x),
            "thresholds": thresholds(x),
            "by_reader": {name: contrast(x[:, i : i + 1]) for i, name in enumerate(FAMILIES)},
            "by_family": {name: contrast(x[:, :, i : i + 1]) for i, name in enumerate(TEST)},
            "area_cells": (x[..., 0, :] @ AREA).mean((0, 3, 4)).tolist(),
            "final_no_gain": uncertainty((x[..., 0, -1] <= x[..., 0, 0]).mean((1, 2, 4)))[0],
            "programs": [program(method, k) for k in range(RUNS)],
        }
    comparisons = {}
    for m, method in enumerate(METHODS[1:], 1):
        dx = data[0] - data[m]
        est = contrast(dx)
        assert np.isclose(est["area"]["mean"], est["benefit"]["mean"], atol=1e-12)
        comparisons[method] = {
            "main": est,
            "pass_all": gate(est),
            "paired_thresholds": paired_thresholds(data[0], data[m]),
            "by_reader": {name: contrast(dx[:, i : i + 1]) for i, name in enumerate(FAMILIES)},
            "by_family": {name: contrast(dx[:, :, i : i + 1]) for i, name in enumerate(TEST)},
            "area_cells": (dx[..., 0, :] @ AREA).mean((0, 3, 4)).tolist(),
        }
    return {
        "methods": summaries,
        "reference": winner,
        "comparisons": comparisons,
        "supported": comparisons[winner]["pass_all"] and comparisons["blind"]["pass_all"],
    }


def costs_report(costs):
    rows = costs["per_search"]
    by = {}
    for method in METHODS:
        sample = [r for r in rows if r["method"] == method]
        by[method] = {
            k: float(np.mean([r[k] for r in sample]))
            for k in [
                "discovery",
                "development",
                "practice",
                "scoring",
                "total",
                "cap",
                "residual_fraction",
            ]
        }
        by[method]["upfront"] = by[method]["discovery"] + by[method]["development"]
        by[method]["per_use"] = (by[method]["practice"] + by[method]["scoring"]) / 4096
    for method, rec in by.items():
        d = by["transfer"]["upfront"] - rec["upfront"]
        r = by["transfer"]["per_use"] - rec["per_use"]
        rec["break_even"] = balance(d, r)
        rec["transfer_minus_arm"] = {str(h): d + h * r for h in (1, 128, 1024, 4096, 16384, 65536)}
    return by


def read_cross(winner):
    n = RETENTION_BLOCKS
    # Probe, reader procedure, discovery, model, family, block, action rotation, dose.
    values = np.zeros((2, 2, RUNS, len(FAMILIES), len(TEST), n, 4, 2), float)
    methods = [winner, "transfer"]
    mismatch = total = 0
    states = []
    costs = {}
    for u, probe in enumerate(methods):
        for v, interp in enumerate(methods):
            for i in range(RUNS):
                for r, model in enumerate(FAMILIES):
                    p = key(model, probe, i)
                    q = key(model, interp, i)
                    for j, family in enumerate(TEST):
                        path = ROOT / "cross" / (p + "__" + q) / (family + ".npz")
                        log = verify(path)
                        costs[str(path)] = log["macs"]
                        assert log["source_sha"] == verify(location("test", p, family))["sha256"]
                        truth = reference(family)[4][: 4 * n]
                        with np.load(path, allow_pickle=False) as z:
                            for index, k in enumerate(("actions", "single")):
                                values[u, v, i, r, j, :, :, index] = (
                                    (z[k] == truth).mean(-1) @ AREA
                                ).reshape(n, 4)
                            if u == v:
                                total += z["actions"].size
                                mismatch += log["diagonal_differences"]
                                states.append(log["max_abs_state"])
    out = {
        "action_differences": mismatch,
        "diagonal_decisions": total,
        "max_state_difference": max(states),
        "macs": sum(costs.values()),
    }
    for k, name in enumerate(("matched", "single")):
        c = values[..., k].mean((3, 4, 6))  # two by two by discovery by block
        diff = {
            "probe": c[1, 0] - c[0, 0],
            "interpreter": c[0, 1] - c[0, 0],
            "joint": c[1, 1] - c[0, 0],
            "interaction": c[1, 1] - c[0, 1] - c[1, 0] + c[0, 0],
        }
        out[name] = dict(
            matrix=c.mean((2, 3)).tolist(),
            **{label: uncertainty(x)[0] for label, x in diff.items()},
        )
    return out


def read_retention(winner):
    n = RETENTION_BLOCKS
    arms = list(dict.fromkeys(("transfer", winner)))
    curves = np.zeros((len(arms), RUNS, len(FAMILIES), len(TEST), n, 4, 3))
    costs = {}
    drift = []
    for a, method in enumerate(arms):
        for i in range(RUNS):
            for r, model in enumerate(FAMILIES):
                tag = key(model, method, i)
                for j, family in enumerate(TEST):
                    path = ROOT / "reset" / tag / (family + ".npz")
                    base = ROOT / "carry" / tag / (family + ".npz")
                    log, old = verify(path), verify(base)
                    assert log["reset_exact"] and log["source_sha"] == old["sha256"]
                    recorded = location("test", tag, family)
                    assert verify(recorded)["sha256"] == old["source_sha"]
                    with np.load(recorded, allow_pickle=False) as factual:
                        if old["state_before"] != digest(factual["memory"].tobytes()):
                            raise ValueError(
                                "retention did not start from the factual memory bytes"
                            )
                    drift.append(old["replay_max_abs_state"])
                    costs[str(path)] = log["macs"] + old["macs"]
                    truth = reference(family)[6][: 4 * n]
                    with np.load(path, allow_pickle=False) as z:
                        assert np.array_equal(z["clean"], old["immediate"])
                        for t, k in enumerate(("clean", "interference", "erased")):
                            curves[a, i, r, j, :, :, t] = (z[k] == truth).mean(-1).reshape(n, 4)
    out = {"max_state_difference": max(drift), "macs": sum(costs.values()), "reset_exact": True}
    x = curves.mean((2, 3, 5))
    for a, method in enumerate(arms):
        clean, interference, erased = np.moveaxis(x[a], -1, 0)
        assert (erased == 0.25).all()
        out[method] = {
            k: uncertainty(v)[0]
            for k, v in [
                ("immediate", clean),
                ("interference", interference),
                ("erased", erased),
                ("loss", clean - interference),
                ("retained", interference - erased),
            ]
        }
    out["contrast"] = uncertainty((x[0] - x[1])[..., 1])[0]
    return out


def main():
    lock = load("evidence/selection.json")
    if canonical(lock) != canonical(select()):
        raise RuntimeError("lock verification failed")
    winner = lock["winner"]
    costs = reconcile(meter())
    if canonical(costs) != canonical(load("evidence/costs.json")):
        raise RuntimeError("resource log discrepancy")
    data = load_curves()
    report = analyze_panel(data, winner)
    report["costs"] = costs_report(costs)
    report["original_reference"] = lock["original"]
    report["supported"] = (
        report["supported"] and report["comparisons"][lock["original"]]["pass_all"]
    )
    report["reader_support"] = {
        model: all(
            gate(report["comparisons"][m]["by_reader"][model])
            for m in (winner, lock["original"], "blind")
        )
        for model in FAMILIES
    }
    save(DEST / "primary.json", report)
    print("reference", winner, "supports transfer", report["supported"], flush=True)
    print(report["comparisons"][winner]["main"]["area"], flush=True)
    save(DEST / "cross.json", read_cross(winner))
    save(DEST / "retention.json", read_retention(winner))


if __name__ == "__main__":
    main()
