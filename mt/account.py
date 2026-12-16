"""Validate run costs, exact shapes and stage totals against the frozen design."""

import argparse
from pathlib import Path

from .budget import DEV, QUERIES, REUSE, charge, plan
from .collect import location, verify
from .design import FAMILIES, METHODS, RUNS, SPLITS, key, program
from .format import digest, load, save
from .net import load_reader, macs
from .replay import independently_price, mixed_meter


def shapes(family):
    """Infer work independently from *loaded* checkpoint tensors."""
    net = load_reader(family)
    shapes = {k: list(v.shape) for k, v in net.named_parameters()}
    total = 0
    for name, p in net.named_parameters():
        if p.ndim == 2:
            total += p.numel() * (1 if name.startswith("read.") else 8)
    if family == "attention":
        total += 8 * 4 * 4
    if total != macs(family):
        raise ValueError("shape mismatch")
    return {"shapes": shapes, "unit": total}


def meter(complete=True):
    out = {}
    for i in range(RUNS):
        for method in METHODS:
            id = f"{i:02}-{method}"
            if method in ("raw", "idea"):
                r = {}
            else:
                path = Path("evidence/discovery") / (id + ".json")
                if not path.exists() or not load(path)["done"]:
                    if complete:
                        raise ValueError("missing " + id)
                    continue
                r = load(path)
                if r["program"] != program(method, i) or r["arm"] != method or r["run"] != i:
                    raise ValueError("identity mismatch")
            ledger = {}
            trials = len(r.get("trials", []))
            calls = len(r.get("calls", []))
            for model in FAMILIES:
                prices = plan(model, charge(r))
                if prices != independently_price(model, calls, trials):
                    raise ValueError("independent pricing disagreement")
                ledger[model] = prices
                if not 0 <= prices["remainder"] / prices["cap"] < 0.001:
                    raise ValueError("parity residual failed")
            out[id] = {"calls": calls, "trials": trials, "ledgers": ledger}
    return out


def reconcile(book):
    """Include each method's own development. Track physical re-use separately."""
    paths = {}
    rows = []
    for i in range(RUNS):
        for method in METHODS:
            id = f"{i:02}-{method}"
            ledgers = book[id]["ledgers"]
            d = ledgers["attention"]["discovery"]
            row = {
                "id": id,
                "method": method,
                "discovery": d,
                "development": 0,
                "practice": 0,
                "scoring": 0,
                "metered": 0,
                "cap": 0,
                "remainder": 0,
                "api_usd": 0,
            }
            for model in FAMILIES:
                plan0 = ledgers[model]
                k = key(model, method, i)
                for split, (families, count) in SPLITS.items():
                    ntasks = 0
                    for family in families:
                        path = location(split, k, family)
                        if path not in paths:
                            paths[path] = verify(path)
                        m = paths[path]
                        if (
                            m["model"] != model
                            or m["program"] != program(method, i)
                            or m["weights_sha"]
                            != digest(Path("weights", model + ".npz").read_bytes())
                            or m["family"] != family
                            or m["split"] != split
                            or m["blocks"] != count
                        ):
                            raise ValueError(f"identity error in {path}")
                        if m["predictions"] != m["tasks"] * (QUERIES + plan0["extra"]) or m[
                            "macs"
                        ] != m["predictions"] * macs(model):
                            raise ValueError(f"meter error in {path}")
                        ntasks += m["tasks"]
                        row["metered"] += m["macs"]
                        if split == "development":
                            row["development"] += m["macs"]
                        else:
                            practice = m["tasks"] * 16 * 8 * macs(model)
                            row["practice"] += practice
                            row["scoring"] += m["macs"] - practice
                    assert ntasks * 2 == (DEV if split == "development" else REUSE)
                row["cap"] += plan0["cap"] // 2
                row["remainder"] += plan0["remainder"] // 2
            row["total"] = row["discovery"] + row["metered"]
            row["residual_fraction"] = 1 - row["total"] / row["cap"]
            assert row["metered"] == row["development"] + row["practice"] + row["scoring"]
            assert row["total"] + row["remainder"] == row["cap"]
            assert 0 <= row["residual_fraction"] < 0.001
            independent = mixed_meter(book[id])
            for k in (
                "total",
                "cap",
                "discovery",
                "development",
                "practice",
                "scoring",
                "remainder",
            ):
                if row[k] != independent[k]:
                    raise ValueError(f"whole panel {k} differs for {id}")
            rows.append(row)
    physical = {
        k: sum(m[k] for m in paths.values())
        for k in ("cpu", "seconds", "macs", "tasks", "predictions", "api_usd")
    }
    return {
        "per_search": rows,
        "unique_recipient_runs": physical,
        "unique_files": len(paths),
        "shapes": {m: shapes(m) for m in FAMILIES},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    b = meter(complete=not a.partial)
    path = Path("evidence/meter.json")
    if path.is_file():
        for k, old in load(path).items():
            assert b[k] == old
    save(path, b)
    if not a.partial:
        save("evidence/costs.json", reconcile(b))
    print("priced", len(b), "matched method-by-discovery deployments")


if __name__ == "__main__":
    main()
