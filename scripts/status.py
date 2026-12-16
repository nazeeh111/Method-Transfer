"""Inventory checkpoint coverage without opening held-out answers or scores."""

import json
from collections import defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def inventory(directory=Path("evidence")):
    cfg = read(Path("splits.json"))
    labels = ["transfer", "blind", "meta", "meta4"]
    ready = defaultdict(list)
    missing = []
    pending = []
    emitted = {}
    calls = 0
    discovered = 0
    for k in range(cfg["runs"]):
        for method in labels:
            stem = f"{k:02}-{method}.json"
            name = directory / "discovery" / stem
            export = directory / "procedures" / stem
            if not name.is_file():
                missing.append(stem[:-5])
                continue
            run = read(name)
            calls += len(run["calls"])
            if not (run["done"] and export.exists()):
                pending.append(f"{stem[:-5]} at {len(run['calls'])}/6")
                continue
            assert len(run["calls"]) == 6 and run["program"] == read(export)
            ready[method].append(k)
            discovered += 1
            emitted[k, method] = run["program"]
    registered = set()
    for k in range(cfg["runs"]):
        for method, c in [("raw", "1111"), ("idea", "idea")]:
            emitted[k, method] = c
    for (k, method), code in emitted.items():
        for m in cfg["models"]:
            bonus = cfg["extras"][m].get(method, 0)
            registered.add((m, code, bonus))
    totals = {}
    for split, (families, count) in cfg["splits"].items():
        expected = []
        for m, code, bonus in sorted(registered):
            for fam in families:
                path = directory / "rollouts" / split / f"{m}-{code}-{bonus}" / (fam + ".npz")
                expected.append(path)
        complete = [p for p in expected if p.is_file() and p.with_suffix(".json").is_file()]
        totals[split] = (len(complete), len(expected))
    expected_native = {directory / "native" / f"{m}-{code}.json" for m, code, _ in registered}
    return {
        "calls": calls,
        "quota": len(labels) * cfg["runs"] * 6,
        "procedures": discovered,
        "complete_groups": sorted(set.intersection(*(set(ready[m]) for m in labels))),
        "next": pending,
        "unstarted": len(missing),
        "receipts_for_exported_programs": totals,
        "native": (sum(p.is_file() for p in expected_native), len(expected_native)),
        "comparison_locked": (directory / "selection.json").exists(),
    }


if __name__ == "__main__":
    result = inventory()
    print(json.dumps(result, indent=2))
