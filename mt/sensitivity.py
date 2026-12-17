"""Secondary sensitivity on a fixed eighth of the matched blocks.

Save counterfactual predictions before scoring. Diagnostic-only. Tables from
the primary design always use the exact saved deployments, never this sweep.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch as t

from .budget import DEV, REUSE, doses, plan
from .collect import isolate, location, store, verify
from .design import METHODS, RETENTION_BLOCKS, RUNS, SPLITS, extra, key, program
from .diagnostics import captured, validate_history
from .format import ACT, AREA, BUDGETS, CASES, DIM, F, load, save
from .net import FAMILIES
from .procedure import empty, view, write
from .reader import Reader
from .stats import uncertainty
from .worlds import TEST, bank

MANY = 24
OUT = Path("evidence/sweep")


@t.inference_mode()
def prefixes(reader, code, mem, x, passes=MANY):
    """Every prefix, including the single-pass condition. No adaptive stopping."""
    z = view(code, mem, x)
    b, n = x.shape[:2]
    scores = np.zeros((b, n, ACT), np.float64)
    actions = []
    seconds = []
    for j in range(passes):
        start = time.process_time()
        if j:
            feat, sign, a, inv = reader.transform(j)
            rows = np.concatenate((z[..., feat] * sign, z[..., DIM + a]), -1)
            q = x[..., feat] * sign
        else:
            rows, q = z, x
        rows = t.from_numpy(np.ascontiguousarray(rows.reshape(b * n, 8, 12)))
        q = t.from_numpy(np.ascontiguousarray(q.reshape(b * n, DIM)))
        out = reader.net(rows, q).softmax(-1).numpy().reshape(b, n, ACT)
        scores += out[..., inv] if j else out
        actions.append((scores / (j + 1)).astype(F).argmax(-1).astype(np.uint8))
        seconds.append(time.process_time() - start)
    return np.stack(actions), seconds


def at_dose(actions, surplus):
    out = []
    for j, (full, part) in enumerate(doses(surplus)):
        a = actions[full - 1, :, j].copy()
        if part:
            a[:, :part] = actions[full, :, j, :part]
        out.append(a)
    return np.stack(out, axis=1)


def location_sweep(m, method, f):
    return OUT / m / method / (f + ".npz")


def run(reader, method, family):
    m = reader.family
    dest = location_sweep(m, method, family)
    if dest.exists() and dest.with_suffix(".json").exists():
        verify(dest)
        return
    cpu = time.process_time()
    wall = time.perf_counter()
    code = program(method, 0)
    # No model prediction enters the RAW or IDEA memory update. Recover it
    # exactly from the recorded observations and verify the bytes at step 16.
    hist, indices, acts, base, dig = captured(m, method, 0, family)
    data = bank("test", family, range(RETENTION_BLOCKS))
    validate_history(data, indices, hist)
    mem = empty(len(indices))
    pred = np.full((len(mem), ACT), 0.25, dtype=F)
    decisions = []
    seconds = []
    for i in range(17):
        if i in BUDGETS:
            ac, ts = prefixes(reader, code, mem, data[3][:, BUDGETS.index(i)])
            decisions.append(ac)
            seconds.append(ts)
        if i < 16:
            mem = write(code, mem, hist.inputs[:, i], hist.utilities[:, i], pred)
    assert np.array_equal(mem, base)
    decisions = np.stack(decisions, axis=2)
    mismatch = int(np.count_nonzero(acts != at_dose(decisions, extra(m, method))))
    queries = decisions.size
    info = {
        "model": m,
        "method": method,
        "blocks": RETENTION_BLOCKS,
        "family": family,
        "source_sha": dig,
        "predictions": queries,
        "macs": queries * reader.cost,
        "api_usd": 0,
        "seconds": time.perf_counter() - wall,
        "cpu": time.process_time() - cpu,
        "one_increment_cpu": np.mean(np.asarray(seconds)[:, 1:]).item() / (CASES * len(mem)),
        "different_from_primary": mismatch,
        "compared": acts.size,
    }
    store(dest, {"predictions": decisions}, info)
    print("prefixes", m, method, family, queries, "differences", mismatch, flush=True)


def cpu_costs(file="evidence/backend.json"):
    """Host-specific marginal compute. Not a billing estimate."""
    calibration = load(file)
    clock = calibration["fresh_child_cpu"]
    out = {}
    for method in METHODS:
        cost = []
        for i in range(RUNS):
            c = 0.0
            if method not in ("raw", "idea"):
                c = clock + load(f"evidence/discovery/{i:02}-{method}.json")["host_cpu"]
            for m in FAMILIES:
                tag = key(m, method, i)
                for split, (families, n) in SPLITS.items():
                    for f in families:
                        c += verify(location(split, tag, f))["cpu"]
            cost.append(float(c))
        out[method] = {"mean_cpu": float(np.mean(cost)), "cpu_by_run": cost}
    return out


def summarize(calibration="evidence/backend.json", output="results/sensitivity.json"):
    # Doses are picked from costs alone before opening any sensitivity response.
    cpu = cpu_costs(calibration)
    target = cpu["transfer"]["mean_cpu"]
    info = {
        "cpu": cpu,
        "trials": RETENTION_BLOCKS,
        "calibration": calibration,
        "backend_cpu": load(calibration)["fresh_child_cpu"],
    }
    for method in ("raw", "idea"):
        records = [verify(location_sweep(m, method, f)) for m in FAMILIES for f in TEST]
        slope = float(np.mean([r["one_increment_cpu"] for r in records])) * (REUSE + DEV)
        change = int(np.floor((target - cpu[method]["mean_cpu"]) / slope))
        who = {
            m: int(np.clip(extra(m, method) + change, 0, (MANY - 1) * CASES * 6)) for m in FAMILIES
        }
        cpu[method].update(
            extra_cpu_matched=who,
            slope=slope,
            estimated=cpu[method]["mean_cpu"]
            + slope * np.mean([who[m] - extra(m, method) for m in FAMILIES]),
            probe_replay_differences=sum(r["different_from_primary"] for r in records),
            probe_replay_total=sum(r["compared"] for r in records),
        )
        cpu[method]["residual_fraction"] = 1 - cpu[method]["estimated"] / target
        cpu[method]["clipped"] = any(who[m] != extra(m, method) + change for m in FAMILIES)
    from .analyze import reference, scored

    target_curve = np.stack(
        [
            np.stack(
                [
                    np.stack(
                        [
                            scored(key(m, "transfer", i), f)[0][:RETENTION_BLOCKS, :, 0, :]
                            for f in TEST
                        ]
                    )
                    for m in FAMILIES
                ]
            )
            for i in range(RUNS)
        ]
    )
    target_values = (target_curve @ AREA).mean((1, 2, 4))
    for method in ("raw", "idea"):
        sweeps = {}
        for m in FAMILIES:
            for f in TEST:
                with np.load(location_sweep(m, method, f), allow_pickle=False) as z:
                    sweeps[m, f] = z["predictions"]

        def compare(dose, sweeps=sweeps):
            tables = []
            for m in FAMILIES:
                for f in TEST:
                    gold = reference(f)[4][: 4 * RETENTION_BLOCKS]
                    pred = at_dose(sweeps[m, f], dose[m])
                    tables.append(
                        ((gold == pred).mean(-1) @ AREA).reshape(RETENTION_BLOCKS, 4).mean(-1)
                    )
            baseline = np.stack(tables).mean(0)
            return {
                "area": float(baseline.mean()),
                "extra": dose,
                "delta": uncertainty(target_values - baseline[None])[0],
            }

        report = {
            "cpu_calibrated": compare(cpu[method]["extra_cpu_matched"]),
            "single": compare({m: 0 for m in FAMILIES}),
        }
        for h in [2048, 4096, 8192, 16384, 32768, 65536]:
            report[str(h)] = compare({m: plan(m, 0, h)["extra"] for m in FAMILIES})
        info[method] = report
    info["transfer_area"] = float(target_values.mean())
    save(output, info)


def both_calibrations():
    summarize()
    summarize("evidence/backend_repeat.json", "results/sensitivity_repeat.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--available", action="store_true")
    a = ap.parse_args()
    if a.score:
        if not Path("evidence/selection.json").is_file():
            raise RuntimeError("development must be locked first")
        both_calibrations()
    else:
        isolate()
        for m in FAMILIES:
            reader = Reader(m)
            for method in ("raw", "idea"):
                for f in TEST:
                    if (
                        a.available
                        and not location("test", key(m, method, 0), f).with_suffix(".json").exists()
                    ):
                        continue
                    run(reader, method, f)
