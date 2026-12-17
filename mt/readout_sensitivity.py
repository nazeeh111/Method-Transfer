"""Post-analysis extension of readout sensitivity to the complete matched panel.

No donor, added interactions, learned parameters or revised policy. Reuse
recorded probes to reconstruct raw and prototype memories. Evaluate every
prefix of the prediction ensemble up to the single-exam allocation. Keep
the earlier eight-block checks independently reproducible.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from . import sensitivity, terminal
from .budget import plan
from .collect import isolate, location, store, verify
from .design import FAMILIES, METHODS, RETENTION_BLOCKS, SPLITS, extra, key, program
from .format import ACT, AREA, BUDGETS, CASES, F, digest, load, pick, save
from .net import macs
from .procedure import empty, write
from .reader import Reader
from .stats import uncertainty
from .worlds import TEST, bank

N = SPLITS["test"][1]
BASE = Path("evidence/readout")
HORIZONS = (2048, 4096, 8192, 16384, 32768, 65536)


def file(m, method, f, k):
    return BASE / m / method / f / f"{k:02}.npz"


def count(m, method):
    full, part = terminal.dose(m, method)
    return full + bool(part)


def collect(reader, method, f):
    if method not in terminal.FIXED:
        raise ValueError("only fixed raw/prototype memory updates are supported")
    m = reader.family
    code = program(method, 0)
    source = location("test", key(m, method, 0), f)
    log = verify(source)
    with np.load(source, allow_pickle=False) as z:
        idx = z["indices"][0]
        recorded = z["memory"]
        earlier_x = z["x"]
        earlier_u = z["u"]
    pool, answers, _, exam = bank("test", f, range(N))[:4]
    mem = empty(len(idx))
    dummy = np.full((len(idx), ACT), 0.25, dtype=F)
    passes = count(m, method)
    for k in range(BUDGETS[-1] + 1):
        if k in BUDGETS:
            pos = file(m, method, f, k)
            state_sha = digest(mem.tobytes())
            if pos.is_file() and pos.with_suffix(".json").is_file():
                record = verify(pos)
                if (record["memory_sha"], record["source_sha"]) != (state_sha, log["sha256"]):
                    raise ValueError("changed memory or history")
            else:
                cpu = time.process_time()
                elapsed = time.perf_counter()
                actions, _ = sensitivity.prefixes(
                    reader, code, mem, exam[:, BUDGETS.index(k)], passes
                )
                info = {
                    "source_sha": log["sha256"],
                    "memory_sha": state_sha,
                    "model": m,
                    "method": method,
                    "family": f,
                    "probes": k,
                    "passes": passes,
                    "predictions": actions.size,
                    "api_usd": 0,
                    "macs": reader.cost * actions.size,
                    "seconds": time.perf_counter() - elapsed,
                    "cpu": time.process_time() - cpu,
                }
                store(pos, {"actions": actions}, info)
                print("saved", m, method, f, k, actions.size, round(info["cpu"], 3), flush=True)
        if k < BUDGETS[-1]:
            x = pick(pool[:, k], idx[:, k])
            u = pick(answers[:, k], idx[:, k])
            assert np.array_equal(x[: len(recorded)], earlier_x[:, k])
            assert np.array_equal(u[: len(recorded)], earlier_u[:, k])
            mem = write(code, mem, x, u, dummy)
    assert np.array_equal(mem[: len(recorded)], recorded)


def terminal_readout(actions, m, method):
    full, part = terminal.dose(m, method)
    a = actions[full - 1].copy()
    if part:
        a[:, :, :part] = actions[full, :, :, :part]
    return a


def load_batch(m, method, f):
    source = location("test", key(m, method, 0), f)
    sig = verify(source)["sha256"]
    rows = []
    for k in BUDGETS:
        dest = file(m, method, f, k)
        rec = verify(dest)
        assert (rec["model"], rec["method"], rec["family"], rec["probes"]) == (m, method, f, k)
        assert rec["source_sha"] == sig and rec["passes"] == count(m, method)
        with np.load(dest, allow_pickle=False) as z:
            v = z["actions"]
        assert v.shape == (count(m, method), 4 * N, CASES) and v.max() < ACT
        assert rec["predictions"] == v.size and rec["macs"] == macs(m) * v.size
        rows.append(v)
    actions = np.stack(rows, axis=2)
    with np.load(source, allow_pickle=False) as z:
        a = z["actions"][0]
    p = sensitivity.at_dose(actions, extra(m, method))
    e = sensitivity.location_sweep(m, method, f)
    verify(e)
    with np.load(e, allow_pickle=False) as z:
        earlier = z["predictions"]
    t = terminal.destination(m, method, f)
    verify(t)
    with np.load(t, allow_pickle=False) as z:
        single_exam = z["actions"]
    same = actions[: len(earlier), : 4 * RETENTION_BLOCKS]
    terminal_actions = terminal_readout(actions, m, method)[: 4 * RETENTION_BLOCKS]
    checks = {}
    for name, x, y in [
        ("primary", p, a),
        ("prefixes", same, earlier),
        ("terminal", terminal_actions, single_exam),
    ]:
        assert x.shape == y.shape
        checks[name] = {"compared": int(x.size), "differences": int(np.count_nonzero(x != y))}
    return actions, checks


def summarize(curves):
    from .analyze import reference

    target = curves[0, :, :, :, :, :, 0, :].mean((1, 2, 4))
    cpu = load("results/sensitivity.json")["cpu"]
    repeated = load("results/sensitivity_repeat.json")["cpu"]
    out = {"blocks": N, "transfer_area": float((target @ AREA).mean()), "checks": {}}
    for method in terminal.FIXED:
        schedule = {str(h): {m: plan(m, 0, h)["extra"] for m in FAMILIES} for h in HORIZONS}
        schedule.update(
            single={m: 0 for m in FAMILIES},
            cpu_calibrated=cpu[method]["extra_cpu_matched"],
            cpu_repeat=repeated[method]["extra_cpu_matched"],
            terminal={m: extra(m, method) for m in FAMILIES},
        )
        obs = {j: [] for j in schedule}
        for m in FAMILIES:
            for f in TEST:
                acts, checks = load_batch(m, method, f)
                out["checks"][f"{m}/{method}/{f}"] = checks
                gold = reference(f)[4]
                for tag, option in schedule.items():
                    pred = (
                        terminal_readout(acts, m, method)
                        if tag == "terminal"
                        else sensitivity.at_dose(acts, option[m])
                    )
                    obs[tag].append((gold == pred).mean(-1).reshape(N, 4, len(BUDGETS)).mean(1))
        out[method] = {}
        for tag, rows in obs.items():
            baseline = np.stack(rows).mean(0)
            delta = target - baseline[None]
            area = delta @ AREA
            out[method][tag] = {
                "area": float((baseline @ AREA).mean()),
                "extra": schedule[tag],
                "delta": uncertainty(area)[0],
                "first_eight": float(area[:, :RETENTION_BLOCKS].mean()),
                "remaining": float(area[:, RETENTION_BLOCKS:].mean()),
                "by_budget": uncertainty(delta),
            }
        actual = curves[METHODS.index(method), :, :, :, :, :, 0, :].mean((1, 2, 4))
        out[method]["primary_area"] = float((actual @ AREA).mean())
    out["totals"] = {
        k: {
            field: sum(check[k][field] for check in out["checks"].values())
            for field in ("compared", "differences")
        }
        for k in ("primary", "prefixes", "terminal")
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FAMILIES, nargs="+", default=FAMILIES)
    parser.add_argument("--method", choices=terminal.FIXED, nargs="+", default=terminal.FIXED)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        from .analyze import load_curves
        from .lock import select

        assert select() == load("evidence/selection.json")
        save("results/readout.json", summarize(load_curves()))
        return
    isolate()
    for m in args.model:
        reader = Reader(m)
        for method in args.method:
            for fam in TEST:
                collect(reader, method, fam)


if __name__ == "__main__":
    main()
