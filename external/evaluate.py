"""Run the public AdaExploreBench environment and metrics without API calls.

The environment and episode are evaluator-private. The player gets task_spec,
accepted probe feedback and the pending cases only. It voluntarily discards
the returned action utilities, as permitted under the default branch.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml
from protocol.constraints import constraint_violations
from runtime.environment import BenchmarkEnvironment
from runtime.metrics import episode_metrics
from runtime.runner import _artifact

from mt.collect import isolate
from mt.design import EXTERNAL_GIT, FAMILIES, METHODS, RUNS, extra, program
from mt.format import F, canonical, digest, load, pick, rng, save, softmax
from mt.procedure import check, choose, empty, write
from mt.reader import Reader

METRICS = (
    "action_accuracy",
    "calibrated_accuracy",
    "dynamic_post_rule_accuracy",
    "partial_credit_accuracy",
    "partial_credit_random_baseline",
    "mean_utility",
    "mean_regret",
    "cumulative_utility",
    "action_case_count",
    "probe_count",
    "completion_rate",
    "invalid_calls",
)


class Interface:
    """Pure numeric adapter. No task keys, rule fields or evaluation histories."""

    def __init__(self, spec):
        self.schema = spec["raw_field_schema"]
        self.constraints = spec["feasibility_constraints"]
        self.actions = [a["action_id"] for a in spec["actions"]]
        if len(self.schema) != 8 or len(self.actions) != 4:
            raise ValueError("unexpected adapter dimensions")

    def vector(self, row):
        items = []
        for k, meta in self.schema.items():
            lo, hi = meta["minimum"], meta["maximum"]
            items.append(2 * (row[k] - lo) / (hi - lo) - 1)
        return items

    def candidates(self, batch):
        # Draw only from publicly advertised domains. Reject infeasible combinations.
        g = rng("ada-probe", list(self.schema), batch)
        rows = []
        for _ in range(2048):
            row = {}
            for key, meta in self.schema.items():
                a, b = meta["typical_range"]
                if meta["type"] == "integer":
                    row[key] = int(g.integers(int(np.ceil(a)), int(np.floor(b)) + 1))
                else:
                    row[key] = round(float(g.uniform(a, b)), 2)
            if not constraint_violations(self.constraints, row):
                rows.append(row)
                if len(rows) == 8:
                    return rows
        raise ValueError("no feasible candidate set")

    def feedback(self, reply):
        # A common, fixed softmax maps signed, rounded native utilities to the simplex.
        u = reply["results"][0]["utilities"]
        return softmax(np.array([u[k] for k in self.actions], dtype=F) * 2)

    def questions(self, batch):
        return [self.vector(case["raw_values"]) for case in batch["cases"]]

    def submit(self, batch, acts):
        return {
            "batch_id": batch["batch_id"],
            "actions": {
                c["context_id"]: self.actions[a] for c, a in zip(batch["cases"], acts, strict=True)
            },
        }


class Game:
    def __init__(self, episode, cfg):
        b = cfg["branches"]["flip_50"]
        self.episode = episode
        self.env = BenchmarkEnvironment(
            episode,
            interaction_policy=cfg["interaction"],
            condition="dynamic" if b["rule_change"] else "static",
            sampling_branch=b["sampling"],
            history_policy=b["history_policy"],
            enable_probe_skip=b["enable_probe_skip"],
            least_probe_count=b["least_probe_count"],
        )
        self.trace = []

    def execute(self, tool, arguments):
        reply = self.env.execute(tool, arguments)
        self.trace.append(
            {
                "interaction": self.env.interactions_used,
                "response": {"tool": tool, "arguments": arguments},
                "result": reply,
            }
        )
        return reply

    def finish(self):
        if not self.env.done:
            raise RuntimeError("incomplete episode")
        a = _artifact(self.episode, self.env, run_success=True, trace=self.trace)
        metrics = episode_metrics(a)
        if not (
            metrics["invalid_calls"] == 0
            and metrics["completion_rate"] == 1
            and metrics["action_case_count"] == 96
            and metrics["probe_count"] == 12
        ):
            raise ValueError("unexpected native utilization")
        return {k: metrics[k] for k in METRICS}


def evaluate(reader, code, suite, cfg, bonus=0):
    check(code)
    start = time.perf_counter()
    cpu = time.process_time()
    calls = reader.calls
    games = [Game(ep, cfg) for ep in suite]
    adapters = [Interface(g.env.task_spec()) for g in games]
    mem = empty(len(games))
    choices, decisions = [], []
    for t in range(12):
        options = [a.candidates(t) for a in adapters]
        pools = np.array(
            [[a.vector(r) for r in rows] for a, rows in zip(adapters, options, strict=True)],
            dtype=F,
        )
        pred = reader(code, mem, pools)
        idx = choose(code, mem, pools, pred)
        response = [
            g.execute("probe_batch", {"probes": [{"values": rows[j]}]})
            for g, rows, j in zip(games, options, idx, strict=True)
        ]
        utilities = np.stack([a.feedback(r) for a, r in zip(adapters, response, strict=True)])
        mem = write(code, mem, pick(pools, idx), utilities, pick(pred, idx))
        pending = [r["pending_action_batch"] for r in response]
        cases = np.array(
            [a.questions(batch) for a, batch in zip(adapters, pending, strict=True)], dtype=F
        )
        # Optional secondary deployment at the primary reuse horizon.
        # Never buy extra interactions or use evaluation feedback for updates.
        units = bonus // 12 + int(t < bonus % 12)
        whole, part = divmod(units, 8)
        acts = reader(code, mem, cases, 1 + whole, part).argmax(-1)
        for g, a, batch, act in zip(games, adapters, pending, acts, strict=True):
            g.execute("submit_action_batch", a.submit(batch, act))
        decisions.append(acts)
        choices.append(idx)
    rows = []
    for j, g in enumerate(games):
        ep = g.episode
        rows.append(
            {
                "id": ep["episode_id"],
                "domain": ep["provenance"]["domain"],
                "family": ep["evaluation"]["rule_family"],
                "metrics": g.finish(),
                "probes": np.stack(choices)[:, j].tolist(),
                "actions": np.stack(decisions)[:, j].tolist(),
            }
        )
    return {
        "episodes": rows,
        "model": reader.family,
        "program": code,
        "predictions": reader.calls - calls,
        "macs": (reader.calls - calls) * reader.cost,
        "api_usd": 0,
        "upstream": EXTERNAL_GIT,
        "seconds": time.perf_counter() - start,
        "cpu": time.process_time() - cpu,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("work/independent"))
    p.add_argument("--config", type=Path, default=Path("work/ada/configs/runtime/default.yaml"))
    p.add_argument("--output", type=Path, default=Path("evidence/native"))
    p.add_argument("--model", choices=FAMILIES, nargs="+", default=FAMILIES)
    p.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--available", action="store_true")
    p.add_argument("--reinvest", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.reinvest:
        a.method = ["raw", "idea"]
        a.output = a.output.parent / (a.output.name + "_reinvest")
    isolate()
    cfg = yaml.safe_load(a.config.read_text())
    paths = sorted(a.data.glob("*.episode"))[: a.limit]
    if not paths:
        raise ValueError("no upstream episodes")
    suite = [load(f) for f in paths]
    checksum = digest(canonical([digest(f.read_bytes()) for f in paths]))
    for model in a.model:
        reader = Reader(model)
        seen = set()
        for i in range(RUNS):
            for method in a.method:
                try:
                    code = program(method, i)
                except FileNotFoundError:
                    if a.available:
                        continue
                    raise
                if code in seen:
                    continue
                seen.add(code)
                target = a.output / f"{model}-{code}.json"
                if target.exists():
                    assert load(target)["input_sha"] == checksum
                    continue
                bonus = extra(model, method) if a.reinvest else 0
                rec = evaluate(reader, code, suite, cfg, bonus)
                if a.reinvest:
                    rec["bonus"] = bonus
                assert rec["predictions"] == len(suite) * (192 + bonus)
                rec["input_sha"] = checksum
                save(target, rec)
                print("done", target, len(suite), round(rec["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
