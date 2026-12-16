"""The single-expert variant from Lou et al., 2604.00830v4, Algorithm 2."""

import argparse
import time
from pathlib import Path

import numpy as np

from mt.format import load, rng, save
from mt.procedure import RAW

from .search import GGUF, RUNS, Engine, decode, keybook, prompt
from .source import trial

ARM = "meta4"
FACTS = (
    "best accuracy checkpoint",
    "largest gain ending at checkpoint",
    "dominant label (1 to 4, 5 for tie, 6 for unclear)",
    "checkpoint most in need of improvement",
)


def extract(parent, run):
    rows = " ".join(str(i + 1) for i, j in parent["probes"])
    labels = " ".join(str(j + 1) for i, j in parent["probes"])
    return (
        "<|im_start|>user\nRead a practice trajectory and extract facts for another agent. "
        "Report exactly four digits, each from 1 to 6. Number checkpoints 1 to 6 in order. "
        "The learner made 16 probes. Each probe showed utilities for four actions.\n"
        f"Choices from eight candidates: {rows}\nBest action labels: {labels}\n"
        f"Correct out of 32 at 0,1,2,4,8,16 probes: {parent['count']}\n"
        "Output the following facts in order. "
        + ". ".join(FACTS)
        + ". /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def propose(parent, run, facts):
    text = prompt(run, "meta", 0, [], parent)
    report = "\nExtracted observations (may be mistaken):\n" + "\n".join(
        f"{k}: {v}" for k, v in zip(FACTS, facts, strict=True)
    )
    return text.replace(
        " /no_think",
        report + "\nUse these and the trajectory to improve the four instructions. /no_think",
    )


def bis(old, new, history):
    """Use pre-update score history, falling back to the current pair at zero variance."""
    pair = np.array([old, new], dtype=float)
    sd = np.std(history, axis=0) if history else np.zeros(len(old))
    sd = np.where(sd > 0, sd, pair.std(axis=0))
    delta = (pair[1] - pair[0]) / np.where(sd > 0, sd, 1)
    return float(delta.mean())


def search(engine, root, run):
    path = root / f"{run:02}-{ARM}.json"
    if path.exists():
        log = load(path)
    else:
        log = {
            "run": run,
            "arm": ARM,
            "done": False,
            "model_sha": GGUF,
            "header": engine.header,
            "keybook": keybook(run),
            "calls": [],
            "trials": [],
            "api_usd": 0,
            "host_cpu": 0.0,
            "wall": 0.0,
            "expert": RAW,
            "history": [],
            "selection": [],
        }

    def evaluate(code, part, i):
        r = trial(code, run, part, i)
        log["trials"].append(r)
        return r

    while len(log["calls"]) < 6:
        start = time.perf_counter()
        cpu = time.process_time()
        j = len(log["calls"])
        step = j // 2
        u = rng("donor draws", run, j).random(4).tolist()
        if j % 2 == 0:
            parent = evaluate(log["expert"], "search", step)
            call = engine(extract(parent, run), u)
            call.update(stage="facts", parent=parent)
        else:
            prev = log["calls"][-1]
            call = engine(propose(prev["parent"], run, prev["output"]), u)
            code = decode(call["output"], log["keybook"])
            call.update(stage="propose", program=code)
            old, new = [], []
            for i in range(6):
                old.append(evaluate(log["expert"], "validation", i)["weighted"])
                new.append(evaluate(code, "validation", i)["weighted"])
            score = bis(old, new, log["history"])
            log["selection"].append(
                {
                    "incumbent": log["expert"],
                    "candidate": code,
                    "old": old,
                    "new": new,
                    "bis": score,
                }
            )
            log["history"].extend([old, new])
            if score > 0:
                log["expert"] = code
        log["calls"].append(call)
        log["wall"] += time.perf_counter() - start
        log["host_cpu"] += time.process_time() - cpu
        save(path, log)
        print(
            path,
            j,
            call["stage"],
            call["output"],
            call["input"],
            round(call["elapsed"], 3),
            flush=True,
        )
    log.update(done=True, program=log["expert"])
    save(path, log)
    save(root.parent / "procedures" / path.name, log["expert"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=RUNS)
    opt = p.parse_args()
    root = Path("evidence/discovery")
    root.mkdir(parents=True, exist_ok=True)
    engine = Engine()
    try:
        for i in range(opt.start, opt.stop):
            search(engine, root, i)
    finally:
        engine.close()
