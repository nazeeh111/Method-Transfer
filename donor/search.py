"""Reproducible discovery. Run from the repository root with a local Qwen3 GGUF."""

import argparse
import hashlib
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from mt.format import load, rng, save, softmax
from mt.procedure import OPS, RAW, check

from .source import summary, trial

GGUF = "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa"
HEADER = [751632384, 28, 1024, 151936, 16, 8]
PROMPT = 448
TRIALS = 5
RUNS = 12
ARMS = ("transfer", "blind", "meta")


class Engine:
    def __init__(self):
        model = Path(os.environ["MT_GGUF"])
        with model.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != GGUF:
                raise ValueError("Unexpected checkpoint")
        with open("work/llama.log", "a") as log:
            self.pipe = subprocess.Popen(
                ["work/logits", str(model)],
                stdout=subprocess.PIPE,
                stdin=subprocess.PIPE,
                stderr=log,
            )
        self.header = list(map(int, self.pipe.stdout.readline().split()))
        if self.header != HEADER:
            raise ValueError(self.header)

    def __call__(self, prompt, uniforms):
        start = time.perf_counter()
        data = prompt.encode()
        self.pipe.stdin.write(f"{len(data)} {PROMPT}\n".encode() + data)
        self.pipe.stdin.flush()
        path = ""
        logits = []
        for u in uniforms:
            reply = self.pipe.stdout.readline().decode()
            if not reply or reply.startswith("overflow"):
                raise RuntimeError((reply, len(data), prompt))
            n, *row = reply.split()
            row = list(map(float, row))
            digit = sample(row, u)
            path += digit
            self.pipe.stdin.write((digit + "\n").encode())
            self.pipe.stdin.flush()
            logits.append(row)
        return {
            "input": int(n),
            "padded": PROMPT,
            "output": path,
            "logits": logits,
            "draws": uniforms,
            "prompt": prompt,
            "elapsed": time.perf_counter() - start,
        }

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait() != 0:
            raise RuntimeError("backend error")


def sample(logits, u):
    # Temperature on the permitted next tokens, without inspecting the outcome.
    p = softmax(np.asarray(logits, dtype=float) / 1.15)
    return str(1 + int(np.searchsorted(np.cumsum(p), u)))


def keybook(run):
    # A random bijection on each position removes a fixed preference for digit 1.
    g = rng("keybook", run)
    return ["".join(map(str, g.permutation(6) + 1)) for _ in range(4)]


def encode(code, keys):
    return "".join(str(k.index(c) + 1) for k, c in zip(keys, code, strict=True))


def decode(tokens, keys):
    return check("".join(k[int(c) - 1] for k, c in zip(keys, tokens, strict=True)))


def prompt(run, arm, step, history, parent):
    keys = keybook(run)
    lines = [
        (
            "Design how another fixed agent learns an unknown four-action task in 16 probes. "
            "Maximize early and final accuracy on new cases. A probe reveals four utilities. "
            "Only eight observations fit. Write exactly four digits, one per line of choices below."
        ),
        "Digits index choices starting from 1, left to right:",
    ]
    for name, ops, k in zip(("Probe", "Interpret", "Keep", "Read"), OPS, keys, strict=True):
        lines.append(
            name + " | " + " | ".join(str(i + 1) + " " + ops[int(j) - 1] for i, j in enumerate(k))
        )
    if arm == "meta":
        lines += [
            "Improve this parent. Its accuracy percentages at 0,1,2,4,8,16 probes and observed best actions:",
            encode(parent["program"], keys) + " : " + summary(parent),
        ]
    else:
        lines += [
            "Past trials. Accuracy percentages at 0,1,2,4,8,16 probes and observed best actions:"
            if arm == "transfer"
            else "Past proposals. No task interaction or scores available. Reconsider the choices."
        ]
        for h in history:
            lines.append(
                h["output"] + (" : " + summary(h["trial"]) if arm == "transfer" else " : untested")
            )
        lines += [
            "Submit your final best program."
            if step == TRIALS
            else "Design the next program to try."
        ]
    return (
        "<|im_start|>user\n"
        + "\n".join(lines)
        + " /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def discover(engine, root, run, arm):
    target = root / f"{run:02d}-{arm}.json"
    if target.is_file():
        blob = load(target)
        if blob["done"]:
            print("resumed", target, blob["program"], flush=True)
            return
    else:
        blob = {
            "run": run,
            "arm": arm,
            "done": False,
            "model_sha": GGUF,
            "header": engine.header,
            "keybook": keybook(run),
            "calls": [],
            "trials": [],
            "api_usd": 0,
            "host_cpu": 0.0,
            "wall": 0.0,
        }

    def evaluate(code, part, index):
        result = trial(code, run, part, index)
        blob["trials"].append(result)
        return result

    def validation(code):
        return [evaluate(code, "validation", idx)["weighted"] for idx in range(6)]

    while len(blob["calls"]) < TRIALS + 1:
        start = time.perf_counter()
        cpu = time.process_time()
        step = len(blob["calls"])
        parent = None
        if arm == "meta":
            if not step:
                blob["scores"] = {RAW: validation(RAW)}
                blob["experts"] = [RAW] * 6
            parent_id = int(rng("parent", run, step).integers(6))
            parent = evaluate(blob["experts"][parent_id], "search", step)
        u = rng("donor draws", run, step).random(4).tolist()
        call = engine(prompt(run, arm, step, blob["calls"], parent), u)
        code = call["program"] = decode(call["output"], blob["keybook"])
        if arm == "transfer" and step < TRIALS:
            call["trial"] = evaluate(code, "search", step)
        if arm == "meta":
            call["parent"] = parent
            call["trial"] = evaluate(code, "search", step)
            if call["trial"]["weighted"] > parent["weighted"]:
                if code not in blob["scores"]:
                    blob["scores"][code] = validation(code)
                for i, expert in enumerate(blob["experts"]):
                    if blob["scores"][code][i] > blob["scores"][expert][i]:
                        blob["experts"][i] = code
            call["experts"] = blob["experts"].copy()
        blob["calls"].append(call)
        blob["host_cpu"] += time.process_time() - cpu
        blob["wall"] += time.perf_counter() - start
        save(target, blob)
        print(target, step, code, call["input"], round(call["elapsed"], 3), flush=True)
    if arm == "meta":
        winner = max(blob["experts"], key=lambda p: sum(blob["scores"][p]))
    else:
        winner = blob["calls"][-1]["program"]
    blob.update(program=winner, done=True)
    save(target, blob)
    save(root.parent / "procedures" / target.name, check(winner))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=Path("evidence/discovery"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=RUNS)
    a = ap.parse_args()
    a.log.mkdir(exist_ok=True, parents=True)
    eng = Engine()
    try:
        for run in range(a.start, a.stop):
            for arm in ARMS:
                discover(eng, a.log, run, arm)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
