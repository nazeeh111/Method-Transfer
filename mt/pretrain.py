"""Independent prior for both recipients. None of the task generators are imported."""

import os
import time
from pathlib import Path

import numpy as np
import torch as t

from .format import ACT, DIM, SLOTS, digest, load, save
from .net import FAMILIES, macs, make

STEPS = 2400
BATCH = 256


def batch(n):
    # Draw four independent stationary random Fourier series on the cube.
    a = t.rand(n, SLOTS + 1, DIM) * 2 - 1
    frequency = t.randn(n, DIM, 32) * (0.12 + 0.7 * t.rand(n, 1, 1))
    features = (a @ frequency + 6.2831853 * t.rand(n, 1, 32)).cos()
    value = (features @ t.randn(n, 32, ACT)) * 0.25
    y = (value * (0.7 + 3.3 * t.rand(n, 1, 1))).softmax(-1)
    hard = t.nn.functional.one_hot(y.argmax(-1), ACT).float()
    y = t.where(t.rand(n, 1, 1) < 0.25, hard, y)
    seen = t.arange(SLOTS)[None, :] >= t.randint(0, SLOTS, (n, 1))
    rows = t.cat((a[:, :-1], y[:, :-1]), -1) * seen[..., None]
    return rows, a[:, -1], value[:, -1].argmax(-1)


def train(family, seed):
    path = Path("weights") / family
    path.parent.mkdir(exist_ok=True)
    file = path.with_suffix(".npz")
    if file.exists() and path.with_suffix(".json").exists():
        assert digest(file.read_bytes()) == load(path.with_suffix(".json"))["sha256"]
        print("frozen", family, flush=True)
        return
    t.manual_seed(seed)
    learner = make(family)
    opt = t.optim.AdamW(learner.parameters(), lr=0.003)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00015)
    log = []
    checkpoint = Path("work") / (family + ".pt")
    if checkpoint.exists():
        state = t.load(checkpoint, weights_only=True)
        learner.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        t.set_rng_state(state["rng"])
        log = state["log"]
    start = time.perf_counter()
    cpu = time.process_time()
    elapsed = log[-1]["seconds"] if log else 0
    spent = log[-1]["cpu"] if log else 0
    for i in range(log[-1]["step"] if log else 0, STEPS):
        rows, q, target = batch(BATCH)
        opt.zero_grad(set_to_none=True)
        loss = t.nn.functional.cross_entropy(learner(rows, q), target)
        loss.backward()
        t.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
        opt.step()
        sched.step()
        if (i + 1) % 200 == 0:
            with t.no_grad():
                m, x, labels = batch(2048)
                pred = learner(m, x)
                acc = (pred.argmax(-1) == labels).float().mean().item()
            log.append(
                {
                    "step": i + 1,
                    "loss": loss.item(),
                    "prior_accuracy": acc,
                    "seconds": time.perf_counter() - start + elapsed,
                    "cpu": time.process_time() - cpu + spent,
                }
            )
            print(family, log[-1], flush=True)
            tmp = checkpoint.with_suffix(".tmp")
            t.save(
                {
                    "net": learner.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "rng": t.get_rng_state(),
                    "log": log,
                },
                tmp,
            )
            os.replace(tmp, checkpoint)
    np.savez(file, **{k: v.detach().numpy() for k, v in learner.state_dict().items()})
    save(
        path.with_suffix(".json"),
        {
            "seed": seed,
            "steps": STEPS,
            "batch": BATCH,
            "parameters": sum(p.numel() for p in learner.parameters()),
            "torch": t.__version__,
            "sha256": digest(file.read_bytes()),
            "history": log,
            "macs": macs(family),
            "api_usd": 0,
        },
    )


if __name__ == "__main__":
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    Path("work").mkdir(exist_ok=True)
    for i, name in enumerate(FAMILIES):
        train(name, 72919 + i)
