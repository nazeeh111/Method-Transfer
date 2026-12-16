"""Checkpoint *predictions*, without exposing held-out scores to development.

Usage: python -m mt.collect --method raw --model attention
The only discovery product read by this process is a strictly validated opcode string.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

from .design import METHODS, RETENTION_BLOCKS, SPLITS, extra, freeze, key, program
from .format import digest, load, pick, save
from .net import FAMILIES
from .play import pair, play
from .reader import Reader
from .worlds import bank


def isolate():
    # Defense in depth against accidental use of a donor/checkpoint or an online API.
    # The reviewed programs cannot open files. They are finite strings, never eval'd.
    for name in list(os.environ):
        if name.startswith(("MT_GGUF", "LLAMA_", "OPENAI_", "ANTHROPIC_")):
            del os.environ[name]

    def audit(event, args):
        if event in ("socket.connect", "subprocess.Popen", "os.system"):
            raise PermissionError("offline recipient")
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if set(path.parts) & {
                "donor",
                "discovery",
                "replication",
                ".git",
                ".ollama",
            } or path.suffix in {
                ".gguf",
                ".env",
            }:
                raise PermissionError("donor is excluded")
        if event == "import" and args[0].split(".")[0] == "donor":
            raise PermissionError("donor is excluded")

    if any(k.split(".")[0] == "donor" for k in sys.modules):
        raise RuntimeError("start a clean process")
    sys.addaudithook(audit)
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)


def location(split, tag, family, root=Path("evidence/rollouts")):
    return root / split / tag / (family + ".npz")


def verify(path):
    log = load(path.with_suffix(".json"))
    if digest(path.read_bytes()) != log["sha256"]:
        raise ValueError("changed checkpoint " + str(path))
    return log


def store(path, arrays, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez_compressed(out, **arrays)
    tmp.replace(path)
    record["sha256"] = digest(path.read_bytes())
    save(path.with_suffix(".json"), record)


def produce(reader, code, surplus, split, family, blocks):
    job = bank(split, family, blocks)
    before = reader.calls
    start = time.perf_counter()
    cpu = time.process_time()
    if split == "development":
        real = play(
            reader,
            code,
            job[3],
            lambda j: job[0][:, j],
            lambda j, i: pick(job[1][:, j], i),
            surplus,
        )
        both = [real]
    elif split == "test":
        real, control = pair(reader, code, job, surplus)
        both = [real, control]
    else:
        raise ValueError(split)
    log = {
        "model": reader.family,
        "program": code,
        "extra": surplus,
        "split": split,
        "family": family,
        "blocks": len(blocks),
        "tasks": len(real.memory) * len(both),
        "predictions": reader.calls - before,
        "seconds": time.perf_counter() - start,
        "cpu": time.process_time() - cpu,
        "macs": (reader.calls - before) * reader.cost,
        "api_usd": 0,
        "weights_sha": digest(Path("weights", reader.family + ".npz").read_bytes()),
    }
    arrays = {
        "actions": np.stack([r.actions for r in both]),
        "indices": np.stack([r.indices for r in both]),
    }
    if split == "test":
        keep = min(RETENTION_BLOCKS, len(blocks)) * 4
        arrays.update(
            allocation=job[7].astype(np.uint8),
            memory=real.memory[:keep],
            x=real.history.inputs[:keep],
            u=real.history.utilities[:keep],
        )
        # Write the actual diagnostic histories and a digest of the complete control.
        log["control_sha"] = digest(
            b"".join(
                a.tobytes()
                for a in (
                    control.history.inputs,
                    control.history.utilities,
                    control.states,
                    control.actions,
                )
            )
        )
        log["verified_pairs"] = len(blocks)
    return arrays, log


def collect(reader, method, i, parts=("development", "test")):
    tag = key(reader.family, method, i)
    code = program(method, i)
    surplus = extra(reader.family, method)
    for split in parts:
        families, count = SPLITS[split]
        for family in families:
            path = location(split, tag, family)
            if path.is_file() and path.with_suffix(".json").is_file():
                log = verify(path)
                if (
                    log["program"],
                    log["model"],
                    log["extra"],
                    log["blocks"],
                    log["weights_sha"],
                ) != (
                    code,
                    reader.family,
                    surplus,
                    count,
                    digest(Path("weights", reader.family + ".npz").read_bytes()),
                ):
                    raise RuntimeError("wrong checkpoint")
                continue
            arrays, log = produce(reader, code, surplus, split, family, range(count))
            store(path, arrays, log)
            print(
                "saved",
                path,
                log["predictions"],
                round(log["seconds"], 2),
                round(log["cpu"], 2),
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=FAMILIES, nargs="+", default=FAMILIES)
    ap.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=12)
    ap.add_argument("--available", action="store_true", help="skip unreleased procedure files")
    ap.add_argument("--split", choices=SPLITS, nargs="+", default=tuple(SPLITS))
    a = ap.parse_args()
    isolate()
    freeze()
    readers = {m: Reader(m) for m in a.model}
    seen = set()
    for i in range(a.start, a.stop):
        for method in a.method:
            try:
                program(method, i)
            except FileNotFoundError:
                if a.available:
                    continue
                raise
            for m, reader in readers.items():
                tag = key(m, method, i)
                if tag not in seen:
                    collect(reader, method, i, a.split)
                    seen.add(tag)


if __name__ == "__main__":
    main()
