"""Reconstruct both frozen checkpoints with only their training code present."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true", help="record a new receipt for exact matches")
    a = p.parse_args()
    modules = [Path("mt") / d for d in ["__init__.py", "pretrain.py", "format.py", "net.py"]]
    code = {str(path): sha(path) for path in modules}
    name = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()[:14]
    root = Path("work", "training-" + name).resolve()
    (root / "mt").mkdir(parents=True, exist_ok=True)
    (root / "home").mkdir(exist_ok=True)
    # A repeat invocation may resume the optimizer checkpoint. The directory
    # name changes if any training source changes.
    for path in modules:
        if not (root / path).exists():
            shutil.copyfile(path, root / path)
        if sha(root / path) != code[str(path)]:
            raise ValueError("training source changed")
    if set((root / "mt").iterdir()) != {root / path for path in modules}:
        raise ValueError("unexpected code present")
    if any((root / path).exists() for path in ["donor", "evidence", "external", "results"]):
        raise ValueError("unexpected experiment files in the training directory")
    env = {
        "HOME": str(root / "home"),
        "PATH": os.defpath,
        "LANG": "C",
        "LC_ALL": "C",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    subprocess.run([sys.executable, "-s", "-B", "-m", "mt.pretrain"], env=env, cwd=root, check=True)
    models = {}
    for m in ("attention", "gru"):
        path = Path("weights", m + ".npz")
        fresh = json.loads((root / path.with_suffix(".json")).read_bytes())
        original = json.loads(path.with_suffix(".json").read_bytes())
        if not (sha(root / path) == sha(path) == fresh["sha256"] == original["sha256"]):
            raise ValueError("changed checkpoint for " + m)
        clocks = {k: fresh["history"][-1][k] for k in ("cpu", "seconds")}
        for log in (fresh, original):
            for row in log["history"]:
                del row["cpu"], row["seconds"]
        if fresh != original:
            raise ValueError("training trace changed for " + m)
        models[m] = {
            "sha256": fresh["sha256"],
            "api_usd": fresh["api_usd"],
            "steps": fresh["steps"],
            **clocks,
        }
        print("Exact training trajectory and weights", m, fresh["sha256"], flush=True)
    if a.record:
        out = Path("evidence/training_repeat.json")
        out.parent.mkdir(exist_ok=True)
        temp = out.with_suffix(".partial")
        temp.write_text(
            json.dumps({"inputs": code, "models": models}, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        temp.replace(out)


if __name__ == "__main__":
    main()
