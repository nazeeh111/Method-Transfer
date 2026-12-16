"""Replay all source encounters, proposal sampling and selection from recorded logits."""

import argparse
import tempfile
from pathlib import Path

from mt.budget import charge
from mt.format import canonical, digest, load, save

from .balanced import ARM, search
from .search import ARMS, GGUF, HEADER, RUNS, discover, sample


class Playback:
    def __init__(self, record):
        self.calls = iter(record["calls"])
        self.header = record["header"]
        assert self.header == HEADER and record["model_sha"] == GGUF

    def __call__(self, prompt, uniforms):
        c = next(self.calls)
        assert c["prompt"] == prompt
        assert c["draws"] == uniforms
        assert (
            "".join(sample(r, u) for r, u in zip(c["logits"], uniforms, strict=True)) == c["output"]
        )
        # Give the controller just the information a fresh model call would return.
        return {
            k: c[k] for k in ("input", "padded", "output", "logits", "draws", "prompt", "elapsed")
        }


def verify_one(path):
    original = load(path)
    assert original["done"] and len(original["calls"]) == 6
    if original["arm"] == ARM:
        assert (
            len(original["trials"]) == 39
            and [x["stage"] for x in original["calls"]] == ["facts", "propose"] * 3
        )
    if original["arm"] == "blind":
        assert not original["trials"] and all("trial" not in c for c in original["calls"])
    with tempfile.TemporaryDirectory(dir="work", ignore_cleanup_errors=True) as tmp:
        replay = Path(tmp) / "repeat"
        replay.mkdir()
        if original["arm"] == ARM:
            search(Playback(original), replay, original["run"])
        else:
            discover(Playback(original), replay, original["run"], original["arm"])
        result = load(replay / path.name)
    for r in [original, result]:
        for k in ["host_cpu", "wall"]:
            del r[k]
    assert canonical(original) == canonical(result), path
    assert result["program"] == load(path.parent.parent / "procedures" / path.name)
    return {
        "ledger_sha": digest(path.read_bytes()),
        "source_trials": len(result["trials"]),
        "macs": charge(result),
        "procedure": result["program"],
        "exact": True,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--available", action="store_true")
    a = p.parse_args()
    out = {}
    Path("work").mkdir(exist_ok=True)
    for i in range(RUNS):
        for method in (*ARMS, ARM):
            path = Path("evidence/discovery") / f"{i:02}-{method}.json"
            if a.available and (not path.is_file() or not load(path)["done"]):
                continue
            out[path.stem] = verify_one(path)
    print("Exact discovery replays", len(out))
    if not a.available:
        save("evidence/reproduced.json", out)


if __name__ == "__main__":
    main()
