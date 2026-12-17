"""Hash released evidence and verify exact coverage. Uses only the standard library."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    paths = [Path("splits.json"), Path("protocol.md"), Path("POST_ANALYSIS.md")]
    for base in ("weights", "evidence"):
        for p in Path(base).rglob("*"):
            if p.is_dir():
                continue
            if p.is_symlink() or p.suffix not in (".json", ".jsonl", ".npz"):
                raise ValueError(p)
            paths.append(p)
    return "".join(f"{sha(p)}  {p.as_posix()}\n" for p in sorted(paths))


def check_replays(envelope):
    records = json.loads((envelope / "reproduced.json").read_bytes())
    logs = sorted((envelope / "discovery").glob("*.json"))
    assert sorted(records) == [p.stem for p in logs]
    for path in logs:
        first = json.loads(path.read_bytes())
        info = records[path.stem]
        assert info["ledger_sha"] == sha(path) and info["exact"]
        assert info["procedure"] == first["program"] and info["source_trials"] == len(
            first["trials"]
        )
    fresh = sorted((envelope / "replication").glob("*.json"))
    for path in fresh:
        rec = json.loads(path.read_bytes())
        raw = json.loads((envelope / "discovery" / path.name).read_bytes())
        del raw["wall"], raw["host_cpu"]
        for c in raw["calls"]:
            del c["elapsed"]
        stable = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        assert rec["reference_sha"] == rec["repeat_sha"] == hashlib.sha256(stable).hexdigest()
        assert rec["macs"] == records[path.stem]["macs"]
        assert rec["procedure"] == raw["program"] and rec["api_usd"] == 0
        assert rec["calls"] == len(raw["calls"]) == 6
    print("Matched", len(records), "recorded and", len(fresh), "live search replays")


def check_reference(envelope):
    root = envelope / "reference_feedback"
    ledger = json.loads((root / "reproduced.json").read_bytes())
    assert len(ledger) == 12 and len(list((root / "discovery").glob("*.json"))) == 12
    assert len(list((root / "procedures").glob("*.json"))) == 12
    for i, r in enumerate(ledger):
        name = f"{i:02}-transfer.json"
        path = root / "discovery" / name
        a = json.loads(path.read_bytes())
        b = json.loads((envelope / "discovery" / name).read_bytes())
        assert r["run"] == a["run"] == i and r["ledger_sha"] == sha(path)
        assert r["program"] == a["program"] == json.loads((root / "procedures" / name).read_bytes())
        assert r["original"] == b["program"] and r["changed"] == (r["program"] != r["original"])
        assert (r["calls"], r["source_trials"], r["api_usd"]) == (6, 5, 0)
        assert r["identical_first"] and len(a["calls"]) == 6 and len(a["trials"]) == 5
        assert all(t["program"] == "1111" for t in a["trials"])
        assert all(
            a["calls"][0][k] == b["calls"][0][k]
            for k in ["output", "prompt", "logits", "program", "draws"]
        )
    print("Matched 12 additional prompt-controlled searches")


def validate():
    envelope = Path("evidence")
    for stage in ["discovery", "procedures"]:
        files = sorted((envelope / stage).glob("*.json"))
        assert len(files) == 48
        for path in files:
            doc = json.loads(path.read_bytes())
            if stage == "discovery":
                assert doc["done"] and doc["api_usd"] == 0 and len(doc["calls"]) == 6
                assert doc["program"] == json.loads(
                    (envelope / "procedures" / path.name).read_bytes()
                )
            elif not (len(doc) == 4 and all(i in "123456" for i in doc)):
                raise ValueError(path)
    check_replays(envelope)
    again = envelope / "training_repeat.json"
    if again.exists():
        receipt = json.loads(again.read_bytes())
        assert len(receipt["inputs"]) == 4 and set(receipt["models"]) == {"attention", "gru"}
        for path, digest in receipt["inputs"].items():
            assert path in ("mt/__init__.py", "mt/format.py", "mt/net.py", "mt/pretrain.py")
            assert digest == sha(Path(path))
        for m, row in receipt["models"].items():
            assert sha(Path("weights", m + ".npz")) == row["sha256"] and row["api_usd"] == 0
    check_reference(envelope)
    for folder in (
        "rollouts",
        "diagnostics",
        "sweep",
        "terminal",
        "ties",
        "readout",
        "reference_feedback/rollouts",
    ):
        a = {p.with_suffix("") for p in (envelope / folder).rglob("*.npz")}
        b = {p.with_suffix("") for p in (envelope / folder).rglob("*.json")}
        assert a == b and (a or folder == "reference_feedback/rollouts")
        if folder == "readout":
            assert len(a) == 96
        for path in a:
            meta = json.loads(path.with_suffix(".json").read_bytes())
            assert sha(path.with_suffix(".npz")) == meta["sha256"]
            assert meta["api_usd"] == 0
    native = json.loads((envelope / "rejudged.json").read_bytes())
    all_native = sorted(
        p for sub in ("native", "native_reinvest") for p in (envelope / sub).glob("*.json")
    )
    assert set(native) == {str(p) for p in all_native}
    for p in all_native:
        assert native[str(p)] == {"sha256": sha(p), "count": 32}
    print("Verified 48 programs and", len(all_native) * 32, "native episode replays")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seal", action="store_true", help="write the final file manifest")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("run Python without -O")
    validate()
    path = Path("SHA256SUMS")
    content = manifest()
    if a.seal:
        path.write_text(content)
    if content != path.read_text():
        raise ValueError("manifest mismatch")
    print("Verified", len(content.splitlines()), "file digests")
