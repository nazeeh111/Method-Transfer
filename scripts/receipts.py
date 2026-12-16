"""Hash released evidence and verify exact coverage. Uses only the standard library."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    paths = [Path("splits.json"), Path("protocol.md")]
    for base in ("weights", "evidence"):
        for p in Path(base).rglob("*"):
            if p.is_dir():
                continue
            if p.is_symlink() or p.suffix not in (".json", ".jsonl", ".npz"):
                raise ValueError(p)
            paths.append(p)
    return "".join(f"{sha(p)}  {p.as_posix()}\n" for p in sorted(paths))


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
    for folder in ("rollouts", "diagnostics", "sweep"):
        a = {p.with_suffix("") for p in (envelope / folder).rglob("*.npz")}
        b = {p.with_suffix("") for p in (envelope / folder).rglob("*.json")}
        assert a == b and a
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
