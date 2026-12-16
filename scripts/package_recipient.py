"""Assemble the twelve frozen exports and both readers without donor-side files."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

MODULES = (
    "__init__",
    "budget",
    "collect",
    "design",
    "format",
    "net",
    "play",
    "procedure",
    "reader",
    "replay",
    "worlds",
)
MODELS = ("attention", "gru")
TASKS = ("sectors", "shells", "tree", "wave")
OUT = Path("output/replay")
NAME = "recipient-only.tar.gz"
GUIDE = """# Frozen recipient replay

This directory is self-contained apart from the Python dependencies. Use
CPython 3.12 and install the two packages in requirements.txt. Run from this
directory, with networking disabled if desired.

    python -m mt.replay
    python -m mt.replay --run 11 --model gru --family wave --whole

The twelve exported programs are numbered 0 through 11. The models are
attention and gru. Families are sectors, shells, tree and wave. Without
--whole, --block selects one of 64 matched blocks to repeat at the original
batch shape. Every run starts with empty memory. Model inference is local.

The commands verify every queried index and every scored action, then check
the independently counted charge. The reported mixed cost covers one
discovery, 128 development and 4,096 test deployments. The separate single
reader cost projects that policy onto only the chosen reader. Small floating
point differences can change adaptive choices across processors. The
reference runtime is CPU PyTorch 2.6.0 on macOS arm64.

Only the transfer condition is bundled. The code, public generators,
weights, four-digit programs, counts and compressed comparison arrays
suffice for replay. No donor checkpoint, discovery transcript, training
set, API credential or Git database is included. See the full study at
https://github.com/nazeeh111/Method-Transfer for the controls and estimators.
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def contents(root=Path("."), runs=range(12)):
    files = {"README.md": GUIDE.encode(), "requirements.txt": b"numpy==2.3.5\ntorch==2.6.0\n"}

    def include(name):
        p = root / name
        if not p.is_file() or p.is_symlink():
            raise ValueError("not an ordinary input file: " + name)
        files[name] = p.read_bytes()
        return files[name]

    for m in MODULES:
        include("mt/" + m + ".py")
    spec = json.loads(include("splits.json"))
    if tuple(spec["models"]) != MODELS or tuple(spec["splits"]["test"][0]) != TASKS:
        raise ValueError("unexpected study specification")
    meters = json.loads((root / "evidence/meter.json").read_bytes())
    keep = {}
    for model in MODELS:
        w = json.loads(include("weights/" + model + ".json"))
        if sha(include("weights/" + model + ".npz")) != w["sha256"]:
            raise ValueError("reader checksum mismatch")
        for i in runs:
            label = f"{i:02}-transfer"
            keep[label] = meters[label]
            code = json.loads(include("evidence/procedures/" + label + ".json"))
            if not isinstance(code, str) or not re.fullmatch("[1-6]{4}", code):
                raise ValueError("malformed program")
            for family in TASKS:
                prefix = f"evidence/rollouts/test/{model}-{code}-0/{family}"
                rec = json.loads(include(prefix + ".json"))
                if (
                    rec["weights_sha"],
                    rec["program"],
                    rec["family"],
                    rec["model"],
                    rec["extra"],
                ) != (w["sha256"], code, family, model, 0):
                    raise ValueError("unexpected action record identity")
                if sha(include(prefix + ".npz")) != rec["sha256"]:
                    raise ValueError("action checksum mismatch")
    files["evidence/meter.json"] = canonical(keep)
    files["SHA256SUMS"] = "".join(
        f"{sha(data)}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def archive(files):
    stream = io.BytesIO()
    with (
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as raw,
        tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.mode = 0o644
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def replay(blob, run):
    Path("work").mkdir(exist_ok=True)
    job = Path(tempfile.mkdtemp(dir="work", prefix="only-")).resolve()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as f:
        f.extractall(job, filter="data")
    for name in (".git", "donor", "evidence/discovery", "evidence/replication"):
        if (job / name).exists():
            raise ValueError("unexpected donor material")
    (job / "home").mkdir()
    env = {
        "HOME": str(job / "home"),
        "PATH": os.defpath,
        "LANG": "C",
        "LC_ALL": "C",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    for model in MODELS:
        cmd = [
            sys.executable,
            "-s",
            "-B",
            "-m",
            "mt.replay",
            "--run",
            str(run),
            "--family",
            "wave",
            "--whole",
            "--model",
            model,
        ]
        obj = json.loads(subprocess.check_output(cmd, cwd=job, env=env))
        if obj["donor_loaded"] or not obj["matches"] or obj["api_usd"] != 0:
            raise ValueError("offline replay failed")
        print(model, "matches", obj["prediction_digest"], obj["panel_macs"]["total"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="require identical packaged files")
    p.add_argument(
        "--replay",
        action="store_true",
        help="extract and run both complete wave cohorts for program 11",
    )
    a = p.parse_args()
    files = contents()
    blob = archive(files)
    signature = f"{sha(blob)}  {NAME}\n"
    if a.check:
        if (OUT / NAME).read_bytes() != blob or (OUT / "SHA256SUMS").read_text() != signature:
            raise ValueError("unexpected bundle contents")
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / NAME).write_bytes(blob)
        (OUT / "SHA256SUMS").write_text(signature)
    print("Recipient files", len(files), signature.strip(), flush=True)
    if a.replay:
        replay(blob, 11)


if __name__ == "__main__":
    main()
