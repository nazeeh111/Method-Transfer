"""Bundle plain LaTeX first, then compile only the extracted submission tree."""

import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper"
OUT = ROOT / "output/pdf"
NAME = "procedure-transfer"
FAIL = re.compile(
    r"(^! |Overfull \\[hv]box|undefined references|undefined citations|"
    r"Missing character:|multiply defined|LaTeX Warning: (?:Reference|Citation))",
    re.MULTILINE | re.IGNORECASE,
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def package(source, output):
    files = sorted(
        [*source.glob("*.tex"), *source.glob("tables/*.tex"), *source.glob("figures/*.pdf")]
    )
    assert all(p.is_file() and not p.is_symlink() for p in files)
    output.parent.mkdir(exist_ok=True, parents=True)
    with (
        output.open("wb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", filename="", mtime=0) as gz,
        tarfile.open(mode="w", fileobj=gz, format=tarfile.USTAR_FORMAT) as tar,
    ):
        for path in files:
            data = path.read_bytes()
            entry = tarfile.TarInfo(str(path.relative_to(source)))
            entry.size = len(data)
            entry.mode = 0o644
            tar.addfile(entry, io.BytesIO(data))
    return len(files)


def compile_bundle(archive, job, engine, bundle):
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(job, filter="data")
    if engine == "auto":
        engine = "pdflatex" if shutil.which("pdflatex") else "tectonic"
    env = os.environ.copy()
    env.setdefault("SOURCE_DATE_EPOCH", "1797379200")
    if engine == "tectonic":
        command = ["tectonic", "--keep-logs"]
        if bundle:
            command.extend(["--only-cached", "-b", str(bundle.resolve())])
        subprocess.run(command + ["main.tex"], check=True, cwd=job, env=env)
    else:
        for _ in range(3):
            subprocess.run(
                [
                    "pdflatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "-no-shell-escape",
                    "main.tex",
                ],
                check=True,
                cwd=job,
                env=env,
                stdout=subprocess.DEVNULL,
            )
    log = (job / "main.log").read_text(errors="replace")
    bad = [line for line in log.splitlines() if FAIL.search(line)]
    if bad:
        raise RuntimeError(bad)
    return job / "main.pdf"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=["auto", "pdflatex", "tectonic"], default="auto")
    p.add_argument("--bundle", type=Path, help="optional local Tectonic resource directory")
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    (ROOT / "work").mkdir(exist_ok=True)
    job = Path(tempfile.mkdtemp(dir=ROOT / "work", prefix="tex-"))
    print("Fresh build directory", job, flush=True)
    # Keep the previous successful release intact if a compile or render fails.
    staged = job / "publish"
    archive = staged / (NAME + "-source.tar.gz")
    count = package(SOURCE, archive)
    built = compile_bundle(archive, job, a.engine, a.bundle)
    pdf = staged / (NAME + ".pdf")
    shutil.copyfile(built, pdf)
    (staged / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in [archive, pdf]))
    if a.render:
        subprocess.run(["pdftoppm", "-r", "125", "-png", str(pdf), str(job / "page")], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (archive, pdf, staged / "SHA256SUMS"):
        os.replace(p, OUT / p.name)
    print("Compiled", count, "source files. PDF SHA-256", digest(OUT / pdf.name))


if __name__ == "__main__":
    main()
