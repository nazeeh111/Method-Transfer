import io
import tarfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from mt.report import emit


def test_table_preamble(tmp_path):
    emit(tmp_path, "costs", [["one", "2.5"], ["two", "3.0"]])
    tex = (tmp_path / "costs.tex").read_text()
    assert tex.startswith("\\newcommand{\\RowsCosts}{%\n")
    assert tex.endswith("\\\\%\n}\n")
    assert tex.count(" & ") == 2


def test_bundle(tmp_path):
    spec = spec_from_file_location("paper_builder", Path("paper/build.py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    source = tmp_path / "test"
    source.mkdir()
    (source / "main.tex").write_text("test")
    (source / "main.aux").write_text("excluded")
    (source / "main.pdf").write_text("excluded")
    (source / "figures").mkdir()
    (source / "figures" / "x.pdf").write_bytes(b"test")
    package = tmp_path / "export.tar.gz"
    assert mod.package(source, package) == 2
    data = package.read_bytes()
    assert mod.package(source, package) == 2 and package.read_bytes() == data
    with tarfile.open(fileobj=io.BytesIO(data)) as z:
        assert z.getnames() == ["figures/x.pdf", "main.tex"]
