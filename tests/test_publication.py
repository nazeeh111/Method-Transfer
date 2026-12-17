import io
import tarfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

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


def test_failed_compile_leaves_published_bundle_intact(tmp_path, monkeypatch):
    spec = spec_from_file_location("paper_builder", Path("paper/build.py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "OUT", tmp_path / "published")
    monkeypatch.setattr(mod, "SOURCE", tmp_path / "source")
    monkeypatch.setattr("sys.argv", ["paper/build.py"])
    mod.SOURCE.mkdir()
    (mod.SOURCE / "main.tex").write_text("unavailable command")
    mod.OUT.mkdir()
    previous = mod.OUT / (mod.NAME + "-source.tar.gz")
    previous.write_bytes(b"earlier release")

    def fail(*args):
        raise RuntimeError("unavailable command")

    monkeypatch.setattr(mod, "compile_bundle", fail)
    with pytest.raises(RuntimeError, match="unavailable command"):
        mod.main()
    assert previous.read_bytes() == b"earlier release"
    assert list(mod.OUT.iterdir()) == [previous]
