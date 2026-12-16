import io
import tarfile

from scripts.package_recipient import MODULES, archive


def test_export_contains_no_donor_or_pretraining_modules():
    assert not (set(MODULES) & {"donor", "search", "pretrain", "analyze", "diagnostics"})
    a = archive({"one": b"1", "two": b"2"})
    assert a == archive({"two": b"2", "one": b"1"})
    with tarfile.open(fileobj=io.BytesIO(a)) as t:
        assert t.getnames() == ["one", "two"]
        assert t.extractfile("two").read() == b"2"
