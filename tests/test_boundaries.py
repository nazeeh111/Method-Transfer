import ast
from pathlib import Path

import numpy as np
import pytest

from mt.design import FAMILIES, extra
from mt.format import F
from mt.procedure import empty, restore, view, write


def test_recipient_import_boundary():
    for name in ["replay", "collect", "budget", "net", "procedure", "play", "reader", "design"]:
        tree = ast.parse(Path("mt", name + ".py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert "donor" not in (node.module or "").split(".")
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "donor" for a in node.names)


def test_memory_cannot_be_silently_extended():
    mem = empty(2)
    assert not view("1111", mem, np.zeros((2, 3, 8), dtype=F)).flags.writeable
    with pytest.raises(ValueError):
        restore(mem.tobytes() + b"0", 2)
    mem.flat[0] = np.nan
    with pytest.raises(ValueError):
        restore(mem.tobytes(), 2)


def test_exact_rolling_and_anchor():
    p = np.full((1, 4), 0.25, dtype=F)
    x = empty(1)
    y = empty(1)
    for step in range(20):
        obs = np.full((1, 8), step, dtype=F)
        x = write("1111", x, obs, p, p)
        y = write("1161", y, obs, p, p)
    assert x[0, :, 0].tolist() == list(range(12, 20))
    assert y[0, :, 0].tolist() == [0] + list(range(13, 20))


def test_reinvestment_cannot_buy_interactions():
    for model in FAMILIES:
        for method in ("raw", "idea"):
            new = extra(model, method)
            assert new > 0
            assert sum((new // 12 + int(i < new % 12)) for i in range(12)) == new
        for method in ("transfer", "blind", "meta", "meta4"):
            assert extra(model, method) == 0
