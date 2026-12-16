import numpy as np
import pytest

from donor.search import decode, encode, keybook
from donor.source import trial
from mt.budget import DEV, LIMIT, REUSE, doses, plan
from mt.format import AREA, BUDGETS
from mt.procedure import check, empty, restore
from mt.worlds import TEST, bank


def test_wire():
    for x in ("abc", "11110", "abcd", None, "1111\n", "1117", 1234, "../1"):
        with pytest.raises(ValueError):
            check(x)
    for i in range(12):
        k = keybook(i)
        assert decode(encode("1624", k), k) == "1624"
    assert empty(1).nbytes == 384
    with pytest.raises(ValueError):
        restore(b"short", 1)


def test_pair():
    for family in TEST:
        xs, real, other, test, y, later, z, _order = bank("contract", family, range(2))
        for a in (xs, test, later, other):
            assert np.array_equal(a[:4], np.repeat(a[:1], 4, axis=0))
        for a in (real.argmax(-1), y, z):
            assert (np.sort(a[:4], axis=0).reshape(4, -1) == np.arange(4)[:, None]).all()
        all_x = np.concatenate([x[0].reshape(-1, 8) for x in (xs, test, later)])
        assert len(np.unique(all_x, axis=0)) == len(all_x)
        assert not np.array_equal(real, other)


def test_source_and_area():
    y = np.array([0.2, 0.4, 0.1, 0.8, 0.5, 0.6])
    assert np.isclose(y @ AREA, np.trapezoid(y, BUDGETS) / 16)
    for op in list("123456") + ["idea"]:
        code = op * 4 if len(op) == 1 else op
        a = trial(code, 11, "smoke", 1)
        assert a == trial(code, 11, "smoke", 1) and len(a["probes"]) == 16


def test_budget():
    assert REUSE == 4 * 64 * 4 * 2 * 2 and DEV == 2 * 8 * 4 * 2
    for f in ["attention", "gru"]:
        for cost in [0, LIMIT, LIMIT - 1500000]:
            d = plan(f, cost)
            assert 0 <= d["cap"] - d["total"] == d["remainder"] <= 0.001 * d["cap"]
            assert sum((n - 1) * 32 + r for n, r in doses(d["extra"])) == d["extra"]
            assert (d["extra"] > 0) == (cost == 0)
