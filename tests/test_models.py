from pathlib import Path

import numpy as np
import pytest
import torch as t

from mt.account import shapes
from mt.format import F, digest, load
from mt.net import FAMILIES
from mt.procedure import empty, restore, write
from mt.reader import Reader


@pytest.mark.parametrize("family", FAMILIES)
def test_real_frozen_inputs(family):
    path = Path("weights", family + ".npz")
    if not path.is_file():
        pytest.skip("pretraining still in progress")
    t.set_num_threads(1)
    assert digest(path.read_bytes()) == load(path.with_suffix(".json"))["sha256"]
    r = Reader(family)
    assert r.cost == shapes(family)["unit"]
    assert not r.net.training and all(not w.requires_grad for w in r.net.parameters())
    before = {k: v.clone() for k, v in r.net.state_dict().items()}
    g = np.random.default_rng(72)
    x = g.normal(size=(4, 32, 8)).astype(F)
    m = empty(4)
    p = r("1111", m, x)
    m = write("1111", m, x[:, 0], np.eye(4, dtype=F), p[:, 0])
    b = m.tobytes()
    for code in ("1111", "idea", "6524", "4563"):
        q = r(code, restore(b, 4), x, 3, 5)
        np.testing.assert_allclose(q.sum(-1), 1, atol=1e-6)
        assert np.abs(q - p).max() > 0.01
    assert r.calls == 4 * (32 + 4 * (32 * 3 + 5))
    for k, v in r.net.state_dict().items():
        assert t.equal(before[k], v)
    assert b == m.tobytes()
