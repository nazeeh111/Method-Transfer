"""Identification and resource invariants checked without opening test outcomes."""

import numpy as np
import pytest

from mt.budget import TRIAL_COST, charge, donor_mac, plan
from mt.design import FAMILIES
from mt.net import macs, make
from mt.replay import independently_price
from mt.stats import balance, contrast, gate, paired_thresholds, thresholds, uncertainty


def test_independent_pricing():
    for f in FAMILIES:
        for calls, trials in [(6, 5), (0, 0), (6, 0), (6, 54), (6, 42)]:
            c = donor_mac() * calls + TRIAL_COST * trials
            assert independently_price(f, calls, trials) == plan(f, c)
        net = make(f)
        # Compute each matrix operation directly from its learned tensor.
        count = sum(
            p.numel() * (1 if k.startswith("read") else 8)
            for k, p in net.named_parameters()
            if p.ndim == 2
        )
        assert count + (128 if f == "attention" else 0) == macs(f)
    bad = {
        "done": True,
        "calls": [{"padded": 448, "logits": [[0]] * 4}] * 6,
        "trials": [{"queries": 0}],
    }
    with pytest.raises(ValueError):
        charge(bad)
    bad["trials"][0]["queries"] = 320
    bad["calls"][0]["padded"] = 100
    with pytest.raises(ValueError):
        charge(bad)


def test_cost_crossover():
    assert balance(12, -5) == {"kind": "from", "h": 3}
    assert balance(1, 0) == {"kind": "never"}
    assert balance(-1, 0) == {"kind": "all"}
    assert balance(-7, 3) == {"kind": "through", "h": 2}
    assert balance(0, 0) == {"kind": "all"}


def test_crossed_not_iid():
    # Duplicating rows inside a cluster cannot buy more discovery information.
    x = np.array([-1, 0, 1, 2])[:, None] + np.zeros((4, 3))
    low = uncertainty(x)[0]
    high = uncertainty(np.repeat(x, 50, axis=1))[0]
    assert abs(low["se"] - high["se"]) < 1e-10
    assert low["discovery_sd"] > 1 and low["block_sd"] == 0
    assert low["low"] < 0 < low["high"]
    assert uncertainty(np.zeros((12, 64)))[0]["high"] == 0


def test_gate_and_algebra():
    # [search,model,family,block,rotation,practice,budget]
    x = np.zeros((4, 2, 2, 5, 4, 2, 6))
    x[..., 0, 1:] = 0.12
    est = contrast(x)
    assert gate(est)
    assert est["gain"]["low"] == pytest.approx(0.12)
    assert est["benefit"]["mean"] == pytest.approx(est["area"]["mean"])
    x[..., 0, -1] = -0.01
    assert contrast(x)["area"]["low"] > 0 and not gate(contrast(x))
    x[..., 0, :] = 0.1
    assert not gate(contrast(x))
    x[..., 0, 0] = 0
    x[..., 1, :] = x[..., 0, :]
    assert not gate(contrast(x))


def test_threshold_first_crossing_and_failures():
    x = np.zeros((4, 2, 2, 5, 4, 2, 6))
    x[:2, ..., 0, 2] = 0.6
    y = thresholds(x)
    assert y["0.5"]["failure"]["mean"] == 0.5
    assert y["0.5"]["capped_interactions"]["mean"] == 9
    assert y["0.5"]["attained_cdf"] == [0, 0, 0.5, 0.5, 0.5, 0.5]
    assert y["0.7"]["failed"] == y["0.7"]["attempts"]


def test_paired_thresholds_charge_both_failures_and_late_successes():
    a = np.zeros((3, 2, 2, 4, 4, 2, 6))
    b = np.zeros_like(a)
    a[..., 0, -1] = 0.6
    late = paired_thresholds(a, b)["0.5"]
    assert late["interactions_saved"]["mean"] == 0
    assert late["failures_prevented"]["low"] == 1
    assert late["earlier"]["mean"] == 1
    b[..., 0, 2] = 0.8
    earlier = paired_thresholds(a, b)["0.5"]
    assert earlier["interactions_saved"]["mean"] == -14
    assert earlier["failures_prevented"]["mean"] == 0
    assert earlier["later"]["mean"] == 1
    assert paired_thresholds(a, b)["0.9"]["earlier"]["high"] == 0
    with pytest.raises(ValueError):
        paired_thresholds(a, b[:1])
