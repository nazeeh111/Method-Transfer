import numpy as np
import pytest

from mt.budget import LIMIT, REUSE, TRIAL_COST, donor_mac, plan
from mt.design import FAMILIES
from mt.native_stats import crossed_sensitivity, native_charge
from mt.net import macs


def test_native_factor_resampling():
    labels = ["a/x", "a/y", "b/x", "b/y"]
    data = np.tile([0.25, 0.25, 0.75, 0.75], (12, 1))
    r = crossed_sensitivity(data, labels)
    assert r["mean"] == 0.5
    assert r["low"] == pytest.approx(0.25)
    assert r["high"] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        crossed_sensitivity(data[:, :-1], labels[:-1])


def test_native_replaces_only_deployments():
    sample = {}
    d = donor_mac() * 6
    for method, cost in (
        ("transfer", d + 5 * TRIAL_COST),
        ("blind", d),
        ("meta", LIMIT),
        ("raw", 0),
        ("idea", 0),
        ("meta4", d + 39 * TRIAL_COST),
    ):
        sample["00-" + method] = {"ledgers": {m: plan(m, cost) for m in FAMILIES}}
    again = native_charge(sample, True)
    single = native_charge(sample, False)
    assert again["worst_gap"] < 0.001
    assert single["worst_gap"] > 0.5
    for before, after in zip(single["rows"], again["rows"], strict=True):
        method = after["id"].split("-")[1]
        assert before["development"] == after["development"]
        assert before["practice"] == after["practice"]
        assert before["practice"] == before["scoring"]
        gap = after["total"] - before["total"]
        savings = (1646 * macs("attention") + 1872 * macs("gru")) * REUSE // 2
        assert gap == (savings if method in ("raw", "idea") else 0)
    sample["00-transfer"]["ledgers"]["gru"]["discovery"] += 1
    with pytest.raises(AssertionError):
        native_charge(sample, True)
