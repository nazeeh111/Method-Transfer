from copy import deepcopy

import pytest

from mt.budget import TRIAL_COST, donor_mac, plan
from mt.design import FAMILIES
from mt.replay import mixed_meter


def test_panel_cost_and_tamper():
    d = 6 * donor_mac() + 5 * TRIAL_COST
    inputs = {"calls": 6, "trials": 5, "ledgers": {m: plan(m, d) for m in FAMILIES}}
    meter = mixed_meter(inputs)
    assert meter["total"] == d + 4224 * 320 * (182016 + 160000) // 2
    assert meter["practice"] == 4096 * 128 * 171008
    bad = deepcopy(inputs)
    bad["ledgers"]["gru"]["total"] += 1
    with pytest.raises(ValueError):
        mixed_meter(bad)
