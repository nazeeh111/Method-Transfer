import pytest

from mt.budget import LIMIT, TRIAL_COST, donor_mac, plan
from mt.design import FAMILIES
from mt.format import BUDGETS, CASES
from mt.terminal import dose, fixed_price


def test_concentrating_all_excess_on_one_exam_preserves_the_gap():
    for model in FAMILIES:
        for method, price in (
            ("raw", 0),
            ("idea", 0),
            ("transfer", 6 * donor_mac() + 5 * TRIAL_COST),
            ("meta", LIMIT),
        ):
            row = plan(model, price)
            count, tail = dose(model, method)
            assert count * CASES + tail == CASES + row["extra"]
            for k in BUDGETS:
                audit = fixed_price(model, method, row, k)
                assert audit["cap"] - audit["total"] == row["remainder"]
                assert audit["queries"] == CASES + row["extra"] + 8 * k
            with pytest.raises(ValueError):
                fixed_price(model, method, row, 3)
        assert dose(model, "transfer") == (1, 0)
    assert dose("attention", "raw") == (52, 14)
    assert dose("gru", "idea") == (59, 16)
