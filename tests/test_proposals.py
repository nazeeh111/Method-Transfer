import pytest

from mt.source_audit import proposed


def test_compare_with_a_policy_selected_only_from_the_donors_observations():
    log = [
        {"part": "search", "program": code, "area": a}
        for code, a in zip(
            ["2313", "1235", "2313", "5455", "1411"], [0.2, 0.6, 0.3, 0.6, 0.4], strict=True
        )
    ]
    src = proposed(log)
    assert src["observed_best"] == ["1235"]
    assert src["first"] == ["2313"]
    assert src["proposal_mean"] == ["2313", "1235", "2313", "5455", "1411"]
    with pytest.raises(ValueError):
        proposed(log[1:])
