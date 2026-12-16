import numpy as np
import pytest

from mt.selection_audit import reselected


def test_development_choice_and_shared_discoveries_control_reselection():
    # Two test blocks are replicas here to isolate the pairing of discoveries.
    curves = np.zeros((3, 2, 1, 1, 2, 4, 2, 6))
    curves[0, ..., 0, -1] = 0.5
    curves[1, 0, ..., 0, -1] = 0.25
    curves[1, 1, ..., 0, -1] = 1
    curves[2, 0, ..., 0, -1] = 1
    curves[2, 1, ..., 0, -1] = 0.25
    # Draw 0 takes discovery 0 and its first comparator. Draw 1 takes
    # discovery 1 and its second comparator. Both contrasts are positive.
    paired = reselected(np.array([0, 1]), np.eye(2), curves)
    assert paired["area"]["low"] == pytest.approx(0.25 * 8 / 32)
    assert paired["gain"]["high"] == pytest.approx(0.25)
    opposite = reselected(np.array([1, 0]), np.eye(2), curves)
    assert opposite["gain"]["bootstrap_mean"] == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        reselected(np.array([1, 2]), np.eye(2), curves)
    with pytest.raises(ValueError):
        reselected(np.array([1]), np.eye(2), curves)
