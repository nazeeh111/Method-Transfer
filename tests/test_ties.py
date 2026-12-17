import numpy as np

from mt.procedure import interpret
from mt.tie_check import count_cutoff, low_first


def test_opposite_cutoff_changes_only_tied_pairs():
    u = np.array([[0.1, 0.3, 0.3, 0.5], [0.1, 0.2, 0.4, 0.5], [0.4, 0.4, 0.1, 0.1]], np.float32)
    assert count_cutoff(u) == 1
    result = low_first("5", u, None)
    np.testing.assert_array_equal(result[0], [0, 0.5, 0, 0.5])
    np.testing.assert_array_equal(result[1:], interpret("5", u[1:], None))
    np.testing.assert_array_equal(low_first("2", u, None), interpret("2", u, None))
