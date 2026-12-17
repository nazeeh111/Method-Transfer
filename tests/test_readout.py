import numpy as np

from mt.design import FAMILIES, extra
from mt.readout_sensitivity import count, terminal_readout


def test_fixed_terminal_reconstruction():
    for m in FAMILIES:
        passes = count(m, "idea")
        series = np.arange(1, passes + 1)[:, None, None, None] * np.ones((1, 4, 6, 32), int)
        read = terminal_readout(series, m, "idea")
        assert read.shape == (4, 6, 32)
        assert (read.sum(-1) == 32 + extra(m, "idea")).all()
        assert (read[:, :, 0] == passes).all() and (read[:, :, -1] == passes - 1).all()


def test_independent_fractional_pass_counter_matches_both_allocations():
    from mt.sensitivity import at_dose
    from scripts.check_followups import fractional_pass

    sequences = np.random.default_rng(81).integers(0, 4, size=(60, 7, 6, 32))
    for m in FAMILIES:
        qty = extra(m, "raw")
        for terminal in (True, False):
            x = np.stack(
                [fractional_pass(sequences[:, :, j], j, qty, terminal) for j in range(6)], axis=1
            )
            expected = (
                terminal_readout(sequences, m, "raw") if terminal else at_dose(sequences, qty)
            )
            np.testing.assert_array_equal(x, expected)
