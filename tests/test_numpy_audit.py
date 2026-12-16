import numpy as np

from mt.stats import uncertainty
from scripts.check_panel import integration, paired_interval


def test_independent_np_quadrature_and_resampling():
    x = np.array([0, 1, 2, 4, 8, 16]) / 16
    assert integration(x) == 0.5
    sample = np.random.default_rng(614).normal(size=(12, 13))
    reported = uncertainty(sample)[0]
    np.testing.assert_allclose(
        paired_interval(sample), [reported[k] for k in ("mean", "low", "high")], rtol=0, atol=2e-12
    )
