import numpy as np

from mt.design import METHODS
from mt.far import novel


def test_sector_cone_equivalence():
    z = np.random.default_rng(712).normal(size=(317, 2))
    r = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    np.testing.assert_allclose(r.T @ r, np.eye(2), atol=1e-14)
    x = z @ r
    sectors = 0.65 * z @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]])
    cones = x[:, [0, 1, 1, 0]] * np.array([1, 1, -1, -1])
    np.testing.assert_allclose(sectors, 0.65 * np.sqrt(2) * cones, atol=1e-14)
    assert np.array_equal(sectors.argmax(1), cones.argmax(1))


def test_transfer_cannot_be_won_on_sectors():
    x = np.zeros((len(METHODS), 4, 2, 4, 5, 4, 2, 6))
    x[0, :, :, 0, :, :, 0, 1:] = 1
    q = novel(x, "raw", "raw")
    assert q["families"] == ["shells", "tree", "wave"]
    assert not q["supported"]
    assert q["comparisons"]["raw"]["main"]["area"]["mean"] == 0
