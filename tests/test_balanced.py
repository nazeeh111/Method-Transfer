from donor.balanced import bis
from mt.design import METHODS, ORIGINAL, extra


def test_balanced_selection():
    assert bis([1, 2], [1, 2], []) == 0
    assert bis([1, 2], [2, 3], []) > 0
    assert bis([1, 2], [2, 1], []) == 0
    # Equal absolute changes are outweighed by the less variable task.
    assert bis([2, 2], [3, 1], [[0, 0], [1, 4]]) > 0
    assert bis([2, 2], [3, 1], [[0, 0], [4, 1]]) < 0
    assert METHODS == (*ORIGINAL, "meta4")
    assert extra("attention", "meta4") == extra("attention", "meta") == 0
