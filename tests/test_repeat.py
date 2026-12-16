import pytest

from donor.replicate import stable


def test_only_clocks_are_ignored():
    first = {
        "calls": [{"elapsed": 2.0, "logits": [-3, -2]}],
        "wall": 3,
        "host_cpu": 1,
        "program": "4531",
    }
    second = {**first, "calls": [{"elapsed": 6, "logits": [-3, -2]}], "wall": 9}
    assert stable(first) == stable(second)
    assert first["calls"][0]["elapsed"] == 2.0
    assert stable(first) != stable({**second, "program": "4535"})
    second["calls"][0]["logits"][0] += 1e-8
    assert stable(first) != stable(second)
    with pytest.raises(KeyError):
        stable({"calls": []})
