import numpy as np

from donor.source import kernel
from mt.play import pair, play
from mt.worlds import TEST, bank


class Kernel:
    calls = 0

    def __call__(self, code, m, x, passes=1, bonus=0):
        assert passes == 1 and bonus == 0
        self.calls += len(m) * x.shape[1]
        return kernel(code, m, x)


def test_replace_every_score_rule():
    """Intervene on the full generator, and rerandomize both the ordering and reward."""
    for code in ["1111", "2462", "6553", "idea"]:
        controls = []
        outputs = []
        for family in TEST:
            inputs = list(bank("control test", family, range(2)))
            a, b = pair(Kernel(), code, inputs, 0)
            controls.append(b)
            outputs.append(a)
            assert (b.actions == inputs[4]).mean() == 0.25
            inputs[1] = np.roll(inputs[1], 1, axis=-1)
            inputs[7] = 1 - inputs[7]
            _, c = pair(Kernel(), code, inputs, 0)
            for key in ["states", "actions", "indices"]:
                assert np.array_equal(getattr(b, key), getattr(c, key))
        for b in controls:
            for key in ["states", "actions", "indices"]:
                assert np.array_equal(getattr(b, key), getattr(controls[0], key))
            assert np.array_equal(b.history.inputs, controls[0].history.inputs)
            assert np.array_equal(b.history.utilities, controls[0].history.utilities)
        assert not np.array_equal(outputs[0].history.utilities, outputs[1].history.utilities)


def test_frozen_history_and_fresh_queries():
    w = bank("control test", "tree", [2])
    a, _ = pair(Kernel(), "4632", w, 0)
    b = play(Kernel(), "4632", w[3], None, None, history=a.history)
    assert np.array_equal(a.actions, b.actions)
    assert np.array_equal(a.states, b.states)
    w = list(w)
    w[3] = w[3] * -1
    c, _ = pair(Kernel(), "4632", w, 0)
    assert np.array_equal(a.indices, c.indices)
    assert np.array_equal(a.states, c.states)
