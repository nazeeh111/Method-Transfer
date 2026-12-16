"""Recipient interaction loop and input boundary. No imports from discovery."""

from dataclasses import dataclass

import numpy as np

from .budget import QUERIES, doses
from .format import BUDGETS, POOL, pick
from .procedure import check, choose, empty, write


@dataclass
class History:
    # These are the *only* observations that can be passed to a different reader.
    inputs: np.ndarray
    utilities: np.ndarray


@dataclass
class Outcome:
    actions: np.ndarray
    indices: np.ndarray
    history: History
    memory: np.ndarray
    states: np.ndarray
    calls: int


def play(reader, code, queries, offer, answer, extra=0, history=None):
    """One batch of independent tasks. There is deliberately no score callback.

    With fixed history no policy may submit a new query. All views are rebuilt
    from the recipient's state. Only the evaluator may look up a utility.
    """
    check(code)
    n = len(queries)
    mem = empty(n)
    frozen = history is not None
    if frozen and (offer is not None or answer is not None):
        raise ValueError("history replay forbids the environment")
    actions, indices, xs, ys, states = [], [], [], [], []
    initial_calls = reader.calls
    times = doses(extra)
    for t in range(BUDGETS[-1] + 1):
        if t in BUDGETS:
            i = len(actions)
            a = reader(code, mem, queries[:, i], *times[i]).argmax(-1)
            actions.append(a.astype(np.uint8))
        if t == BUDGETS[-1]:
            break
        if frozen:
            x = history.inputs[:, t]
            y = history.utilities[:, t]
            p = reader(code, mem, x[:, None])[:, 0]
            index = np.full(n, 255, dtype=np.uint8)
        else:
            pool = offer(t)
            pred = reader(code, mem, pool)
            index = choose(code, mem, pool, pred)
            x = pick(pool, index)
            p = pick(pred, index)
            y = answer(t, index)
        indices.append(index.astype(np.uint8))
        xs.append(x)
        ys.append(y)
        mem = write(code, mem, x, y, p)
        states.append(mem.copy())
    calls = reader.calls - initial_calls
    required = n * (QUERIES + extra - (16 * (POOL - 1) if frozen else 0))
    if calls != required:
        raise RuntimeError((calls, required))
    return Outcome(
        np.stack(actions, 1),
        np.stack(indices, 1),
        History(np.stack(xs, 1), np.stack(ys, 1)),
        mem,
        np.stack(states, 1),
        calls,
    )


def observed(reader, code, bank, arm, extra):
    """Allocation is randomized per world. Normalize presentation only after running."""
    pool, real, other, exam, _, _, _, alloc = bank
    assigned = alloc == arm

    def answer(t, index):
        return np.where(assigned[:, None], pick(real[:, t], index), pick(other[:, t], index))

    return play(reader, code, exam, lambda t: pool[:, t], answer, extra)


def pair(reader, code, bank, extra):
    left, right = (observed(reader, code, bank, arm, extra) for arm in range(2))
    swap = bank[7].astype(bool)

    def combine(a, b):
        def pick_arm(x, y):
            mask = swap.reshape((-1,) + (1,) * (x.ndim - 1))
            return np.where(mask, y, x)

        return Outcome(
            pick_arm(a.actions, b.actions),
            pick_arm(a.indices, b.indices),
            History(
                pick_arm(a.history.inputs, b.history.inputs),
                pick_arm(a.history.utilities, b.history.utilities),
            ),
            pick_arm(a.memory, b.memory),
            pick_arm(a.states, b.states),
            a.calls,
        )

    real, control = combine(left, right), combine(right, left)
    for arr in [
        real.actions[:, 0],
        control.actions,
        control.indices,
        control.history.inputs,
        control.history.utilities,
        control.states,
    ]:
        grouped = arr.reshape(-1, 4, *arr.shape[1:])
        if not np.array_equal(grouped, np.broadcast_to(grouped[:, :1], grouped.shape)):
            raise RuntimeError("rotation affected cold action or control transcript")
    return real, control
