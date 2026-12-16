"""The entire recipient-side policy language. No information from discovery here.

One row holds eight features and four response values. Time is encoded by row
order. During a task no controller state persists outside the 8x12 float buffer.
"""

import re

import numpy as np

from .format import ACT, DIM, EYE, SLOTS, F, dot, softmax

RAW = "1111"
IDEA = "idea"
OPS = (
    ("first", "farthest", "uncertain", "uncertain and far", "typical", "contradiction"),
    ("utilities", "winner", "sharpen", "smooth", "top two", "residual"),
    ("FIFO", "crowding", "margin", "surprise", "balanced", "anchor"),
    ("time", "nearest last", "farthest last", "confident last", "reverse", "near half"),
)


def check(code):
    if type(code) is not str or (code != IDEA and re.fullmatch("[1-6]{4}", code) is None):
        raise ValueError("not a legal program")
    return code


def empty(n):
    return np.zeros((n, SLOTS, DIM + ACT), dtype=F)


def restore(data, n):
    if len(data) != n * SLOTS * (DIM + ACT) * 4:
        raise ValueError("wrong memory size")
    m = np.frombuffer(data, dtype="<f4").reshape(n, SLOTS, DIM + ACT).copy()
    if not np.isfinite(m).all():
        raise ValueError("non-finite entry")
    return m


def distance(x, y):
    return ((x[:, :, None, :] - y[:, None, :, :]) ** 2).mean(-1)


def alive(mem):
    return mem[..., DIM:].sum(-1) > 0


def view(code, mem, query):
    """Render a read-only context for every query, given only the saved bytes."""
    check(code)
    if code == IDEA:
        mem = mem.copy()
        # Four inferred prototypes with support counts, plus four latest observations.
        mem[:, :4, DIM:] = EYE * (alive(mem)[:, :4, None])
    z = np.broadcast_to(mem[:, None], (*query.shape[:2], *mem.shape[1:]))
    if code == IDEA or code[3] == "1":
        return z
    if code[3] == "5":
        return z[:, :, ::-1]
    if code[3] == "4":
        priority = z[..., DIM:].max(-1)
    else:
        priority = distance(query, mem[..., :DIM])
        if code[3] in "26":
            priority = -priority
    ok = alive(z)
    order = np.argsort(np.where(ok, priority, -np.inf), axis=-1, kind="stable")
    z = np.take_along_axis(z, order[..., None], axis=2)
    if code[3] == "6":
        z[:, :, :4] = 0
    return z


def choose(code, mem, pool, pred):
    """Choose a single index. No latent, counterfactual utility or seed is available."""
    check(code)
    if code == IDEA:
        # Abduce prototype rules, deduce their consequences and test disagreement.
        proto = mem[:, :4]
        known = alive(proto)[:, None]
        d = distance(pool, proto[..., :DIM])
        h = softmax(np.where(known, -4 * d, -10))
        p = (h + pred) * 0.5
        val = np.abs(h - pred).sum(-1) + 0.4 * (1 - (p * p).sum(-1))
        return val.argmax(-1)
    if code[0] == "1":
        return np.zeros(len(mem), dtype=int)
    d = distance(pool, mem[..., :DIM])
    ok = alive(mem)[:, None, :]
    near = np.where(ok, d, 4).min(-1)
    u = 1 - (pred * pred).sum(-1)
    if code[0] == "2":
        val = near
    elif code[0] == "3":
        val = u
    elif code[0] == "4":
        val = u * (0.1 + near)
    elif code[0] == "5":
        val = -distance(pool, pool).mean(-1)
    else:
        y = mem[..., DIM:]
        w = softmax(np.where(ok, -6 * d, -100))
        val = np.abs((w @ y) - pred).sum(-1)
    return val.argmax(-1)


def interpret(op, y, p):
    # Input to the procedure is a nonnegative utility simplex, also used by RAW.
    if op == "1":
        return y
    if op == "2":
        return EYE[y.argmax(-1)]
    if op == "3":
        v = y**2
    elif op == "4":
        v = np.sqrt(y)
    elif op == "5":
        v = EYE[np.argsort(y, axis=-1)[:, -2:]].sum(1)
    elif op == "6":
        v = np.maximum(0, 2 * y - p)
    else:
        raise ValueError(op)
    return v / v.sum(-1, keepdims=True)


def write(code, mem, x, y, p):
    """One observation. Even during crossed replay the current reader supplies p."""
    check(code)
    if code == IDEA:
        # Induce revised conditional feature means. Counts share the label cells.
        m = mem.copy()
        i = y.argmax(-1)
        rows = np.arange(len(m))
        n = m[rows, i, DIM + i] + 1
        m[rows, i, :DIM] += (x - m[rows, i, :DIM]) / n[:, None]
        m[rows, i, DIM + i] = n
        m[:, 4:7] = mem[:, 5:8]
        m[:, 7] = np.concatenate((x, y), -1)
        return m
    zy = interpret(code[1], y, p)
    record = np.concatenate((x, zy), -1).astype(F)
    if code[2] == "1":
        return np.concatenate((mem[:, 1:], record[:, None]), 1)
    a = np.concatenate((mem, record[:, None]), 1)
    label = a[..., DIM:]
    if code[2] == "2":
        d = distance(a[..., :DIM], a[..., :DIM])
        d += 5 * np.eye(SLOTS + 1, dtype=F)
        priority = d.min(-1)
    elif code[2] == "3":
        ysort = np.sort(label, axis=-1)
        priority = ysort[..., -1] - ysort[..., -2]
    elif code[2] == "4":
        # Keep conflicting evidence, including surprising new observations.
        d = distance(a[..., :DIM], a[..., :DIM])
        d += 5 * np.eye(SLOTS + 1, dtype=F)
        expected = softmax(-4 * d) @ label
        priority = np.abs(expected - label).sum(-1)
        priority[:, -1] = np.abs(p - zy).sum(-1)
    elif code[2] == "5":
        hard = EYE[label.argmax(-1)]
        priority = -dot(hard, hard.sum(1, keepdims=True))
    elif code[2] == "6":
        priority = np.ones((len(a), SLOTS + 1), dtype=F)
        priority[:, 0] = 2
    else:
        raise ValueError(code)
    victim = np.where(alive(a), priority, -100).argmin(-1)
    return a[np.arange(SLOTS + 1)[None] != victim[:, None]].reshape(mem.shape)
