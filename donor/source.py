"""A source-only kernel player. The Qwen agent controls all four instructions."""

import numpy as np

from mt.format import AREA, BUDGETS, CASES, DIM, POOL, F, digest, pick, softmax
from mt.procedure import alive, choose, empty, view, write
from mt.worlds import SOURCE, rule, scene


def kernel(program, m, q):
    z = view(program, m, q)
    d = ((z[..., :DIM] - q[:, :, None]) ** 2).mean(-1)
    w = softmax(np.where(alive(z), -4 * d, -100))
    u = (w[..., None] * z[..., DIM:]).sum(-2)
    return np.where(alive(z).any(-1, keepdims=True), u, F(0.25))


def trial(program, run, part, index):
    tag = ("source", int(run), part, int(index))
    pub = scene(tag)
    rewards = rule(SOURCE, tag, pub.pool)
    answers = rule(SOURCE, tag, pub.exam).argmax(-1)
    m = empty(1)
    count = []
    probes = []
    for i in range(17):
        if i in BUDGETS:
            j = len(count)
            pred = kernel(program, m, pub.exam[None, j]).argmax(-1)
            count.append(int((pred == answers[j]).sum()))
        if i == 16:
            break
        x = pub.pool[None, i]
        p = kernel(program, m, x)
        a = choose(program, m, x, p)
        y = pick(rewards[None, i], a)
        probes.append([int(a[0]), int(y.argmax(-1)[0])])
        m = write(program, m, pick(x, a), y, pick(p, a))
    return {
        "program": program,
        "part": part,
        "index": index,
        "count": count,
        "probes": probes,
        "area": float(AREA @ count / CASES),
        "weighted": int(np.arange(1, 7) @ count),
        "memory_sha": digest(m.tobytes()),
        "queries": 16 * POOL + len(BUDGETS) * CASES,
    }


def summary(t):
    return (
        " ".join(str(round(100 * v / CASES)) for v in t["count"])
        + " labels "
        + "".join(str(p[1]) for p in t["probes"])
    )
