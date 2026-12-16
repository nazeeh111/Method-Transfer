"""Shared deterministic primitives for the experiment and independent replays."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

BUDGETS = (0, 1, 2, 4, 8, 16)
CASES, POOL, DIM, SLOTS, ACT = 32, 8, 8, 8, 4
F = np.float32
EYE = np.eye(ACT, dtype=F)
AREA = np.array([1, 2, 3, 6, 12, 8], dtype=float) / 32


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seed(*keys):
    return int.from_bytes(hashlib.sha256(canonical(keys)).digest()[:8], "little")


def rng(*keys):
    return np.random.Generator(np.random.PCG64(seed(*keys)))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(canonical(obj) + b"\n")
    os.replace(tmp, path)


def load(path):
    return json.loads(Path(path).read_bytes())


def softmax(x):
    a = np.exp(x - x.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def pick(x, i):
    return x[np.arange(len(i)), i]


def dot(x, y):
    return (x * y).sum(-1)
