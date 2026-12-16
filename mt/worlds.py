"""Latents are evaluator-only. The player gets candidate vectors and individual replies."""

from dataclasses import dataclass

import numpy as np

from .format import ACT, BUDGETS, CASES, DIM, POOL, F, rng, softmax

DEV = ("ridge", "cones")
TEST = ("sectors", "shells", "tree", "wave")
SOURCE = "envelope"


@dataclass(frozen=True)
class Scene:
    pool: np.ndarray
    exam: np.ndarray
    retest: np.ndarray


def scene(tag, n=16):
    r = rng("inputs", tag)

    def x(*shape):
        return r.uniform(-1, 1, shape + (DIM,)).astype(F)

    return Scene(x(n, POOL), x(len(BUDGETS), CASES), x(CASES))


def rule(family, key, x):
    """A random rule with action names permuted independently of its geometry."""
    r = rng("rule", family, key)
    mix = r.normal(size=(DIM, DIM))
    u, _ = np.linalg.qr(mix)
    z = x @ u
    if family == SOURCE:
        # An upper envelope of four pairs of random affine functions.
        v = x @ r.normal(size=(DIM, 8)) * 0.45 + r.normal(0, 0.2, 8)
        scores = v.reshape(x.shape[:-1] + (4, 2)).max(-1)
    elif family == "ridge":
        scores = -np.abs(z[..., :1] - np.array([-1, -0.3, 0.3, 1]))
    elif family == "cones":
        scores = np.stack((z[..., 0], -z[..., 0], z[..., 1], -z[..., 1]), -1)
    elif family == "sectors":
        # Linear decision boundaries in a two-dimensional latent plane.
        scores = z[..., :2] @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]]) * 0.65
    elif family == "shells":
        # Non-monotone radial bands in a translated subspace.
        d = np.linalg.norm(z[..., :3] - r.normal(0, 0.24, 3), axis=-1, keepdims=True)
        scores = -2 * np.abs(d - np.array([0.42, 0.85, 1.17, 1.63]))
    elif family == "tree":
        i, j, k = r.choice(DIM, 3, replace=False)
        a, b, c = np.moveaxis(x[..., [i, j, k]] - r.uniform(-0.18, 0.18, 3), -1, 0)
        scores = np.stack(
            (np.minimum(a, b), np.minimum(a, -b), np.minimum(-a, c), np.minimum(-a, -c)), -1
        )
    elif family == "wave":
        # Periodic decision surfaces with a random phase and coupling.
        angle = r.uniform(-np.pi, np.pi) + 2.8 * z[..., 0] + 1.5 * np.sin(2.4 * z[..., 1])
        scores = np.cos(angle[..., None] - np.arange(4) * np.pi / 2)
    else:
        raise ValueError(family)
    return softmax(2.0 * scores[..., r.permutation(ACT)]).astype(F)


def start(split, family, block):
    # The visible scene seed has no dependence on any rule. Secrets never enter the reader.
    tag = (split, family, block)
    public = scene(("scene", split, block))
    scored = ("score", tag)
    independent = ("independent", split, block)
    # Rotation-specific crossed allocation of twin labels to the two practice arms.
    schedule = rng("allocation", tag).integers(0, 2, 4)
    return public, scored, independent, schedule


def bank(split, family, blocks):
    """Return fully paired arrays [block x 4 rotations, ...] and reference labels."""
    pools, practice, controls, queries, gold, later, extra, assignments = ([] for _ in range(8))
    for block in blocks:
        public, s, c, schedule = start(split, family, int(block))
        p = rule(family, s, public.pool)
        support = DEV if split == "development" else TEST
        other_family = support[
            int(rng("independent family", split, int(block)).integers(len(support)))
        ]
        alt = rule(other_family, c, public.pool)
        target = rule(family, s, public.exam).argmax(-1)
        delayed = rule(family, s, public.retest).argmax(-1)
        for k in range(4):
            pools.append(public.pool)
            practice.append(np.roll(p, k, -1))
            controls.append(alt)
            queries.append(public.exam)
            gold.append((target + k) % ACT)
            later.append(public.retest)
            extra.append((delayed + k) % ACT)
            assignments.append(schedule[k])
    return tuple(
        map(np.stack, (pools, practice, controls, queries, gold, later, extra, assignments))
    )
