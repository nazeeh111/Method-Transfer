"""Frozen panel and procedure inventory, shared by the runner and independent auditors."""

from pathlib import Path

from .budget import donor_mac, plan
from .format import canonical, load, save
from .net import FAMILIES
from .procedure import IDEA, RAW, check
from .worlds import DEV, TEST

RUNS = 12
ORIGINAL = ("transfer", "blind", "meta", "raw", "idea")
METHODS = (*ORIGINAL, "meta4")
SPLITS = {"development": (DEV, 8), "test": (TEST, 64)}
RETENTION_BLOCKS = 8
EXTERNAL_GIT = "e0bb7073f88d0d2eeb67b72ece4bc8e90981ffd5"


def program(method, i, root=Path("evidence/procedures")):
    if not 0 <= i < RUNS or method not in METHODS:
        raise ValueError((method, i))
    if method in ("raw", "idea"):
        return RAW if method == "raw" else IDEA
    c = check(load(root / f"{i:02}-{method}.json"))
    if c == IDEA:
        raise ValueError("unexpected code")
    return c


def extra(model, method):
    # Matched donors all have six fixed calls. Even a zero-trial donor cannot
    # save one entire prediction per trajectory. No run log is required here.
    return plan(model, 0 if method in ("raw", "idea") else 6 * donor_mac())["extra"]


def key(model, method, i):
    return f"{model}-{program(method, i)}-{extra(model, method)}"


def freeze():
    from .format import BUDGETS, CASES, POOL

    d = {
        "version": 1,
        "runs": RUNS,
        "methods": ORIGINAL,
        "splits": SPLITS,
        "budgets": BUDGETS,
        "cases": CASES,
        "pool": POOL,
        "models": FAMILIES,
        "retention": RETENTION_BLOCKS,
        "external": EXTERNAL_GIT,
        "inputs": "PCG64 via SHA-256, key recipes in mt/worlds.py and mt/format.py",
        "units": "block count per family, all four rotations, complete twin pairs in test",
        "extras": {m: {a: extra(m, a) for a in ORIGINAL} for m in FAMILIES},
    }
    p = Path("splits.json")
    if p.exists() and canonical(load(p)) != canonical(d):
        raise RuntimeError("existing freeze disagrees")
    save(p, d)
    return d
