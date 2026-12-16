"""Exact dense MAC budget, separated from machine-dependent time and API spend."""

from .format import ACT, BUDGETS, CASES, DIM, POOL, SLOTS
from .net import macs

REUSE = 4096
DEV = 128
QUERIES = 16 * POOL + len(BUDGETS) * CASES
WIDTH = 448
TRIAL_COST = QUERIES * SLOTS * (DIM + ACT)
# Six initial validation tasks, six local pairs and up to six full validations.
MAX_TRIALS = 6 + 6 * (2 + 6)


def donor_mac(width=WIDTH):
    """Qwen3 0.6B, causal attention, four requested full logits.

    448 prefills followed by three one-token decodes. The fourth sampled
    token is never fed back. Embedding lookup is not a dense multiplication.
    """
    states = width + 3
    projections = 1024 * (2048 + 1024 + 1024 + 2048 + 3 * 3072)
    causal = states * (states + 1) // 2 * 2 * 16 * 128
    return 28 * (states * projections + causal) + 4 * 151936 * 1024


LIMIT = 6 * donor_mac() + MAX_TRIALS * TRIAL_COST


def charge(log):
    if not log:
        return 0
    if not log["done"] or len(log["calls"]) != 6 or len(log["trials"]) > MAX_TRIALS:
        raise ValueError("bad discovery ledger")
    if any(c["padded"] != WIDTH or len(c["logits"]) != 4 for c in log["calls"]):
        raise ValueError("decoder workload drift")
    if any(t["queries"] != QUERIES for t in log["trials"]):
        raise ValueError("source workload drift")
    return sum(donor_mac(c["padded"]) for c in log["calls"]) + len(log["trials"]) * TRIAL_COST


def plan(family, discovery, horizon=REUSE):
    if not 0 <= discovery <= LIMIT:
        raise ValueError("discovery overspent")
    unit = macs(family)
    # The common discovery allowance is divided among both architectures.
    # Buy whole predictions per trajectory, spending partial passes in order.
    extra = (LIMIT - discovery) // ((horizon + DEV) * unit)
    per = unit * (QUERIES + extra)
    return {
        "discovery": discovery,
        "horizon": horizon,
        "mac_per_prediction": unit,
        "extra": extra,
        "development": DEV * per,
        "recipient": per,
        "total": discovery + (horizon + DEV) * per,
        "cap": LIMIT + (horizon + DEV) * QUERIES * unit,
        "remainder": LIMIT - discovery - (horizon + DEV) * unit * extra,
    }


def doses(extra):
    """Spread test-time transformations across all scoring checkpoints.

    Keep the primary probe policy unchanged. Only scored predictions are ensembled.
    """
    full, part = divmod(extra, len(BUDGETS) * CASES)
    return [
        (1 + full, part // len(BUDGETS) + int(i < part % len(BUDGETS))) for i in range(len(BUDGETS))
    ]
