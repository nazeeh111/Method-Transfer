"""Fixed-panel estimation with paired, product-weighted cluster resampling."""

from functools import lru_cache

import numpy as np

from .format import AREA, BUDGETS

DRAWS = 10000
SEED = 81023
ENDPOINTS = ("area", "gain", "benefit", "equal_points", "final")


@lru_cache(None)
def weights(nd, nb):
    g = np.random.default_rng(SEED)
    # Multinomial weights equal independent sampling with replacement.
    discoveries = g.multinomial(nd, np.ones(nd) / nd, size=DRAWS) / nd
    blocks = g.multinomial(nb, np.ones(nb) / nb, size=DRAWS) / nb
    return discoveries, blocks


def uncertainty(values):
    """Shape [discovery, block, ...]. Preserve all other pairings."""
    x = np.asarray(values, dtype=float)
    nd, nb = x.shape[:2]
    if not np.isfinite(x).all():
        raise ValueError("missing outcomes")
    wd, wb = weights(nd, nb)
    flat = x.reshape(nd, nb, -1)
    rep = np.empty((DRAWS, flat.shape[-1]))
    for j in range(flat.shape[-1]):
        rep[:, j] = ((wd @ flat[:, :, j]) * wb).sum(1)
    quantiles = np.quantile(rep, [0.025, 0.975], axis=0)
    estimate = flat.mean((0, 1))
    by_run = flat.mean(1)
    by_block = flat.mean(0)
    loo = (nd * estimate[None, :] - by_run) / (nd - 1) if nd > 1 else by_run
    out = []
    for j, mean in enumerate(estimate):
        out.append(
            {
                "mean": float(mean),
                "low": float(quantiles[0, j]),
                "high": float(quantiles[1, j]),
                "se": float(rep[:, j].std(ddof=1)),
                "discovery_sd": float(by_run[:, j].std(ddof=1)) if nd > 1 else None,
                "block_sd": float(by_block[:, j].std(ddof=1)) if nb > 1 else None,
                "leave_one_discovery": [float(loo[:, j].min()), float(loo[:, j].max())],
                "by_discovery": by_run[:, j].tolist(),
            }
        )
    return out


def endpoints(curve):
    """Curve axes end in practice arm (scored, independent) then checkpoint."""
    info, ctrl = curve[..., 0, :], curve[..., 1, :]
    return np.stack(
        [
            info @ AREA,
            info[..., -1] - info[..., 0],
            (info - ctrl) @ AREA,
            info.mean(-1),
            info[..., -1],
        ],
        -1,
    )


def contrast(curve):
    # Input [search,reader,family,block,rotation,arm,budget].
    delta = curve.mean((1, 2, 4))
    q = endpoints(delta)
    result = dict(zip(ENDPOINTS, uncertainty(q), strict=True))
    result["checkpoints"] = uncertainty(delta[..., 0, :])
    return result


def thresholds(curve):
    """Conservative first attainment. No interpolation across missing budgets."""
    info = curve[..., 0, :]
    result = {}
    for level in (0.5, 0.7, 0.9):
        passed = info >= level
        hit = passed.any(-1)
        first = np.argmax(passed, axis=-1)
        times = np.asarray(BUDGETS)[first]
        rates = 1 - hit.mean((1, 2, 4))
        # Restricted mean counts every non-attainer at the last budget.
        spent = np.where(hit, times, BUDGETS[-1])
        result[str(level)] = {
            "failure": uncertainty(rates)[0],
            "attempts": int(hit.size),
            "failed": int((~hit).sum()),
            "attained_cdf": [
                float(v)
                for v in np.maximum.accumulate(passed, axis=-1).reshape(-1, len(BUDGETS)).mean(0)
            ],
            "capped_interactions": uncertainty(spent.mean((1, 2, 4)))[0],
        }
    return result


def gate(est):
    return all(est[k]["low"] > 0 for k in ("area", "gain", "benefit"))


def balance(upfront, per_task):
    """Positive numbers mean more transfer work. Integer solution of U+nh <= 0."""
    if per_task == 0:
        return {"kind": "all" if upfront <= 0 else "never"}
    if per_task < 0:
        return {"kind": "from", "h": max(1, int(np.ceil(upfront / (-per_task))))}
    limit = int(np.floor(-upfront / per_task))
    return {"kind": "through", "h": limit} if limit >= 1 else {"kind": "never"}


def paired_thresholds(treatment, comparator):
    """Compare first passage without removing pairs that fail to reach a target."""
    if treatment.shape != comparator.shape:
        raise ValueError("threshold comparisons require the same world and search axes")
    result = {}
    for q in (0.5, 0.7, 0.9):
        hit = np.stack([a[..., 0, :] >= q for a in (treatment, comparator)])
        observed = hit.any(-1)
        first = np.where(observed, hit.argmax(-1), len(BUDGETS))
        # Failure ranks after a last-budget success. The capped-time statistic
        # charges 16 for both. This avoids extrapolation past the observed curve.
        time = np.asarray((*BUDGETS, BUDGETS[-1]))[first]
        faster = first[0] < first[1]
        slower = first[0] > first[1]
        effects = np.stack(
            (time[1] - time[0], observed[0].astype(int) - observed[1], faster, slower), axis=-1
        )
        intervals = uncertainty(effects.mean((1, 2, 4)))
        result[str(q)] = dict(
            zip(
                ("interactions_saved", "failures_prevented", "earlier", "later"),
                intervals,
                strict=True,
            )
        )
    return result
