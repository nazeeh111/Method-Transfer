"""History crossing and memory retention. Two separate invocations enforce reset."""

import argparse
import time
from pathlib import Path

import numpy as np

from .collect import isolate, location, store, verify
from .design import FAMILIES, METHODS, RETENTION_BLOCKS, RUNS, extra, key, program
from .format import CASES, F, digest, load, pick
from .play import History, play
from .procedure import choose, empty, restore, write
from .reader import Reader
from .worlds import TEST, bank, rule, scene

ROOT = Path("evidence/diagnostics")
N = 4 * RETENTION_BLOCKS


def captured(model, method, run, family):
    path = location("test", key(model, method, run), family)
    log = verify(path)
    with np.load(path, allow_pickle=False) as z:
        return (
            History(z["x"], z["u"]),
            z["indices"][0, :N],
            z["actions"][0, :N],
            z["memory"],
            log["sha256"],
        )


def validate_history(held, idx, obs):
    # Verify all 16 inputs and replies, not just labels, before crossing them.
    pools, utilities = held[:2]
    t = np.arange(16)[None, :]
    b = np.arange(N)[:, None]
    if not (
        np.array_equal(obs.inputs, pools[b, t, idx])
        and np.array_equal(obs.utilities, utilities[b, t, idx])
    ):
        raise ValueError("recorded history differs from evaluator")


def instrument(reader):
    return reader.calls, time.perf_counter(), time.process_time()


def finish(reader, before, **record):
    count = reader.calls - before[0]
    return dict(
        record,
        predictions=count,
        macs=count * reader.cost,
        api_usd=0,
        seconds=time.perf_counter() - before[1],
        cpu=time.process_time() - before[2],
        model=reader.family,
    )


class ReplayReader:
    """Use the usual eight slots without showing unselected candidates.

    Repeat the recorded input, returning only the prediction at its original
    position. The underlying reader counts physical calls. The interaction
    loop counts only the one logical query per recorded observation.
    """

    def __init__(self, reader, idx):
        self.reader = reader
        self.idx = idx
        self.step = 0
        self.calls = 0

    def __call__(self, code, mem, x, passes=1, bonus=0):
        self.calls += len(x) * (passes * x.shape[1] + bonus)
        if x.shape[1] == 1:
            probs = self.reader(code, mem, np.repeat(x, 8, axis=1))
            p = pick(probs, self.idx[:, self.step])
            self.step += 1
            return p[:, None]
        return self.reader(code, mem, x, passes, bonus)


def cross(reader, run, probe, interp, family):
    """Keep x and y, never the first policy's predictions, memory or query schedule."""
    model = reader.family
    p = key(model, probe, run)
    q = key(model, interp, run)
    path = ROOT / "cross" / (p + "__" + q) / (family + ".npz")
    if path.is_file() and path.with_suffix(".json").exists():
        verify(path)
        return
    obs, idx, actions, memory, checksum = captured(model, probe, run, family)
    data = bank("test", family, range(RETENTION_BLOCKS))
    validate_history(data, idx, obs)
    spec = program(interp, run)
    budget = extra(model, interp)
    before = instrument(reader)
    outcome = play(ReplayReader(reader, idx), spec, data[3], None, None, budget, obs)
    # A second unaugmented pass makes a symmetric readout-cost diagnostic.
    equal = (
        play(ReplayReader(reader, idx), spec, data[3], None, None, 0, obs) if budget else outcome
    )
    arrays = {"actions": outcome.actions, "single": equal.actions}
    assert np.array_equal(outcome.history.inputs, obs.inputs)
    assert np.array_equal(outcome.history.utilities, obs.utilities)
    info = finish(
        reader,
        before,
        probe=p,
        interpreter=q,
        family=family,
        source_sha=checksum,
        input_sha=digest(obs.inputs.tobytes() + obs.utilities.tobytes()),
    )
    if p == q:
        # A selected-probe replay can use a different physical matrix shape.
        info.update(
            diagonal_differences=int(np.count_nonzero(outcome.actions != actions)),
            max_abs_state=float(np.abs(outcome.memory - memory).max()),
        )
        if info["diagonal_differences"] or info["max_abs_state"] > 2e-6:
            raise ValueError(("reconstructed diagonal needs investigation", info))
    store(path, arrays, info)
    print("cross", p, q, family, flush=True)


def interference(reader, code, family, memory):
    """Two new worlds, two probes each. No task-keyed storage or restoration."""
    for j in range(2):
        other = TEST[(TEST.index(family) + j + 1) % len(TEST)]
        pools = []
        utilities = []
        for b in range(RETENTION_BLOCKS):
            k = ("intervene", family, b, j)
            x = scene(k, n=2).pool
            u = rule(other, k, x)
            pools.extend([x] * 4)
            utilities.extend([u] * 4)
        for t in range(2):
            candidates = np.stack(pools)[:, t]
            p = reader(code, memory, candidates)
            a = choose(code, memory, candidates, p)
            memory = write(
                code, memory, pick(candidates, a), pick(np.stack(utilities)[:, t], a), pick(p, a)
            )
    return memory


def retain(reader, method, run, family):
    model = reader.family
    tag = key(model, method, run)
    dest = ROOT / "carry" / tag / (family + ".npz")
    if dest.is_file() and dest.with_suffix(".json").exists():
        verify(dest)
        return
    code = program(method, run)
    obs, idx, _, saved, checksum = captured(model, method, run, family)
    data = bank("test", family, range(RETENTION_BLOCKS))
    validate_history(data, idx, obs)
    # Independently check the logged history. Only the directly captured
    # memory from primary practice enters the retention conditions.
    before = instrument(reader)
    memory = empty(N)
    replay = ReplayReader(reader, idx)
    for i in range(16):
        x = obs.inputs[:, i]
        pred = replay(code, memory, x[:, None])[:, 0]
        memory = write(code, memory, x, obs.utilities[:, i], pred)
    drift = float(np.abs(saved - memory).max())
    if drift > 2e-6:
        raise ValueError(("practice reconstruction did not match", drift))
    memory = restore(saved.astype("<f4").tobytes(), N)
    immediate = reader(code, memory, data[5]).argmax(-1).astype(np.uint8)
    after = interference(reader, code, family, memory.copy())
    # Only the two alternative memory snapshots may be read by the reset player.
    for state in (memory, after):
        assert state.shape == (N, 8, 12) and state.dtype == F
    info = finish(
        reader,
        before,
        tag=tag,
        family=family,
        source_sha=checksum,
        immediate=immediate.tolist(),
        replay_max_abs_state=drift,
        bytes_per_task=384,
        state_before=digest(memory.tobytes()),
        state_after=digest(after.tobytes()),
    )
    store(dest, {"clean": memory, "interference": after}, info)
    print("carry", tag, family, flush=True)


def reset(reader, method, run, family):
    model = reader.family
    tag = key(model, method, run)
    source = ROOT / "carry" / tag / (family + ".npz")
    dest = ROOT / "reset" / tag / (family + ".npz")
    if dest.is_file() and dest.with_suffix(".json").exists():
        verify(dest)
        return
    code = program(method, run)
    # The fresh process gets one binary memory per condition. It never needs
    # original histories, predictions, checkpoint summaries or intervention data.
    with np.load(source, allow_pickle=False) as z:
        assert set(z.files) == {"clean", "interference"}
        conditions = {k: restore(z[k].astype("<f4").tobytes(), N) for k in z.files}
    conditions["erased"] = empty(N)
    x = np.stack(
        [scene(("scene", "test", b)).retest for b in range(RETENTION_BLOCKS) for _ in range(4)]
    )
    before = instrument(reader)
    acts = {k: reader(code, m, x).argmax(-1).astype(np.uint8) for k, m in conditions.items()}
    assert np.array_equal(
        acts["erased"],
        np.broadcast_to(acts["erased"][::4, None], (RETENTION_BLOCKS, 4, CASES)).reshape(N, CASES),
    )
    # Read the reference outputs only after the fresh predictions have finished.
    old = verify(source)
    if not np.array_equal(acts["clean"], old["immediate"]):
        raise ValueError("serialization changed predictions")
    store(
        dest,
        acts,
        finish(reader, before, source_sha=old["sha256"], tag=tag, family=family, reset_exact=True),
    )
    print("reset", tag, family, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cross", "carry", "reset"))
    ap.add_argument("--model", choices=FAMILIES, nargs="+", default=FAMILIES)
    ap.add_argument("--method", choices=METHODS, nargs="+")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=RUNS)
    ap.add_argument("--available", action="store_true")
    a = ap.parse_args()
    isolate()
    if a.method is not None and a.stage == "cross":
        raise ValueError("only the locked comparator is eligible")
    methods = a.method or ["transfer", load("evidence/selection.json")["winner"]]
    for model in a.model:
        reader = Reader(model)
        seen = set()
        for i in range(a.start, a.stop):
            for fam in TEST:
                for method in methods:
                    try:
                        if a.stage == "cross":
                            for other in methods:
                                k = (key(model, method, i), key(model, other, i), fam)
                                if k not in seen:
                                    cross(reader, i, method, other, fam)
                                    seen.add(k)
                        else:
                            k = (key(model, method, i), fam)
                            if k not in seen:
                                (retain if a.stage == "carry" else reset)(reader, method, i, fam)
                                seen.add(k)
                    except FileNotFoundError:
                        if not a.available:
                            raise


if __name__ == "__main__":
    main()
