"""Split network and non-network CPU on one common development cohort per arm."""

import time
from pathlib import Path

from .collect import isolate, location, produce, verify
from .design import FAMILIES, METHODS, extra, key, program
from .format import save
from .reader import Reader


def sample(model, method):
    reader = Reader(model)
    forward = reader.net.forward
    neural = 0.0

    def instrumented(*args, **kwargs):
        nonlocal neural
        start = time.process_time()
        y = forward(*args, **kwargs)
        neural += time.process_time() - start
        return y

    reader.net.forward = instrumented
    # Use an existing cohort and compare predictions separately before accepting.
    import numpy as np

    family = "ridge"
    p = location("development", key(model, method, 0), family)
    log = verify(p)
    arrays, rec = produce(
        reader, program(method, 0), extra(model, method), "development", family, range(8)
    )
    with np.load(p, allow_pickle=False) as z:
        for name in ["actions", "indices"]:
            assert np.array_equal(arrays[name], z[name])
    assert rec["predictions"] == log["predictions"]
    return dict(rec, network_cpu=neural, other_cpu=rec["cpu"] - neural, original_cpu=log["cpu"])


if __name__ == "__main__":
    isolate()
    rec = {}
    for model in FAMILIES:
        for method in METHODS:
            p = location("development", key(model, method, 0), "ridge")
            if not p.with_suffix(".json").is_file():
                continue
            out = Path("evidence/profile") / f"{model}-{method}.json"
            if not out.exists():
                stats = sample(model, method)
                save(out, stats)
                print(model, method, stats["network_cpu"], stats["other_cpu"], flush=True)
