"""Unscored numerical sensitivity. Never use logits to repair or select a policy."""

import numpy as np

from .collect import isolate, location, produce, verify
from .design import FAMILIES, key, program
from .format import save
from .reader import Reader
from .worlds import TEST


def main():
    isolate()
    out = {}
    for m in FAMILIES:
        tag = key(m, "transfer", 0)
        code = program("transfer", 0)
        dest = location("test", tag, TEST[0])
        verify(dest)
        reader = Reader(m)
        with np.load(dest, allow_pickle=False) as z:
            idx = z["indices"]
            acts = z["actions"]
        report = {}
        for n in [1, 2, 4, 8, 16]:
            raw, log = produce(reader, code, 0, "test", TEST[0], range(n))
            dif_idx = idx[:, : n * 4] != raw["indices"]
            dif_act = acts[:, : n * 4] != raw["actions"]
            report[n] = {
                "probe_changes": int(dif_idx.sum()),
                "probes": int(dif_idx.size),
                "first_probe": (int(np.nonzero(dif_idx)[-1].min()) + 1) if dif_idx.any() else None,
                "action_changes": int(dif_act.sum()),
                "actions": int(dif_act.size),
                "macs": log["macs"],
                "cpu": log["cpu"],
            }
        out[m] = report
        print(
            "shape sensitivity", m, {k: v["action_changes"] for k, v in report.items()}, flush=True
        )
    save("evidence/precision.json", out)


if __name__ == "__main__":
    main()
