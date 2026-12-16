"""Cross-check theoretical dense work against the actual GGUF tensor inventory."""

import hashlib
import os
import struct
from pathlib import Path

import numpy as np

from mt.budget import donor_mac
from mt.format import save

from .search import GGUF, PROMPT

SIZES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def inspect(model):
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != GGUF:
            raise ValueError("unexpected weights")
        f.seek(0)

        def num(fmt):
            layout = struct.Struct("<" + fmt)
            return layout.unpack(f.read(layout.size))[0]

        def string():
            return f.read(num("Q")).decode("utf8", errors="replace")

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                item, n = num("I"), num("Q")
                if item in SIZES:
                    f.seek(n * struct.calcsize("<" + SIZES[item]), 1)
                else:
                    for _ in range(n):
                        value(item)
                return None
            return num(SIZES[t])

        if f.read(4) != b"GGUF" or num("I") != 3:
            raise ValueError("expected a GGUF v3 checkpoint")
        n, k = num("Q"), num("Q")
        meta = {}
        for _ in range(k):
            name = string()
            v = value(num("I"))
            if name.startswith("qwen3.") and isinstance(v, (float, int)):
                meta[name] = v
        tensors = {}
        for _ in range(n):
            name = string()
            shape = [num("Q") for _ in range(num("I"))]
            ty, _offset = num("I"), num("Q")
            tensors[name] = (shape, ty)
    mats = {name: int(np.prod(shape)) for name, (shape, _) in tensors.items() if len(shape) == 2}
    layers = meta["qwen3.block_count"]
    inner = [sum(v for k, v in mats.items() if k.startswith(f"blk.{i}.")) for i in range(layers)]
    assert len(set(inner)) == 1 and layers == 28
    emb = mats["token_embd.weight"]
    logits = mats.get("output.weight", emb)
    steps = PROMPT + 3
    attention = sum(
        (j + 1)
        * 2
        * meta["qwen3.attention.head_count"]
        * meta["qwen3.attention.key_length"]
        * layers
        for j in range(steps)
    )
    cost = steps * sum(inner) + attention + 4 * logits
    assert cost == donor_mac()
    return {
        "sha256": GGUF,
        "tensors": n,
        "metadata": meta,
        "per_layer_matrix_macs": inner[0],
        "output_matrix_macs": logits,
        "attention_macs": attention,
        "prefill": PROMPT,
        "decodes": 3,
        "logit_vectors": 4,
        "macs": cost,
        "projections": {
            k: v for k, v in tensors.items() if k.startswith("blk.0.") or not k.startswith("blk.")
        },
    }


if __name__ == "__main__":
    d = inspect(Path(os.environ["MT_GGUF"]))
    save("evidence/gguf.json", d)
    print("GGUF cross-check", d["tensors"], d["per_layer_matrix_macs"], d["macs"])
