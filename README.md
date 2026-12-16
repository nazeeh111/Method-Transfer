# Method Transfer

Can a frozen donor teach another model how to learn from feedback? The experiment sends four instructions to the recipient. They choose a probe, turn feedback into evidence, decide what fits in eight slots, and order the evidence for prediction. The task, feedback and answers stay behind.

This first working version runs the source environment and constrained local donor, defines held-out worlds, and trains two small neural recipients. It contains no outcome claim. See the [design](protocol.md).

## Check the experiment

Use Python 3.12 and install the [dependencies](requirements.txt) in a fresh environment.

```sh
python -m mt.pilot
python -m pytest -q
python -m mt.pretrain
```

The pilot requires only NumPy. It runs the source kernel reader twice and checks exact replay. Pretraining is independent of source discovery and uses a stationary Fourier-series prior. The recipient module reads only the resulting arrays and procedure.

## Rebuild discovery

Use llama.cpp at `aa16847d7c49c1094d076dc8e1cdd2413b485a98` with CPU shared libraries. Set `LLAMA_SRC` and `LLAMA_LIB` to its source directory and library directory. Point `MT_GGUF` to the Qwen3-0.6B Q4_K_M weights with SHA-256 `7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa`. Weights and build products for the donor are excluded.

```sh
sh donor/build.sh
python -m donor.search
```

Each completed decision is checkpointed. The search stops if the pinned model hash fails. Generated procedures are separate from source records. External benchmark inputs are generated locally from the pinned upstream sampler in [external/generate.py](external/generate.py).
