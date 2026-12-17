# Reproduction guide

Use a fresh checkout with CPython 3.12. The recorded machine used macOS on arm64, Python 3.12.13, CPU PyTorch 2.6.0 and NumPy 2.3.5. Run from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q
```

Use ordinary Python without `-O` so verification assertions run. No model account or API credential is needed.

## 1. Replay a recipient with no donor

```sh
python -m mt.replay
python -m mt.replay --model gru --whole
```

The first command reads one four-digit program, the public attention checkpoint, scalar workload counts and a recipient receipt. It substitutes the first block for all other blocks in the original numerical batch. All copies must recover the reference world’s actions and probes. The second command replays the GRU on the full original cohort. The receipt has action and probe arrays, a hash and timing counters. The independent counter reconstructs the mixed-reader total from model dimensions, the number of discovery calls, source trials, horizon and recipient predictions. A per-reader projection is included separately.

To verify this with donor files physically absent from the working directory, run the following from the checkout.

```sh
PYTHON="$(command -v python)" sh scripts/replay-clean.sh
```

This clones the current Git revision into a new directory under ignored `work/`. Its sparse checkout contains the recipient package, weights, one program, meter and two sets of receipts. The script runs both readers on the isolated block in this checkout and again on the entire cohort in a second, explicitly enumerated export with no Git metadata. It uses a fresh home directory, strips inherited credentials and checks for modifications before and after replay. It accepts an optional Git URL and expected SHA. For example, in a release checkout use `PYTHON="$(command -v python)" sh scripts/replay-clean.sh https://github.com/nazeeh111/Method-Transfer.git "$(git rev-parse HEAD)"`. For an HTTPS source the script requests a blob-filtered clone, disables lazy fetching after checkout and verifies that no local Git object is a donor code or search data blob. Git may report that some objects are absent. A local-path clone omits donor files from its work tree but can have a complete object database. A `verification.json` in the printed directory records the revision, object check, decision digests and recomputed charges. The Python runtime also rejects donor file opens, donor imports, network connections and subprocesses during play. These checks prevent accidental dependencies. They are not an operating-system security boundary.

A smaller option is to extract [the recipient-only archive](output/replay/recipient-only.tar.gz). It includes all 12 unchanged transfer procedures, both readers, their scalar ledgers and the matching action records. Run the two commands above at the root of that export. From the full repository, `python scripts/package_recipient.py --check --replay` compares the packaged bytes with the individual files and then runs the full wave cohorts for both readers and the twelfth program in a fresh directory. Rebuild the archive with `python scripts/package_recipient.py`.

The reference batch shape matters. In one smaller attention replay, a nearly tied uncertainty score changed the third probe. Changing the matrix dimensions can change CPU rounding and later adaptive choices. See [shape sensitivity](evidence/precision.json). We require exact discrete actions on the reference runtime and compare saved numerical state within an absolute tolerance of 0.000002. Cross-platform changes should be investigated and reported.

## 2. Rebuild the analysis

```sh
python scripts/receipts.py
python -m mt.manifest --verify
python -m mt.rebuild
python -m scripts.check_panel
python -m scripts.check_followups
python -m donor.verify
python -m donor.reference --verify
```

The receipt checker covers exact file membership, all compressed arrays, native replays, program identities and hashes. The task audit regenerates the split, verifies score and control digests, and checks input disjointness. The analysis rebuild verifies the development choice before scoring test actions, independently tallies costs, recomputes all statistics, writes CSVs and produces the figure PDFs and LaTeX tables. Use `python -m mt.rebuild --check` to additionally require byte-identical analysis files on a matching runtime. Different math, font or compression libraries can affect serialization.

The NumPy-only check reads the action archives, regenerates the labels with the public generator, integrates with NumPy's trapezoidal rule and recomputes all 30 paired primary endpoint intervals across the two panels. It uses neither the main estimator nor a model runtime. The companion NumPy audit checks the tie, pricing and prompt-matched contrasts, including an independent implementation of the partial-pass allocation. The additional reselection sensitivity resamples the discoveries jointly and the development and test blocks independently, always choosing a comparator using development only. Paired threshold differences retain failures and charge the last budget for each missed target.

The last two commands re-execute primary and exploratory discovery from saved six-way logits. They check exact prompts, coupled uniform draws, softmax sampling, source episodes, program decoding and expert selection. They do not rerun Qwen. The calibrated backend repetitions and the from-scratch instructions below cover that separately.

## 3. Compile the submission

```sh
python paper/build.py --render
```

The builder archives only the LaTeX inputs and figure PDFs, extracts that archive in a new directory and compiles the extracted source. It uses pdfLaTeX when installed, otherwise Tectonic. You can pass `--engine tectonic --bundle /path/to/tex-resources` for an offline Tectonic bundle. The optional rendering step uses Poppler's `pdftoppm`. Check the printed build directory for page images. The distributable PDF, source tarball and checksums are in `output/pdf/`. The archive has a root `main.tex`, standard packages and an inline bibliography. No Python process or network access is needed during TeX compilation with the packages installed.

## 4. Generate new receipts

The experimental CLIs resume completed receipts. For a fresh run use a **separate new directory** containing only the tracked code and configuration, with fresh output paths. The following command keeps the original evidence intact and leaves both pretraining and discovery to be rerun.

```sh
mkdir -p work
new=$(mktemp -d "$PWD/work/from-source-XXXXXX")
git archive HEAD mt donor external tests scripts paper requirements.txt splits.json protocol.md POST_ANALYSIS.md pytest.ini | tar -xf - -C "$new"
cd "$new"
mkdir -p work
python -m mt.pretrain
python scripts/check_pretraining.py --record
```

To reuse only the frozen recipient weights instead, include `weights` in the archive and skip pretraining. The two PyTorch state dictionaries contain only float32 arrays. The training job saves optimizer and RNG checkpoints every 200 steps under ignored `work/`. No experimental examples enter pretraining. To independently reconstruct both checkpoints from an existing checkout, use `python scripts/check_pretraining.py`. It copies only the initializer, training loop, networks and numerical primitives into an ignored directory with an empty home. The check compares all checkpoint bytes and non-timing training fields. Pass `--record` when collecting a new receipt for an independent run.

For actual model discovery, obtain the Qwen3-0.6B Q4_K_M GGUF separately. Only the recorded hash below is accepted. The local CPU client uses the batch API from llama.cpp at a fixed revision.

```sh
git clone https://github.com/ggml-org/llama.cpp.git work/llama
git -C work/llama checkout --detach aa16847d7c49c1094d076dc8e1cdd2413b485a98
cmake -S work/llama -B work/backend -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build work/backend --config Release --target llama
export LLAMA_SRC="$PWD/work/llama"
export LLAMA_LIB="$PWD/work/backend/bin"
export MT_GGUF="/path/to/qwen3-0.6b.gguf"
sh donor/build.sh
python -m donor.inspect_model
python -m donor.search
python -m donor.balanced
python -m donor.calibrate
python -m donor.calibrate --out evidence/backend_repeat.json
python -m donor.verify
python -m donor.replicate --start 0 --stop 1
python -m donor.reference
python -m donor.reference --verify
```

The GGUF SHA-256 is `7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa`. The build command may place the shared libraries in a platform-specific output directory. Set `LLAMA_LIB` accordingly. We used a CPU-only build with four backend threads. A different backend, quantization or even reduction order may change sampled programs. Check intermediate results against the released traces before comparing scores.

Both calibrations use the first and last prompts from the same three searches and include backend startup. The original study ran the second calibration after an interruption. The second timing is a sensitivity check. Neither time determines the frozen arithmetic allocation.

For a separate repeat with live model inference, run `python -m donor.replicate` with the same backend after discovery. This starts each search from scratch in a fresh process for the backend. It compares every non-timing field with the first search and never updates the original procedure. The study uses `--start 0 --stop 1` to repeat all four arms of the first search group. Omitting the range reruns every group. Each completed search has its own checkpoint under `evidence/replication`. The original verification encountered a temporary-directory cleanup failure after the six decisions of the first repeat. The recovered choices and elapsed times are recorded separately in `evidence/repeat_recovery.json`. We include those six calls in physical work, exclude them from the sample, and require a new complete repeat for the comparison.

The main discovery command covers the source donor, matched blind donor and first Meta-TTL version. The balanced command covers the revised version. Both accept half-open `--start` and `--stop` search ranges, and write a checkpoint after each call. Never assign the same unfinished search to two writers. The recipient jobs below accept `--available` during discovery. Repeat without that option to require completeness. A deterministic duplicate program with the same reader and budget shares its physical execution. The deployment ledger still charges a fresh run.

```sh
unset MT_GGUF LLAMA_SRC LLAMA_LIB
python -m mt.manifest
python -m mt.collect
python -m mt.lock
python -m mt.account
python -m mt.diagnostics cross
python -m mt.diagnostics carry
python -m mt.diagnostics reset
python -m mt.profile
python -m mt.precision
python -m mt.sensitivity
python -m mt.terminal
python -m donor.probe_source
python -m mt.tie_check
python -m mt.readout_sensitivity
python -m mt.reference_feedback
```

The last three recipient checks implement the [exploratory follow-up](POST_ANALYSIS.md). They never replace results of the main study. `mt.tie_check` probes the effect of the index preference on ties for second place. It expects NumPy 2.3.5 on the reference platform. `mt.readout_sensitivity` checkpoints one exam at a time. It extends both the ensemble sweep and fixed stopping budgets to the full set of blocks. `mt.reference_feedback` plays the unchanged exports from the additional donor condition, reusing identical deterministic deployments when available. `donor.reference` and `mt.reference_feedback` keep the primary filenames inside a separate `evidence/reference_feedback/` directory. Only the primary comparator is used in scoring. To reproduce just the original experiment, use [the earlier release of primary data and code](https://github.com/nazeeh111/Method-Transfer/tree/1eafdd2a6c54a2768739b0382648a9b8e61e912d).

The terminal sensitivity reuses verified probe histories to give the two search-free methods the full reinvestment allowance on a single exam at a time. Each entry in `results/terminal.csv` represents a separate fixed stopping budget. Prices in `results/terminal.json` retain the original development stage.

Keep carry and reset in different processes. The source diagnostic evaluates each submitted procedure, all five of its proposals and one random program per search on the same 32 new source instances. It compares the final submission with the first proposal, the proposal that scored highest during discovery, and the mean of all five. It sends no information back to the learner. For the generated independent episodes, follow [external/README.md](external/README.md), including the reinvestment run and the separate native replay. With those files in place, run `python -m mt.rebuild`. Only a complete new study should create its own receipt manifest using `python scripts/receipts.py --seal`. Runtimes, numerical sensitivity and checksum changes belong to that new study.

## Where the records live

| Directory or file | Contents |
|---|---|
| [protocol.md](protocol.md), [splits.json](splits.json) | Initial design, pre-score amendments, budgets and splits |
| [evidence/worlds.jsonl](evidence/worlds.jsonl) | One row per family and matched block, seeds, assignment and input digests |
| [evidence/replication](evidence/replication) | Separate live searches, fresh backend timings and exact non-timing digests |
| [evidence/procedures](evidence/procedures) | Canonical programs with no transcripts |
| [evidence/discovery](evidence/discovery) | Source-only prompts, six-way logits, random draws, tried programs and validation decisions |
| [evidence/rollouts](evidence/rollouts) | Per-reader checkpoints, stored actions, indices and traces for the diagnostic subset |
| [evidence/diagnostics](evidence/diagnostics) | Crossed history, bounded state and fresh-process reset records |
| [evidence/selection.json](evidence/selection.json) | Comparator selection using development files only |
| [evidence/costs.json](evidence/costs.json) | Per-method deployment charges, reader shapes, unique execution totals |
| [results/resources.json](results/resources.json) | Physical study records by stage, pretraining and API expenditure |
| [evidence/readout](evidence/readout), [results/repricing.csv](results/repricing.csv) | Full-panel prediction prefixes and contrasts at alternative prices |
| [results/ties.json](results/ties.json) | Top-two cutoff counts, changed decisions and opposite index rule |
| [results/reference_feedback.json](results/reference_feedback.json) | Prompt-matched control, paired contrasts and logical charges |
| [results/additional_resources.json](results/additional_resources.json) | Additional metered work and combined physical inference totals |
| [results](results) | Recomputed estimates and machine-readable figures |

The axes of a test action array are practice condition, world, checkpoint and fresh case. Practice index 0 denotes informative feedback after undoing the randomized copy assignment. A world's index is four times the block index plus the label rotation. Probe indices use the same first two axes followed by time. The memory, selected inputs and utilities stored for diagnostics use the first eight matched blocks. The reader never receives the score table or references to these directories.
