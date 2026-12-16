# The procedure interface

A recipient task starts with a zero-filled 8 by 12 float32 array. At each interaction the player sees a pool of eight candidate feature vectors. The reader produces a four-action probability vector for each. The player chooses one index, receives that vector's four utilities and writes to its array. At an exam it sees one new input at a time, may read the array, and outputs an action. Exam outputs are collected by the scorer without calling the update operation.

The portable object is a JSON string of exactly four digits in the range 1 through 6. Each digit selects the corresponding entry in one column. The recipient uses the canonical menu. During discovery the donor sees a different random ordering of each column per search. The decoder translates its outputs to canonical digits before export. The source tasks, trial results, model prompts and orderings stay outside the recipient.

| Digit | Probe | Interpret feedback | Eviction when full | Present context |
|---|---|---|---|---|
| 1 | First in random pool | Utility simplex | Oldest | Chronological |
| 2 | Farthest from memory | One-hot winner | Crowded observation | Nearest last |
| 3 | Largest Gini impurity | Normalize squares | Smallest top-two gap | Farthest last |
| 4 | Impurity times 0.1 plus distance, with the sum inside the product | Normalize square roots | Least surprising | Most confident last |
| 5 | Closest to pool center | Equal mass on top two | Oldest in a largest class | Reverse time |
| 6 | Disagree with local evidence | Normalize positive part of twice the observation minus prediction | Oldest except first | Nearest four |

Distance is mean squared coordinate difference. For digit 4 the exact probe score is `(1 - sum(p*p)) * (0.1 + nearest_distance)`. Ties use the first index, with deterministic NumPy ordering for tied labels. Probe disagreement uses an exponential kernel of rate 6. Surprise uses a leave-one-out kernel of rate 4 for existing rows and the pre-update reader distribution for the proposed row. Each observation is considered for eviction together with existing rows. Empty rows are always removed first. Every score is computed with eight physical rows, including any zero padding.

For example, `3563` picks an uncertain probe, keeps a two-action tie, protects the first example and places distant observations last. No recipient is asked to parse a natural-language instruction. The complete interpreter is [mt/procedure.py](mt/procedure.py). A document containing extra text or a receiver-specific translation is rejected.

## Comparisons

* `transfer` is the final submission from the donor after five source trials. All independent searches count.
* `blind` uses the same model, menu permutation, sampling uniforms, padded length and reply shape. It can revise its proposals without source experience.
* `meta` uses the first Meta-TTL algorithm with a validation expert per source instance, strict local improvement and mean selection.
* `meta4` uses the revised single-expert algorithm. Three trajectory analyses and three proposals share the same six-call allowance.
* `raw` is the fixed procedure `1111`. The full available history is kept through eight observations, then the most recent eight.
* `idea` is a reserved comparator outside the donor language. It infers per-class prototypes, tests disagreement with the learned reader, and updates a running mean for the observed class. Four memory rows hold prototypes and their counts, four hold recent observations. The reader sees class indicators for nonempty prototypes.

Each played task uses only the validated instruction string, the fixed recipient, the current public input and bounded array. The evaluator may log a history for a separate experiment. It cannot feed any part of that history back into the original task. Crossed replay uses only recorded probe inputs and replies to reconstruct the other interpreter's memory. Reset transfers a 384-byte state per condition, with no saved reader activations.

## Limits on interpretation

This is a restricted-program experiment. A four-symbol channel admits 1,296 policies. The menu, search allowance, source player, task generators and fixed verifiers are human-specified experimental machinery. The donor does not synthesize arbitrary text or new software. The two recipients were pretrained for this study, independently of the source using random Fourier functions. They are numerical learners with different architectures. The results concern these checkpoints, the declared rule families and interaction protocol.
