# Method Transfer

[Read the paper](output/pdf/procedure-transfer.pdf) · [Download the LaTeX source](output/pdf/procedure-transfer-source.tar.gz) · [Run the recipient-only archive](output/replay/recipient-only.tar.gz)

Can a frozen donor teach a different frozen model to learn an unfamiliar rule in fewer interactions? **The tested donor fell behind the strongest development-selected baseline.** Its instructions improved accuracy with practice, but the recipients learned more from a simple prototype rule on average.

A local Qwen3-0.6B model ran 12 independent searches on one source environment. Only a four-digit [procedure](procedures.md) crossed to each recipient. It selected a probe, encoded feedback, managed eight memory slots and ordered the evidence. Two separately pretrained readers, a small attention network and a GRU, started empty on each task. They never called the donor.

[Reproduction guide](REPRODUCE.md) · [Locked protocol](protocol.md) · [Held-out assignments](evidence/worlds.jsonl) · [Results](results)

## Findings

The [development lock](https://github.com/nazeeh111/Method-Transfer/commit/150dc15cbe70a70e92fa6fb111b162314454f180) selected IDEA-style prototype rules ahead of Meta-TTL v1 and v4, raw histories and an equally budgeted donor with no source experience. The estimates below give equal weight to discoveries, recipients and task families. Intervals use 10,000 paired resamples of searches and blocks of worlds.

| Outcome | Source donor | IDEA-style rules | Donor minus rules, 95% interval |
|---|---:|---:|---:|
| Normalized area over 0–16 interactions | 35.19% | 37.61% | −2.42 pp [−3.16, −1.57] |
| Gain over cold start at 16 | 13.51 pp | 19.10 pp | −5.59 pp [−6.99, −3.95] |
| Area gained from informative feedback | 10.19 pp | 12.61 pp | −2.42 pp [−3.16, −1.57] |
| Failure to reach 50% accuracy | 61.1% | 48.8% | +12.24 pp [8.15, 16.09] |
| Interactions to 50%, capped at 16 | 13.18 | 12.34 | +0.84 [0.41, 1.26] |

Four indistinguishable starting worlds require incompatible actions on every case. The independent-rule control transcripts were identical across all 16 family-by-rotation combinations in each block. Cold and control means equal 25% exactly. This makes the area and feedback contrasts algebraically identical. The source donor also trailed the no-source donor by 0.91 points in area.

The design extends [Sundaram, Sancaktar and Isola’s work on autonomous context learning](https://arxiv.org/abs/2611.23219). Here the donor searches a finite instruction set. The conclusion concerns two small neural readers and leaves open transfer to general-purpose language models.

One held-out generator shares development geometry. Removing it leaves a difference of −1.62 points [−2.23, −0.95] on three structurally new families. Tree drives this deficit. The two other means favor the donor slightly, with intervals crossing zero. These results apply to the specific readers, procedure space, search and families tested.

- [Crossed histories](results/cross.json) separate the effect of the chosen probes from the effect of interpreting and storing the replies. With baseline histories fixed, the donor's interpretation lowered area by 2.99 points. Changing probes alone was inconclusive.
- [Retention](results/retention.json) survived a fresh process exactly. After two intervening tasks the donor procedures retained 31.66% accuracy versus 37.05% for IDEA. Erasing memory gave 25%.
- [Matched prompts](results/reference_feedback.json) were an exploratory check. Replacing the summaries of a donor’s own trials with summaries from a fixed policy changed 5 of 12 submissions. The area difference was −0.13 points [−0.50, 0.25]. The data do not isolate a benefit or harm from proposal-specific feedback.
- [Independent evaluation](external/README.md) used the unchanged AdaExploreBench dynamic environment and metrics on 32 regenerated episodes. The published 256-case release was inaccessible. The one-pass calibrated contrast was +0.23 points [−1.55, 1.90]. Reinvesting savings gave +0.76 [−0.83, 2.42]. Both comparisons were inconclusive. The one-pass comparison uses different total arithmetic budgets. Only the reinvested projection matches costs. This study is outside the hosted leaderboard.

## Compute and reuse

One donor search, development and 4,096 deployments used **1,496,747,956,224 dense multiply–accumulates**. Search-free competitors spent the savings on predictions without adding interactions. Every method was within 0.018% of the mixed-reader ceiling. With these prediction counts the donor first costs less than the reinvested baselines at 4,097 deployments. There is no finite crossover against a one-pass raw history. This accounting compares logical arithmetic. CPU costs differ, and the [resource log](results/resources.json) reports them separately. Model API spending was **US$0**. The [combined log](results/additional_resources.json) gives 109.84 trillion metered inference MACs across the original study and exploratory checks. Pretraining, incomplete steps and release verification are separate.

## Reproduce

Use a Python 3.12 environment with [the pinned dependencies](requirements.txt). A NumPy-only audit is also available.

```sh
python scripts/receipts.py
python -m scripts.check_panel
python -m scripts.check_followups
python -m mt.replay
PYTHON="$(command -v python)" sh scripts/replay-clean.sh
python -m mt.rebuild --check
```

The sparse replay checks the selected revision and repeats both readers in a second export without Git history or donor files. The [HTTPS checkout test](REPRODUCE.md#1-replay-a-recipient-with-no-donor) also checks that no donor source or discovery blobs entered the local Git object store. The [guide](REPRODUCE.md) covers independent training, source replays, the ambiguity of near-ties on other runtimes, figures and the paper build. See [post-analysis checks](POST_ANALYSIS.md) for exploratory comparisons outside the primary decision.
