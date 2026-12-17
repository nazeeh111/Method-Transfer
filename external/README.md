# Independent evaluation

This is a generated extension using the official [AdaExploreBench](https://github.com/HKUST-KnowComp/AdaExploreBench/tree/e0bb7073f88d0d2eeb67b72ece4bc8e90981ffd5) sampler, environment and metrics. The [hosted test split](https://huggingface.co/datasets/RuiWangRory/AdaExploreBench) of 256 episodes was unavailable and is not bundled. The fixture covers finance, logistics, manufacturing and retail. The hosted release also covers finance and manufacturing, with healthcare and cybersecurity in place of logistics and retail. Results here cannot be compared as leaderboard scores.

Use the pinned checkout in a separate environment with the repository requirements and the upstream Python dependencies. The commands assume a POSIX shell in the root of this project.

```sh
git clone https://github.com/HKUST-KnowComp/AdaExploreBench.git work/ada
git -C work/ada checkout --detach e0bb7073f88d0d2eeb67b72ece4bc8e90981ffd5
python -m pip install -r external/requirements.txt
export PYTHONPATH="$PWD:$PWD/work/ada:$PWD/work/ada/src"
(cd work/ada && python ../../external/generate.py ../independent)
python -m external.seal
python -m external.evaluate
python -m external.evaluate --reinvest
python -m external.rejudge --receipts evidence/rejudged.json
```

The generator scans each finite core catalog in order, keeps the first two successes and checkpoints both successes and failures. It augments the six-field fixtures with two ineligible distractors as in the upstream tests. The solver has a longer timeout. All numeric acceptance tests, branch sampling, case counts and the released default runtime configuration stay in force. We supply only a generic change description. The language-model-based review and release selection steps of upstream dataset construction are outside this replication.

The adapter uses field ranges from the public specification, feasible typical-range candidates, one probe per window and the returned four utilities. It chooses all eight decisions in a batch together. It discards the action feedback. The native evaluator still returns utilities and masks past evaluation cases. There is no private oracle access in the player, no inserted cold evaluation and no manual change notification. This uses the baseline interface. Provider-only recognition questionnaires are outside the policy evaluation. Scores use the original episode metrics for 12 windows and 96 decisions.

For a fresh scoring check on a release checkout, pass a new path such as `--receipts work/rejudged-again.json` to `external.rejudge` and compare the result with `evidence/rejudged.json`. Reusing an existing receipts file resumes matching entries.

Before the first native run, use `python -m external.seal` to record the generated episode digests or verify them against the published manifest. Repeating `python -m external.evaluate --reinvest` evaluates the two search-free procedures with the additional predictions allowed by the primary reuse horizon. This is a separate sensitivity run. The primary external comparison uses one model pass per action and a shared native interaction schedule. It determines external corroboration and leaves 87.22% of the projected ceiling unspent for IDEA. The secondary projection retains the actual development stage and replaces the 320 main predictions per deployment with the 192 base native predictions and the same reinvestment. It uses the original 4,096-use horizon for pricing. The independent sample still consists of 32 episodes. The reinvested method costs are within 0.019% of the projected ceiling. The native run does not enter the fixed-rule transfer decision.
