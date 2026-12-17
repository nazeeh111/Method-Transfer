"""NumPy-only independent checks on the exploratory contrasts."""

from pathlib import Path

import numpy as np

from .check_panel import BUDGETS, check, curve, integration, labels, paired_interval, panel, read


def verify_estimate(values, record):
    check(paired_interval(values), [record[k] for k in ("mean", "low", "high")])


def verify_comparison(change, record):
    by_block = change.mean((1, 2))
    verify_estimate(integration(by_block), record["area"])
    verify_estimate(by_block[:, :, -1] - by_block[:, :, 0], record["gain"])


def verify_feedback(data, methods, spec, keep, reference):
    report = read("results/reference_feedback.json")
    tasks, n = spec["splits"]["test"]
    alt = np.empty_like(data[0])
    for i, row in enumerate(report["rows"]):
        code = read(f"evidence/reference_feedback/procedures/{i:02}-transfer.json")
        if row["reference_feedback"] != code or i != row["run"]:
            raise ValueError("incorrect follow-up order")
        for j, m in enumerate(spec["models"]):
            name = f"{m}-{code}-0"
            root = (
                "evidence/rollouts"
                if Path("evidence/rollouts/test", name).is_dir()
                else "evidence/reference_feedback/rollouts"
            )
            for f, t in enumerate(tasks):
                alt[i, j, f] = curve("test", t, n, name, root)[:, 0, :]
    verify_comparison(data[0] - alt, report["original_minus_reference"])
    verify_comparison(
        data[0][:, :, keep] - alt[:, :, keep], report["unseen_original_minus_reference"]
    )
    verify_comparison(alt - data[methods.index(reference)], report["reference_minus_selected"])
    verify_comparison(alt - data[methods.index("blind")], report["reference_minus_blind"])
    print("Matched the four exploratory donor comparisons")


def verify_ties(data, methods, spec, keep):
    report = read("results/ties.json")
    tasks, n = spec["splits"]["test"]
    tree = tasks.index("tree")
    alt = data.copy()
    gold = labels("test", "tree", n)
    for im, method in enumerate(methods):
        if method in ("idea", "raw"):
            continue
        for i in range(spec["runs"]):
            c = read(f"evidence/procedures/{i:02}-{method}.json")
            if c[1] != "5":
                continue
            for j, m in enumerate(spec["models"]):
                with np.load(f"evidence/ties/{m}-{c}-0.npz", allow_pickle=False) as archive:
                    right = archive["actions"] == gold
                alt[im, i, j, tree] = right.reshape(n, 4, 6, 32).mean((1, 3))
    for name, tables in report["contrasts"].items():
        orig = data[0] - data[methods.index(name)]
        switched = alt[0] - alt[methods.index(name)]
        for group, k in (("full", list(range(len(tasks)))), ("tree", [tree]), ("unseen", keep)):
            for tag, x in (
                ("published", orig),
                ("reversed", switched),
                ("change", switched - orig),
            ):
                verify_comparison(x[:, :, k], tables[group][tag])
    print("Matched all tie-convention comparisons")


def fractional_pass(actions, j, extra, terminal):
    """Allocate extra predictions by cycling through checkpoints then cases."""
    width = actions.shape[-1]
    checkpoints = 1 if terminal else len(BUDGETS)
    complete, remainder = divmod(extra, width * checkpoints)
    column = np.arange(width)
    ranks = column * checkpoints + (0 if terminal else j)
    pass_index = complete + (ranks < remainder).astype(int)
    return actions[pass_index[:, None], np.arange(actions.shape[1])[None, :], column[:, None]].T


def verify_repricing(data, spec):
    report = read("results/readout.json")
    tasks, n = spec["splits"]["test"]
    transfer = integration(data[0].mean((1, 2)))
    comparisons = 0
    for method in ("raw", "idea"):
        cases = {k: v for k, v in report[method].items() if isinstance(v, dict)}
        curves = {k: np.zeros((n, len(BUDGETS)), dtype=float) for k in cases}
        for model in spec["models"]:
            for fam in tasks:
                gold = labels("test", fam, n)
                for j, probes in enumerate(BUDGETS):
                    path = Path("evidence/readout", model, method, fam, f"{probes:02}.npz")
                    with np.load(path, allow_pickle=False) as z:
                        a = z["actions"]
                    for k, row in cases.items():
                        result = fractional_pass(a, j, row["extra"][model], k == "terminal")
                        curves[k][:, j] += (result == gold[:, j]).reshape(n, 4, 32).mean((1, 2))
        for k, obs in curves.items():
            expected = integration(obs / (len(spec["models"]) * len(tasks)))
            verify_estimate(transfer - expected, cases[k]["delta"])
            comparisons += 1
    print("Matched", comparisons, "repriced area estimates and intervals")


def main():
    spec = read("splits.json")
    methods = [*spec["methods"], "meta4"]
    scored = panel(spec, "test", methods)[..., 0, :]
    keep = [j for j, f in enumerate(spec["splits"]["test"][0]) if f != "sectors"]
    verify_ties(scored, methods, spec, keep)
    verify_feedback(scored, methods, spec, keep, read("evidence/selection.json")["winner"])
    verify_repricing(scored, spec)


if __name__ == "__main__":
    main()
