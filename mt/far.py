"""Sensitivity excluding a geometric equivalence identified before score release."""

from .analyze import load_curves
from .design import FAMILIES, METHODS
from .format import load, save
from .stats import contrast, gate, paired_thresholds, thresholds
from .worlds import TEST


def novel(curves, winner, original):
    keep = [j for j, name in enumerate(TEST) if name != "sectors"]
    panel = curves[:, :, :, keep]
    report = {"families": [TEST[j] for j in keep], "methods": {}, "comparisons": {}}
    for m, method in enumerate(METHODS):
        x = panel[m]
        report["methods"][method] = {"summary": contrast(x), "thresholds": thresholds(x)}
        if m:
            diff = panel[0] - x
            est = contrast(diff)
            report["comparisons"][method] = {
                "main": est,
                "pass_all": gate(est),
                "paired_thresholds": paired_thresholds(panel[0], x),
                "by_reader": {
                    name: contrast(diff[:, i : i + 1]) for i, name in enumerate(FAMILIES)
                },
            }
    report["supported"] = all(
        report["comparisons"][m]["pass_all"] for m in (winner, original, "blind")
    )
    report["reader_support"] = {
        model: all(
            gate(report["comparisons"][m]["by_reader"][model]) for m in (winner, original, "blind")
        )
        for model in FAMILIES
    }
    return report


if __name__ == "__main__":
    lock = load("evidence/selection.json")
    assert lock["winner"] == load("results/primary.json")["reference"]
    save("results/unseen.json", novel(load_curves(), lock["winner"], lock["original"]))
