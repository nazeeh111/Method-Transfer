"""Numerical LaTeX fragments and CSV files from verified outcomes."""

import csv
from pathlib import Path

from .design import FAMILIES, METHODS
from .figures import NAMES, render
from .format import BUDGETS, load
from .worlds import TEST


def pct(x):
    return f"{100 * x:.2f}"


def ci(x, signed=False):
    estimate = f"{100 * x['mean']:+.2f}" if signed else pct(x["mean"])
    return "$" + estimate + r"\;[" + pct(x["low"]) + r",\, " + pct(x["high"]) + "]$"


def emit(folder, name, rows):
    folder.mkdir(exist_ok=True, parents=True)
    rendered = "\n".join(" & ".join(row) + r" \\" for row in rows)
    macro = r"\newcommand{\Rows" + name.title() + "}{%\n" + rendered + "%\n}\n"
    (folder / (name + ".tex")).write_text(macro)


def csvfile(root, name, rows):
    root.mkdir(exist_ok=True, parents=True)
    with (root / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def columns(s):
    return {k: s[k] for k in ("mean", "low", "high", "se", "discovery_sd", "block_sd")}


def tables(
    p, lock, cross, ret, nat, nat2, src, sens, counts, resource, select, far, paper, results
):
    folder = paper / "tables"
    winner = p["reference"]
    base = p["original_reference"]
    stats = p["methods"]
    candidate = stats["transfer"]
    c = p["comparisons"][winner]["main"]
    ordered = ("transfer", winner) + tuple(m for m in METHODS if m not in ("transfer", winner))
    curve_csv, contrast_csv, cost_csv, cells_csv = [], [], [], []
    primary, comp, thresholds, external, cost, source = [], [], [], [], [], []
    for m in ordered:
        u = stats[m]["uncertainty"]
        name = NAMES[m]
        primary.append(
            [
                name,
                pct(lock["macro"][m]),
                ci(u["area"]),
                pct(u["final"]["mean"]),
                pct(u["gain"]["mean"]),
                pct(u["benefit"]["mean"]),
                pct(u["equal_points"]["mean"]),
            ]
        )
        v = stats[m]["thresholds"]
        thresholds.append(
            [name]
            + [f"{v[str(q)]['failure']['mean'] * 100:.1f}" for q in (0.5, 0.7)]
            + [
                f"{v['0.9']['failed']:,}",
                f"{v['0.5']['capped_interactions']['mean']:.2f}",
                f"{stats[m]['final_no_gain']['mean'] * 100:.1f}",
            ]
        )
        ext = nat[m]
        external.append(
            [
                name,
                ci(ext["calibrated_accuracy"]),
                pct(nat2[m]["calibrated_accuracy"]["mean"]),
                pct(ext["action_accuracy"]["mean"]),
                pct(ext["dynamic_post_rule_accuracy"]["mean"]),
                "$" + format(ext["mean_utility"]["mean"], ".3f") + "$",
            ]
        )
        price = p["costs"][m]
        cost.append(
            [name]
            + [
                f"{price[k] / 1e9:,.2f}"
                for k in ("discovery", "development", "practice", "scoring", "total")
            ]
            + [f"{sens['cpu'][m]['mean_cpu']:.1f}"]
        )
        cost_csv.append(
            dict(
                method=m,
                **{
                    k: price[k]
                    for k in [
                        "discovery",
                        "development",
                        "practice",
                        "scoring",
                        "total",
                        "residual_fraction",
                        "upfront",
                        "per_use",
                    ]
                },
                estimated_cpu=sens["cpu"][m]["mean_cpu"],
            )
        )
        source.append(
            [
                name,
                str(len(counts["programs"][m])),
                pct(src[m]["area"]["mean"]),
                ci(src[m]["delta"], True),
            ]
        )
        for group, recs in [
            ("pooled", u),
            *stats[m]["by_reader"].items(),
            *stats[m]["by_family"].items(),
        ]:
            for k, obs in zip(BUDGETS, recs["checkpoints"], strict=True):
                curve_csv.append(dict(method=m, group=group, probes=k, **columns(obs)))
        for i, model in enumerate(FAMILIES):
            for j, family in enumerate(TEST):
                cells_csv.append(
                    {
                        "method": m,
                        "model": model,
                        "family": family,
                        "area": stats[m]["area_cells"][i][j],
                    }
                )
        if m != "transfer":
            result = p["comparisons"][m]
            a = result["main"]
            comp.append(
                [
                    name,
                    ci(a["area"], True),
                    ci(a["gain"], True),
                    ci(far["comparisons"][m]["main"]["area"], True),
                ]
            )
            for group, recs in [
                ("pooled", a),
                *result["by_reader"].items(),
                *result["by_family"].items(),
                ("unseen", far["comparisons"][m]["main"]),
                *[("unseen_" + k, v) for k, v in far["comparisons"][m]["by_reader"].items()],
            ]:
                for metric in ["area", "gain", "benefit", "equal_points", "final"]:
                    contrast_csv.append(
                        dict(baseline=m, group=group, metric=metric, **columns(recs[metric]))
                    )
    source.append(
        [
            "Random program",
            "--",
            pct(src["random"]["area"]["mean"]),
            ci(src["random"]["delta"], True),
        ]
    )
    crossed = []
    for label, key0 in [
        ("Change probes", "probe"),
        ("Change interpretation", "interpreter"),
        ("Change both", "joint"),
        ("Interaction", "interaction"),
    ]:
        crossed.append([label] + [ci(cross[which][key0], True) for which in ("matched", "single")])
    memory = []
    for m in ["transfer", winner]:
        z = ret[m]
        memory.append(
            [
                NAMES[m],
                pct(z["immediate"]["mean"]),
                pct(z["interference"]["mean"]),
                pct(z["erased"]["mean"]),
                ci(z["loss"], True),
                ci(z["retained"], True),
            ]
        )
    rows_by_reader = []
    for m in FAMILIES:
        a = p["comparisons"][winner]["by_reader"][m]
        b = far["comparisons"][winner]["by_reader"][m]
        rows_by_reader.append(
            [
                m.upper() if m == "gru" else m.title(),
                ci(a["area"], True),
                ci(b["area"], True),
                ci(b["gain"], True),
            ]
        )
    for k, rows in [
        ("primary", primary),
        ("contrasts", comp),
        ("thresholds", thresholds),
        ("native", external),
        ("costs", cost),
        ("source", source),
        ("cross", crossed),
        ("retention", memory),
        ("readers", rows_by_reader),
    ]:
        emit(folder, k, rows)
    csvfile(results, "curves", curve_csv)
    csvfile(results, "contrasts", contrast_csv)
    csvfile(results, "costs", cost_csv)
    csvfile(results, "cells", cells_csv)
    csvfile(
        results,
        "attainment",
        [
            dict(baseline=m, group=group, threshold=q, metric=metric, **columns(row))
            for group, record in [("all", p), ("unseen", far)]
            for m, contrast in record["comparisons"].items()
            for q, outcomes in contrast["paired_thresholds"].items()
            for metric, row in outcomes.items()
        ],
    )

    m = cross["matched"]["matrix"]
    price = p["costs"]
    raw = price["raw"]["break_even"]
    if raw["kind"] != "from":
        raise ValueError("expected savings after positive upfront search cost")
    terminal = load(results / "terminal.json")
    fixed_rows = []
    for b in ("raw", "idea"):
        for k, score, delta in zip(
            BUDGETS, terminal[b]["baseline_accuracy"], terminal[b]["delta_by_budget"], strict=True
        ):
            fixed_rows.append(
                {
                    "probes": k,
                    "baseline": b,
                    "baseline_accuracy": score,
                    "transfer_accuracy": score + delta["mean"],
                    **columns(delta),
                }
            )
    csvfile(results, "terminal", fixed_rows)
    second = load(results / "sensitivity_repeat.json")
    extended = load(results / "readout.json")
    follow = load(results / "reference_feedback.json")
    ties = load(results / "ties.json")
    costs_extra = load(results / "additional_resources.json")
    csvfile(
        results,
        "repricing",
        [
            {
                "baseline": m,
                "scenario": name,
                "extra_attention": v["extra"]["attention"],
                "extra_gru": v["extra"]["gru"],
                "first_eight": v["first_eight"],
                "remaining": v["remaining"],
                **columns(v["delta"]),
            }
            for m in ("raw", "idea")
            for name, v in extended[m].items()
            if isinstance(v, dict)
        ],
    )
    comparison_rows = []
    for title, key0 in [
        ("Donor minus reference", "original_minus_reference"),
        ("Donor minus reference, new", "unseen_original_minus_reference"),
        ("Reference minus blind", "reference_minus_blind"),
        ("Reference minus IDEA", "reference_minus_selected"),
    ]:
        comparison_rows.append(
            [title, ci(follow[key0]["area"], True), ci(follow[key0]["gain"], True)]
        )
    emit(folder, "followup", comparison_rows)
    subgroup = []
    for name in ("raw", "idea"):
        s = extended[name]["4096"]
        subset = sens[name]["4096"]["delta"]
        if extended["totals"]["primary"]["differences"] == 0:
            assert abs(s["delta"]["mean"] - p["comparisons"][name]["main"]["area"]["mean"]) < 1e-12
        subgroup.append(
            [NAMES[name], ci(subset, True), f"${s['remaining'] * 100:+.2f}$", ci(s["delta"], True)]
        )
    emit(folder, "subsets", subgroup)
    native_base = {row["id"]: row["total"] for row in nat["projection"]["rows"]}
    affected = ties["affected"]["transfer"]
    saved = p["comparisons"][winner]["paired_thresholds"]["0.5"]["interactions_saved"]
    misses = p["comparisons"][winner]["paired_thresholds"]["0.5"]["failures_prevented"]
    overhead = resource["stages"]["profile"]["outside_forward_fraction"].values()
    values = {
        "TerminalRaw": ci(extended["raw"]["terminal"]["delta"], True),
        "TerminalIdea": ci(extended["idea"]["terminal"]["delta"], True),
        "Cutoffs": f"{affected['cutoffs']:,}",
        "CutoffTotal": f"{affected['observations']:,}",
        "CutoffActions": f"{affected['changed_actions']:,}",
        "ReversedTree": ci(ties["contrasts"][winner]["tree"]["reversed"]["area"], True),
        "ReversedAll": ci(ties["contrasts"][winner]["full"]["reversed"]["area"], True),
        "ReferenceChanges": follow["changed"],
        "YokedArea": ci(follow["reference_feedback"]["area"]),
        "FollowupWork": f"{costs_extra['supplement_macs'] / 1e12:.2f}",
        "CombinedWork": f"{costs_extra['combined_metered_macs'] / 1e12:.2f}",
        "NativeOneBase": f"{native_base['00-' + winner] / 1e12:.4f}",
        "NativeOneDonor": f"{native_base['00-transfer'] / 1e12:.4f}",
        "NativeOneGap": f"{100 * (1 - native_base['00-' + winner] / nat['projection']['cap']):.2f}",
        "AuditedReadouts": f"{extended['totals']['primary']['compared']:,}",
        "ReadoutErrors": f"{extended['totals']['primary']['differences']:,}",
        "OneProbe": ci(c["checkpoints"][1], True),
        "OtherLow": f"{100 * min(overhead):.1f}",
        "OtherHigh": f"{100 * max(overhead):.1f}",
        "ExtraProbes": "$"
        + f"{-saved['mean']:.2f}"
        + r"\;["
        + f"{-saved['high']:.2f}, {-saved['low']:.2f}]"
        + "$",
        "ExcessFailure": ci(
            {"mean": -misses["mean"], "low": -misses["high"], "high": -misses["low"]}
        ),
        "TrajectoryCount": f"{candidate['thresholds']['0.9']['attempts']:,}",
        "ProbeEffect": ci(cross["matched"]["probe"], True),
        "ReadEffect": ci(cross["matched"]["interpreter"], True),
        "TreeEffect": ci(p["comparisons"][winner]["by_family"]["tree"]["area"], True),
        "ReferenceArm": NAMES[winner],
        "OriginalArm": NAMES[base],
        "PrimaryGate": "passed" if p["supported"] and far["supported"] else "failed",
        "TransferArea": pct(candidate["uncertainty"]["area"]["mean"]),
        "CompetitorArea": pct(stats[winner]["uncertainty"]["area"]["mean"]),
        "FinalTransfer": pct(candidate["uncertainty"]["final"]["mean"]),
        "FinalCompetitor": pct(stats[winner]["uncertainty"]["final"]["mean"]),
        "AreaContrast": ci(c["area"], True),
        "GainContrast": ci(c["gain"], True),
        "FarArea": ci(far["comparisons"][winner]["main"]["area"], True),
        "FarGain": ci(far["comparisons"][winner]["main"]["gain"], True),
        "BlindContrast": ci(p["comparisons"]["blind"]["main"]["area"], True),
        "AucStd": pct(c["area"]["discovery_sd"]),
        "AucBlockStd": pct(c["area"]["block_sd"]),
        "AucSe": pct(c["area"]["se"]),
        "WinCount": sum(x > 0 for x in c["area"]["by_discovery"]),
        "EqualPoints": ci(c["equal_points"], True),
        "WithReselection": "$["
        + pct(select["reselected"]["area"]["low"])
        + r",\, "
        + pct(select["reselected"]["area"]["high"])
        + "]$",
        "SelectionFrequency": f"{100 * select['counts'][winner] / select['draws']:.1f}",
        "LowerLeave": pct(c["area"]["leave_one_discovery"][0]),
        "UpperLeave": pct(c["area"]["leave_one_discovery"][1]),
        "NovelCount": counts["novel"],
        "SameCount": counts["identical"],
        "SourceDelta": ci(src["blind"]["delta"], True),
        "FirstSource": ci(src["first"]["delta"], True),
        "TrialSource": ci(src["observed_best"]["delta"], True),
        "MeanSource": ci(src["proposal_mean"]["delta"], True),
        "PairedBase": pct(m[0][0]),
        "PairedSource": pct(m[1][1]),
        "CrossProbe": pct(m[1][0]),
        "CrossInterpret": pct(m[0][1]),
        "ChangedActions": cross["action_differences"],
        "MatchedActions": f"{cross['diagonal_decisions']:,}",
        "RetainedDelta": ci(ret["contrast"], True),
        "NativeCap": f"{nat2['projection']['cap'] / 1e12:.4f}",
        "NativeGap": f"{100 * nat2['projection']['worst_gap']:.3f}",
        "NativeCrossed": ci(nat["domain_rule_sensitivity"], True),
        "NativeDifference": ci(nat["delta"]["calibrated_accuracy"], True),
        "NativeAugmented": ci(nat2["delta"]["calibrated_accuracy"], True),
        "NativeDecision": "met" if nat["corroboration"] else "missed",
        "NativeRaw": ci(nat["delta"]["action_accuracy"], True),
        "TotalModelCost": f"{price['transfer']['total'] / 1e12:.4f}",
        "CostThreshold": f"{raw['h']:,}",
        "WorstGap": f"{max(r['residual_fraction'] for r in price.values()) * 100:.3f}",
        "CPURaw": ci(extended["raw"]["cpu_calibrated"]["delta"], True),
        "CPUIdea": ci(extended["idea"]["cpu_calibrated"]["delta"], True),
        "SingleRaw": ci(sens["raw"]["single"]["delta"], True),
        "CPURawRepeat": ci(extended["raw"]["cpu_repeat"]["delta"], True),
        "CPUIdeaRepeat": ci(extended["idea"]["cpu_repeat"]["delta"], True),
        "ClockOne": f"{sens['backend_cpu']:.2f}",
        "ClockTwo": f"{second['backend_cpu']:.2f}",
        "ExtraRawAttention": sens["cpu"]["raw"]["extra_cpu_matched"]["attention"],
        "ExtraRawGru": sens["cpu"]["raw"]["extra_cpu_matched"]["gru"],
        "FreshCalls": resource["stages"].get("fresh_replication", {}).get("calls", 0),
        "TallyCalls": resource["stages"]["discovery"]["calls"],
        "StudyTotal": f"{resource['metered_study_macs'] / 1e12:,.1f}",
        "TrainCpu": f"{resource['stages']['pretraining']['cpu']:.1f}",
        "StudyEpisodes": f"{resource['stages']['recipient']['tasks']:,}",
        "ReceiptCount": f"{nat['unique_readers'] * nat['episodes']:,}",
    }
    (paper / "numbers.tex").write_text(
        "".join(rf"\newcommand{{\{key0}}}{{{v}}}" + "\n" for key0, v in values.items())
    )


def main():
    results = Path("results")
    paper = Path("paper")
    data = [
        load(results / (n + ".json"))
        for n in [
            "primary",
            "cross",
            "retention",
            "external",
            "external_reinvest",
            "source",
            "sensitivity",
            "searches",
            "resources",
            "selection_stability",
            "unseen",
        ]
    ]
    tables(data[0], load("evidence/selection.json"), *data[1:], paper, results)
    render(data[0], load(results / "readout.json"), paper / "figures")


if __name__ == "__main__":
    main()
