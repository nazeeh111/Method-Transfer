"""Regenerate out-of-release AdaExploreBench episodes with the upstream sampler.

Run from a checkout of HKUST-KnowComp/AdaExploreBench at PIN, with src and .
on PYTHONPATH. Only output is written to the specified directory.
"""

import argparse
import hashlib
import json
import subprocess
import time
from copy import deepcopy
from pathlib import Path

import yaml
from synthesis.datasets.config import load_config
from synthesis.datasets.contracts import EpisodeSpec, validate_episode
from synthesis.datasets.dynamic.certification import evaluate_core
from synthesis.datasets.dynamic.episodes import make_dynamic_episode
from synthesis.datasets.dynamic.structures import (
    DynamicCoreSpace,
    materialize_distractors,
    visible_fields,
)
from synthesis.datasets.planning import stable_seed
from synthesis.datasets.population import configure_population_cache
from synthesis.datasets.template_pool import load_template_pool, select_template

PIN = "e0bb7073f88d0d2eeb67b72ece4bc8e90981ffd5"
FAMILIES = (
    "additive_aggregation",
    "conjunctive_gating",
    "disjunctive_sufficiency",
    "lexicographic_priority",
)
FIXTURE = Path("tests/fixtures/domain_templates_four_action.json")


def dump(path, data):
    staging = path.with_suffix(".writing")
    staging.write_text(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    staging.replace(path)


def configuration(out):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Wrong upstream revision")
    pool = load_template_pool(str(FIXTURE))
    # Use the two additional distractors from the pattern in upstream tests/conftest.py.
    # The four example domains ship with six fields, eight are required.
    for domain in pool["domains"].values():
        for template in domain["templates"].values():
            fields = template["fields"]
            for i, original in enumerate(list(fields.values())[:2], 1):
                f = deepcopy(original)
                f.update(
                    display_name=f"Auxiliary measurement {i}",
                    description=f"Independent contextual observation {i}.",
                    eligible_families=[],
                )
                fields[f"auxiliary_{i}"] = f
    dump(out / "templates.json", pool)
    dump(
        out / "audit.json",
        {
            "status": "fixture extension only, no semantic audit",
            "input_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        },
    )
    dump(
        out / "manifest.json",
        {
            "upstream": PIN,
            "template_sha256": hashlib.sha256((out / "templates.json").read_bytes()).hexdigest(),
        },
    )
    cfg = yaml.safe_load(Path("configs/synthesis/dynamic.yaml").read_text())
    # No commercial LLM-based template authoring, reviews or dataset selection.
    for k, v in [
        ("template_pool", "templates"),
        ("template_audit", "audit"),
        ("template_manifest", "manifest"),
    ]:
        cfg["dataset"][k] = str(out / (v + ".json"))
    cfg["cache"]["directory"] = str(out / "cache")
    cfg["search"]["solver_timeout_ms"] = 30000  # More time for the same feasibility question.
    cfg["final_review"]["enabled"] = cfg["dataset_selection"]["enabled"] = False
    for key in ["semantic_review_config"]:
        cfg[key] = str(Path(cfg[key]).resolve())
    for key in ["final_review", "dataset_selection"]:
        cfg[key]["config"] = str(Path(cfg[key]["config"]).resolve())
    path = out / "dynamic-local.yaml"
    path.write_text(yaml.safe_dump(cfg))
    config = load_config(path)
    configure_population_cache(config.cache.directory)
    return pool, config


def build(out, reps, first, stop):
    pool, config = configuration(out)
    cells = [(d, f) for d in sorted(pool["domains"]) for f in FAMILIES]
    for cell, (domain, family) in enumerate(cells):
        if not first <= cell < stop:
            continue
        tid = next(iter(pool["domains"][domain]["templates"]))
        sel = select_template(pool, domain, tid)
        space = DynamicCoreSpace(sel, family, "compound")
        obtained = 0
        for index in range(space.count):
            if obtained >= reps:
                break
            key = f"cell{cell:02}-core{index:02}"
            dest = out / (key + ".episode")
            record = out / (key + ".status")
            if record.exists():
                status = json.loads(record.read_text())
                if status["success"]:
                    assert hashlib.sha256(dest.read_bytes()).hexdigest() == status["sha256"]
                    obtained += 1
                continue
            start = time.perf_counter()
            core = space.at(index)
            rejects = {}
            seed = stable_seed(17001, domain, tid, family, "compound", index, "numeric")
            candidate = evaluate_core(
                sel, core, family, "compound", config, seed=seed, rejection_counts=rejects
            )
            status = {
                "pin": PIN,
                "domain": domain,
                "family": family,
                "index": index,
                "seed": seed,
                "rejections": rejects,
                "success": False,
            }
            if candidate is not None:
                transition = materialize_distractors(sel, core, "compound", seed, 8)
                review = {
                    "trigger_event": "Simultaneous operational change",
                    "change_reason": "One indicator is replaced and another changes direction.",
                }
                candidate.update(
                    transition=transition,
                    visible_fields=visible_fields(transition, "compound"),
                    semantic_review=review,
                )
                after = 5 + (cell + obtained) % 3
                spec = EpisodeSpec(
                    key,
                    230000 + cell * 100 + index,
                    domain,
                    tid,
                    family,
                    obtained + 1,
                    "compound",
                    after,
                )
                ep = make_dynamic_episode(pool, spec, config, candidate).episode
                validate_episode(ep, "dynamic")
                dump(dest, ep)
                status.update(
                    success=True, sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), change=after
                )
                obtained += 1
            status["seconds"] = round(time.perf_counter() - start, 4)
            dump(record, status)
            print(key, status["success"], status["seconds"], rejects, flush=True)
        print("complete", cell, obtained, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--per-cell", type=int, default=2)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    build(a.out.resolve(), a.per_cell, a.start, a.stop)
