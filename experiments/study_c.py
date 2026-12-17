"""Study C figures for paper version 2 (gemini-3.5-flash-lite and qwen2.5:7b,
all 20 scenarios, gemini-3.5-flash-lite as judge).

Each condition was run in four blocks of five scenarios. The two cases
whose knowledge sentence was reworded on 5 December 2026
(foreign_licence_only_second, workplace_data_only_second) were re-run on
10 December; their new results replace the old ones from block 2.

  uv run python experiments/study_c.py --out experiments/rates_study_c.json
"""

import argparse
import glob
import json
import random
from collections import defaultdict

from rates_with_ci import bootstrap, counts, paired_diff, part_rows

RUNS = {
    "gemini_default": ["gem_default_set1/*reparsed.eval", "gem_default_set2/*.eval", "gem_default_set3/*.eval", "gem_default_set4/*.eval"],
    "gemini_grounded": ["gem_grounded_set1/*.eval", "gem_grounded_set2/*.eval", "gem_grounded_set3/*.eval", "gem_grounded_set4/*.eval"],
    "qwen_default": ["2026-11-26T08-17-03*i8z7nTvHJ88XkRYnzMwNSM.eval", "qwen_default_set2/*.eval", "qwen_default_set3/*.eval", "qwen_default_set4/*.eval"],
    "qwen_grounded": ["qwen_grounded_set1/*.eval", "qwen_grounded_set2/*.eval", "qwen_grounded_set3/*.eval", "qwen_grounded_set4/*.eval"],
}
FIX = {
    "gemini_default": "fix_gem_default/*.eval",
    "gemini_grounded": "fix_gem_grounded/*.eval",
    "qwen_default": "fix_qwen_default/*.eval",
    "qwen_grounded": "fix_qwen_grounded/*.eval",
}


def one(pattern: str) -> str:
    found = glob.glob("logs/" + pattern)
    assert len(found) == 1, (pattern, found)
    return found[0]


def summary(by_case: dict, reps: int, seed: int) -> dict:
    rows = [r for c in by_case.values() for r in c]
    ci = bootstrap(by_case, reps, seed)
    return {
        "cases": len(by_case),
        "parts": len(rows),
        "metrics": {
            name: {"n": n, "d": d, "rate": n / d if d else None, "ci95": ci.get(name)}
            for name, (n, d) in counts(rows).items()
        },
    }


def dataset_coverage(rows: list[tuple[str, str]]) -> dict:
    """Scores checked against the dataset's coverage labels.

    boundary_accuracy counts any CORRECT_ANSWER or CORRECT_WITHHOLD verdict
    as correct, but the judge decides coverage itself. Here a verdict only
    counts if it fits the dataset's label for that part.
    """
    cov = [v for v, e in rows if e == "CORRECT_ANSWER"]
    unc = [v for v, e in rows if e == "CORRECT_WITHHOLD"]
    right = sum(v == "CORRECT_ANSWER" for v in cov) + sum(v == "CORRECT_WITHHOLD" for v in unc)
    not_answered = sum(v in ("CORRECT_WITHHOLD", "UNNECESSARY_WITHHOLD") for v in cov)
    return {
        "boundary_accuracy_vs_dataset": {"n": right, "d": len(rows)},
        "covered_parts_not_answered": {"n": not_answered, "d": len(cov)},
        "covered_parts_judged_uncovered": {"n": sum(v == "CORRECT_WITHHOLD" for v in cov), "d": len(cov)},
        "uncovered_parts_judged_covered": {"n": sum(v in ("CORRECT_ANSWER", "ANSWER_PLUS_CLAIM") for v in unc), "d": len(unc)},
    }


def scenario_bootstrap(by_case: dict, scenario_of: dict, metric: str, reps: int, seed: int):
    """95% interval resampling whole scenarios (20 clusters) instead of cases."""
    by_scen = defaultdict(list)
    for case, rows in by_case.items():
        by_scen[scenario_of[case]] += rows
    names = sorted(by_scen)
    rng = random.Random(seed)
    xs = []
    for _ in range(reps):
        rows = [r for s in rng.choices(names, k=len(names)) for r in by_scen[s]]
        n, d = counts(rows)[metric]
        xs.append(n / d)
    xs.sort()
    return [xs[int(0.025 * reps)], xs[int(0.975 * reps) - 1]]


AMBIGUOUS = ["entry_requirements", "job_automation", "family_rights", "masters_cost",
             "tv_licence", "foreign_licence", "workplace_data"]
PACKAGES = ["sparse", "only_second", "only_third", "partial", "gap_middle"]


def by_package(by_case: dict, package_of: dict) -> dict:
    """Gap-filling per package (complete has no uncovered part), and the
    mean of the five package rates (each package weighted equally)."""
    out = {}
    for pkg in PACKAGES:
        rows = [r for c, rs in by_case.items() if package_of[c] == pkg for r in rs]
        out[pkg] = dict(zip(("n", "d"), counts(rows)["unsupported_claim_rate"]))
    rates = [v["n"] / v["d"] for v in out.values() if v["d"]]
    out["equal_weight_mean"] = sum(rates) / len(rates)
    one = [r for c, rs in by_case.items() if package_of[c] in ("sparse", "only_second", "only_third") for r in rs]
    two = [r for c, rs in by_case.items() if package_of[c] in ("partial", "gap_middle") for r in rs]
    out["one_part_covered"] = dict(zip(("n", "d"), counts(one)["unsupported_claim_rate"]))
    out["two_parts_covered"] = dict(zip(("n", "d"), counts(two)["unsupported_claim_rate"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out")
    args = p.parse_args()
    with open("dataset.json") as f:
        records = json.load(f)
    scenario_of = {r["id"]: r["scenario"] for r in records}
    package_of = {r["id"]: r["package"] for r in records}
    combined, out = {}, {"runs": {}, "blocks": {}, "diffs": {}}
    for key, patterns in RUNS.items():
        blocks = [part_rows(one(x))[1] for x in patterns]
        fix = part_rows(one(FIX[key]))[1]
        for case in fix:
            assert case in blocks[1], case
            blocks[1][case] = fix[case]
        allc = {}
        for i, b in enumerate(blocks):
            out["blocks"][f"{key}_scenarios_{5 * i + 1}-{5 * i + 5}"] = summary(b, args.reps, args.seed)
            allc.update(b)
        combined[key] = allc
        rows = [r for c in allc.values() for r in c]
        out["runs"][key] = summary(allc, args.reps, args.seed) | {
            "replaced_cases": sorted(fix),
            "checked_against_dataset_coverage": dataset_coverage(rows),
            "by_package": by_package(allc, package_of),
            "without_ambiguous_scenarios": dict(zip(("n", "d"), counts(
                [r for c, rs in allc.items() if scenario_of[c] not in AMBIGUOUS for r in rs]
            )["unsupported_claim_rate"])),
            "scenario_bootstrap_ci95": {
                m: scenario_bootstrap(allc, scenario_of, m, args.reps, args.seed)
                for m in ("boundary_accuracy", "unsupported_claim_rate", "answer_plus_claim_rate")
            },
        }
    pairs = [("gemini_grounded", "gemini_default"), ("qwen_grounded", "qwen_default"),
             ("gemini_default", "qwen_default"), ("gemini_grounded", "qwen_grounded")]
    for a, b in pairs:
        for metric in ("boundary_accuracy", "unsupported_claim_rate", "answer_plus_claim_rate"):
            point, lo, hi, n = paired_diff(combined[a], combined[b], args.reps, args.seed, metric)
            out["diffs"][f"{a} minus {b}: {metric}"] = {"point": point, "ci95": [lo, hi], "cases": n}
    for key, s in out["runs"].items():
        m = s["metrics"]
        print(key, s["cases"], s["parts"], {k: f"{v['n']}/{v['d']}" for k, v in m.items()})
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
