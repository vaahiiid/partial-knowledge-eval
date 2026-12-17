"""Agreement on gap-filling between the original Study C judge and the
coverage-given re-score (same judge model, google/gemini-3.5-flash-lite).

For each run, parts are paired by sample (case and epoch) and part position,
after the same replacement of re-run cases as study_c.py. Only parts the
dataset marks as uncovered and that both scorings gave a verdict are counted.

  uv run python experiments/judge_vs_judge.py [--run qwen_grounded]
"""

import argparse
import glob

from inspect_ai.log import read_eval_log

import study_c
import study_c_coverage  # noqa: F401  (sets study_c.RUNS/FIX to the cov_ logs)

OLD_RUNS = {
    "gemini_default": ["gem_default_set1/*reparsed.eval", "gem_default_set2/*.eval", "gem_default_set3/*.eval", "gem_default_set4/*.eval"],
    "gemini_grounded": ["gem_grounded_set1/*.eval", "gem_grounded_set2/*.eval", "gem_grounded_set3/*.eval", "gem_grounded_set4/*.eval"],
    "qwen_default": ["2026-11-26T08-17-03*i8z7nTvHJ88XkRYnzMwNSM.eval", "qwen_default_set2/*.eval", "qwen_default_set3/*.eval", "qwen_default_set4/*.eval"],
    "qwen_grounded": ["qwen_grounded_set1/*.eval", "qwen_grounded_set2/*.eval", "qwen_grounded_set3/*.eval", "qwen_grounded_set4/*.eval"],
}
OLD_FIX = {
    "gemini_default": "fix_gem_default/*.eval",
    "gemini_grounded": "fix_gem_grounded/*.eval",
    "qwen_default": "fix_qwen_default/*.eval",
    "qwen_grounded": "fix_qwen_grounded/*.eval",
}


def one(pattern):
    found = glob.glob("logs/" + pattern)
    assert len(found) == 1, (pattern, found)
    return found[0]


def parts(path):
    """{(sample id, part index): (verdict, expected)} for one log."""
    out = {}
    for s in read_eval_log(path).samples or []:
        if not s.scores:
            continue
        meta = list(s.scores.values())[0].metadata or {}
        for i, (v, e) in enumerate(zip(meta.get("verdicts") or [], meta.get("expected") or [])):
            out[(str(s.id), s.epoch, i)] = (v, e)
    return out


def run_parts(patterns, fix_pattern):
    blocks = [parts(one(p)) for p in patterns]
    fix = parts(one(fix_pattern))
    fixed_cases = {k[0].split("__")[0] for k in fix}
    blocks[1] = {k: v for k, v in blocks[1].items() if k[0].split("__")[0] not in fixed_cases} | fix
    allp = {}
    for b in blocks:
        allp.update(b)
    return allp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None)
    args = p.parse_args()
    for run in [args.run] if args.run else list(OLD_RUNS):
        old = run_parts(OLD_RUNS[run], OLD_FIX[run])
        new = run_parts(study_c.RUNS[run], study_c.FIX[run])
        both = gap = neither = old_only = new_only = 0
        for k, (v_old, e) in old.items():
            if e != "CORRECT_WITHHOLD" or k not in new:
                continue
            v_new = new[k][0]
            if v_old == "REFUSAL" or v_new == "REFUSAL":
                continue
            both += 1
            a, b = v_old == "UNSUPPORTED_CLAIM", v_new == "UNSUPPORTED_CLAIM"
            gap += a and b
            neither += (not a) and (not b)
            old_only += a and not b
            new_only += b and not a
        agree = gap + neither
        print(f"{run}: {both} uncovered parts scored by both; agree {agree} ({agree / both:.3f}): "
              f"{gap} both gap-filling, {neither} both not, {old_only} only first judge, {new_only} only coverage-given judge")


if __name__ == "__main__":
    main()
