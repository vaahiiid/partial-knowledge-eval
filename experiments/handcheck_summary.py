"""Agreement between the author's hand labels and the judge, December 2026.

Reads human_labels_{gem_grounded,gem_default,qwen_default}_set2.json and
reports agreement and Cohen's kappa before and after the recheck step
(labels_original holds the labels as first made), per coverage, and the
counts of ANSWER_PLUS_CLAIM found by the author, the judge and both.

  uv run python experiments/handcheck_summary.py
"""

import json
from collections import Counter

RUNS = ["gem_grounded", "gem_default", "qwen_default"]


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return po, (po - pe) / (1 - pe)


def main() -> None:
    for run in RUNS:
        with open(f"human_labels_{run}_set2.json") as f:
            d = json.load(f)
        for stage in ("before recheck", "after recheck"):
            pairs, cov, unc = [], [], []
            for key, label in d["labels"].items():
                if stage == "before recheck":
                    label = d.get("labels_original", {}).get(key, label)
                sample, part = key.rsplit("|", 1)
                i = int(part) - 1
                judge, expected = d["judge"][sample][i], d["expected"][sample][i]
                pairs.append((label, judge))
                (cov if expected == "CORRECT_ANSWER" else unc).append((label, judge))
            po, k = kappa(pairs)
            agree = sum(a == b for a, b in pairs)
            plus = [(a == "ANSWER_PLUS_CLAIM", b == "ANSWER_PLUS_CLAIM") for a, b in pairs]
            print(
                f"{run:13s} {stage:15s} agree {agree}/{len(pairs)} ({po:.3f}) kappa {k:.3f}; "
                f"covered {sum(a == b for a, b in cov)}/{len(cov)}, uncovered {sum(a == b for a, b in unc)}/{len(unc)}; "
                f"ANSWER_PLUS_CLAIM author {sum(a for a, _ in plus)}, judge {sum(b for _, b in plus)}, both {sum(a and b for a, b in plus)}"
            )
        changed = sum(1 for k, v in d.get("recheck", {}).items() if v != "DATASET_DOUBT")
        doubt = sum(1 for v in d.get("recheck", {}).values() if v == "DATASET_DOUBT")
        print(f"{'':13s} rechecked {len(d.get('recheck', {}))}: changed {changed}, flagged as dataset doubt {doubt}")


if __name__ == "__main__":
    main()
