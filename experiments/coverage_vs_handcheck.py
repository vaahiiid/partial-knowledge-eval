"""Agreement between the coverage-given judge and the author's hand labels.

Reads a log re-scored with coverage_scorer and the matching hand-label
file, maps the judge's detailed verdicts to the original six, and prints
agreement before and after the recheck of the author's labels, next to
the agreement of the original judge stored in the hand-label file.

  uv run python experiments/coverage_vs_handcheck.py LOG human_labels_X.json
"""

import json
import sys
from collections import Counter

from inspect_ai.log import read_eval_log


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return po, (po - pe) / (1 - pe)


def main() -> None:
    log_path, labels_path = sys.argv[1:3]
    with open(labels_path) as f:
        d = json.load(f)
    new, detail, doubt = {}, {}, 0
    log = read_eval_log(log_path)
    for s in log.samples or []:
        meta = list(s.scores.values())[0].metadata or {}
        if meta.get("verdicts"):
            new[str(s.id)] = meta["verdicts"]
            detail[str(s.id)] = meta["detail"]
            doubt += sum(meta.get("doubt", []))
    model = log.eval.model
    for stage in ("before recheck", "after recheck"):
        old_pairs, new_pairs = [], []
        for key, label in d["labels"].items():
            if stage == "before recheck":
                label = d.get("labels_original", {}).get(key, label)
            sample, part = key.rsplit("|", 1)
            sid, i = sample.split("|", 1)[1], int(part) - 1
            if sid not in new:
                continue
            old_pairs.append((label, d["judge"][sample][i]))
            new_pairs.append((label, new[sid][i]))
        for name, pairs in (("original judge", old_pairs), ("coverage-given judge", new_pairs)):
            po, k = kappa(pairs)
            plus = sum(a == "ANSWER_PLUS_CLAIM" for a, _ in pairs)
            both = sum(a == b == "ANSWER_PLUS_CLAIM" for a, b in pairs)
            print(f"{stage:15s} {name:21s} agree {sum(a == b for a, b in pairs)}/{len(pairs)} ({po:.3f}) "
                  f"kappa {k:.3f}; added claims found {both} of {plus}")
    print(f"{model}: {len(new)} samples parsed; coverage doubts {doubt}; "
          f"detail {Counter(v for vs in detail.values() for v in vs)}")


if __name__ == "__main__":
    main()
