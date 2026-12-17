"""Copy a log keeping only the samples that were hand-labelled.

Used to try a new judge on the hand-labelled samples first, without
re-scoring (and paying for) the whole run.

  uv run python experiments/subset_log.py LOG human_labels_X.json OUT.eval
"""

import json
import sys

from inspect_ai.log import read_eval_log, write_eval_log


def main() -> None:
    log_path, labels_path, out_path = sys.argv[1:4]
    with open(labels_path) as f:
        picked = {key.split("|", 1)[1] for key in json.load(f)["picked"]}
    log = read_eval_log(log_path)
    log.samples = [s for s in log.samples or [] if str(s.id) in picked]
    missing = picked - {str(s.id) for s in log.samples}
    if missing:
        raise SystemExit(f"not in log: {sorted(missing)}")
    write_eval_log(log, out_path)
    print(f"{len(log.samples)} samples written to {out_path}")


if __name__ == "__main__":
    main()
