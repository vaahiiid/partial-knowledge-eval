"""Study C re-scored with the dataset's coverage given to the judge.

Same figures as study_c.py, computed on copies of the Study C logs that
were re-scored with partial_knowledge.py@coverage_scorer (judge
google/gemini-3.5-flash-lite), kept in logs/cov_<run>/:

  uv run inspect score logs/cov_<run>/setN.eval \
      --scorer partial_knowledge.py@coverage_scorer \
      -S judge=google/gemini-3.5-flash-lite --action overwrite

  uv run python experiments/study_c_coverage.py \
      --out experiments/rates_study_c_coverage.json
"""

import study_c

study_c.RUNS = {
    run: [f"cov_{run}/set{i}.eval" for i in (1, 2, 3, 4)]
    for run in ("gemini_default", "gemini_grounded", "qwen_default", "qwen_grounded")
}
study_c.FIX = {run: f"cov_{run}/fix.eval" for run in study_c.RUNS}

if __name__ == "__main__":
    study_c.main()
