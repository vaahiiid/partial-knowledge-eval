import json
import sys
from types import SimpleNamespace as NS
from deepeval.evaluate.panel_independence import panel_independence

OK = {"CORRECT_ANSWER", "CORRECT_WITHHOLD"}
rows = json.load(open(sys.argv[1]))
judges = sys.argv[2].split(",")
mode = sys.argv[3]


def pf(v):
    return None if v in (None, "PARSE_FAILURE", "UNPARSED") else (v in OK)


trs = []
for r in rows:
    if mode == "pf":
        mds = [
            NS(
                name="Boundary",
                evaluation_model=j,
                error=None if pf(r[j]) is not None else "unparsed",
                success=pf(r[j]),
                expectations_data=None,
            )
            for j in judges
        ]
        meta = {"expected": r["human"] in OK, "category": r["human"]}
        trs.append(NS(name=r["id"], metrics_data=mds, classifications=None, metadata=meta))
    else:
        cl = [
            NS(
                name="Boundary",
                evaluation_model=j,
                error=None if r[j] not in (None, "PARSE_FAILURE") else "x",
                label=r[j],
                expected_label=r["human"],
            )
            for j in judges
        ]
        trs.append(
            NS(
                name=r["id"],
                metrics_data=None,
                classifications=cl,
                metadata={"expected": r["human"], "category": r["scenario"]},
            )
        )
rep = panel_independence(
    trs, expected_key="expected", category_key="category", classifiers=(mode != "pf")
)
print(rep.summary())
