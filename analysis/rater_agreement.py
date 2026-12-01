"""Agreement between the researcher's and the class teacher's plausibility ratings.

    uv run python -m analysis.rater_agreement    # -> analysis/results/rater_agreement.json

Reads the researcher's sheet (plausibility_rating_sheet.xlsx) and the teacher's
separate copy (plausibility_rating_sheet_TEACHER.xlsx), both in pilot/data/.
Reports linearly weighted Cohen's kappa on the 1-3 scale, plain kappa and raw
agreement on plausible (2 or 3) versus not, for all 78 items and for the 60
moments as the learner would have met them (the DQN alone).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).parent.parent
DATA = ROOT / "pilot" / "data"
OUT = ROOT / "analysis" / "results" / "rater_agreement.json"


def ratings(path: Path) -> pd.Series:
    ws = load_workbook(path, data_only=True)["Rate here"]
    rows = {r[0]: r[13] for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None}
    return pd.Series(rows, name=path.stem).astype("Int64")


def agreement(a: pd.Series, b: pd.Series) -> dict:
    pa, pb = a >= 2, b >= 2
    return {
        "n": len(a),
        "weighted_kappa_linear": round(float(cohen_kappa_score(a, b, weights="linear", labels=[1, 2, 3])), 3),
        "kappa_unweighted": round(float(cohen_kappa_score(a, b, labels=[1, 2, 3])), 3),
        "exact_agreement": round(float((a == b).mean()), 3),
        "plausible_agreement": round(float((pa == pb).mean()), 3),
        "kappa_plausible_vs_not": round(float(cohen_kappa_score(pa, pb)), 3),
        "teacher_plausible_rate": round(float(pb.mean()), 3),
        "researcher_plausible_rate": round(float(pa.mean()), 3),
        "crosstab_researcher_by_teacher": pd.crosstab(a, b).to_dict(),
    }


def main() -> dict:
    r = ratings(DATA / "plausibility_rating_sheet.xlsx")
    t = ratings(DATA / "plausibility_rating_sheet_TEACHER.xlsx")
    both = pd.concat([r.rename("r"), t.rename("t")], axis=1).dropna()
    missing = sorted(set(r.index) - set(both.index))
    if missing:
        print(f"Not rated by both yet: {len(missing)} items, e.g. {missing[:10]}")
    out = {"all_items": agreement(both["r"], both["t"])}
    key = pd.read_csv(DATA / "plausibility_rating_key.csv")
    dqn_items = key.loc[key["version"] == "dqn", "item"]
    sub = both.loc[both.index.isin(dqn_items)]
    if len(sub):
        out["dqn_alone"] = agreement(sub["r"], sub["t"])
    out["criterion"] = "weighted kappa > 0.60 (substantial, Landis & Koch 1977)"
    OUT.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    main()
