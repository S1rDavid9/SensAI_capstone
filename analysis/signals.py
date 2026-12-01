"""Signals against labels: the checks reported alongside Stage 1.

    uv run python -m analysis.signals

1. Whether the error rate before a check-in differs between learners who
   said they needed support ("hard" or "lost") and the others. Error rates
   are standardised within each check-in point (after questions 5, 10, 15)
   so that harder later blocks do not drive the difference; the groups are
   compared with a two-sided Mann-Whitney U test.
2. Response time per answer in the "hard" and "lost" blocks.
3. Agreement between the Stage 1 replay and the adult observation codes.
   Each code is matched to the question the learner was working on when it
   was recorded: the first answer the server received at or after the code.
   Stage 1's three classes are compared with the codes mapped to the same
   classes (stuck and struggling -> needs support, rushing -> under-challenged).
4. Session length from joining to finishing.

Results: analysis/results/signals.json (aggregates only).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy import stats

from analysis.dataset import blocks, load_tables

OUT = Path(__file__).parent / "results" / "signals.json"
REPLAY = Path(__file__).parent.parent / "pilot" / "data" / "stage2_decisions_per_answer.csv"
CODE_TO_CLASS = {"stuck": "needs_support", "struggling": "needs_support",
                 "on_task": "on_task", "rushing": "under_challenged"}


def error_rate_difference(b: pd.DataFrame) -> dict:
    z = b.groupby("block").error_rate.transform(lambda x: (x - x.mean()) / x.std())
    support = b.label == "needs_support"
    u = stats.mannwhitneyu(z[support], z[~support], alternative="two-sided")
    return {"needs_support_blocks": int(support.sum()), "other_blocks": int((~support).sum()),
            "standardised_difference_sd": round(float(z[support].mean() - z[~support].mean()), 2),
            "mann_whitney_u": float(u.statistic), "p_value": float(f"{u.pvalue:.2g}")}


def response_times(b: pd.DataFrame) -> dict:
    out = {}
    for choice in ("hard", "lost"):
        g = b[b.checkin == choice]
        out[choice] = {"blocks": len(g), "mean_of_block_median_rt_s": round(float(g.median_rt.mean()), 1),
                       "mean_error_rate": round(float(g.error_rate.mean()), 2)}
    return out


def observer_agreement(t: dict[str, pd.DataFrame]) -> dict:
    replay = pd.read_csv(REPLAY)
    codes = t["sessions"].set_index("id").participant_code
    answers, matched, agree = t["answers"], 0, 0
    needs_support_codes = 0
    for _, ob in t["observations"].iterrows():
        mine = answers[answers.session_id == ob.session_id]
        after = mine[mine.server_ms >= ob.server_ms].sort_values("question_index")
        index = int(after.iloc[0].question_index) if not after.empty else int(mine.question_index.max())
        row = replay[(replay.learner == codes[ob.session_id]) & (replay.question == index + 1)]
        if row.empty or ob.code not in CODE_TO_CLASS:
            continue
        matched += 1
        needs_support_codes += CODE_TO_CLASS[ob.code] == "needs_support"
        agree += row.iloc[0].stage1_class == CODE_TO_CLASS[ob.code]
    return {"observation_codes": len(t["observations"]), "learners_observed": int(t["observations"].session_id.nunique()),
            "matched": matched, "agreed_with_stage1": agree,
            "observer_said_struggling_or_stuck": needs_support_codes}


def session_minutes(t: dict[str, pd.DataFrame]) -> dict:
    s = t["sessions"].dropna(subset=["started_ms", "finished_ms"])
    m = (s.finished_ms - s.started_ms) / 60000
    return {"finished_sessions": len(m), "median": round(float(m.median()), 1),
            "min": round(float(m.min()), 1), "max": round(float(m.max()), 1)}


def main() -> None:
    t = load_tables()
    b = blocks(t)
    report = {"error_rate_vs_self_report": error_rate_difference(b),
              "struggling_response_times": response_times(b),
              "stage1_vs_observation": observer_agreement(t),
              "session_minutes": session_minutes(t)}
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
