"""Figures for the final report, drawn from the pilot data and saved results.

    uv run python -m analysis.report_figures

Writes PNGs to docs/report/figures/. Every number plotted comes from
pilot/data/pilot.sqlite3 (through analysis.dataset) or analysis/results/*.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.dataset import CLASSES, blocks
from analysis.stage1 import DEPLOYED_FEATURES

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "analysis" / "results"
OUT = ROOT / "docs" / "report" / "figures"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
CHECKIN_ORDER = [("easy", "Too easy"), ("good", "Going well"), ("hard", "It's hard"), ("lost", "I'm lost")]


def error_rate_by_checkin() -> None:
    b = blocks()
    data = [b[b.checkin == c].error_rate.to_numpy() for c, _ in CHECKIN_ORDER]
    labels = [f"{name}\n(n = {len(d)})" for (_, name), d in zip(CHECKIN_ORDER, data)]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    boxed = [i for i, d in enumerate(data, start=1) if len(d) >= 5]   # too few points for a box below 5
    ax.boxplot([data[i - 1] for i in boxed], positions=boxed, widths=0.5, medianprops={"color": "black"}, showfliers=False)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=12, color="0.35", zorder=3)
    ax.set_xticks(range(1, 5), labels)
    ax.set_ylabel("Error rate in the five answers\nbefore the check-in")
    ax.set_ylim(-0.05, 1.05)
    fig.savefig(OUT / "fig_error_rate_by_checkin.png")
    plt.close(fig)


def stage1_confusion() -> None:
    """Leave-one-learner-out predictions of the deployed model, as in analysis/stage1.py."""
    df = blocks()
    y = df.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    X = df[DEPLOYED_FEATURES].to_numpy()
    pred = np.zeros_like(y)
    for train, test in LeaveOneGroupOut().split(X, y, df.learner):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[train], y[train])
        p = np.zeros((len(test), len(CLASSES)))
        p[:, m.classes_] = m.predict_proba(X[test])
        pred[test] = p.argmax(1)
    reported = json.loads((RESULTS / "stage1.json").read_text())["deployed_model"]["balanced_accuracy"]
    assert round(balanced_accuracy_score(y, pred), 3) == reported, "does not reproduce stage1.json"
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    classes = ["Under-challenged", "On task", "Needs support"]
    true_labels = ["Too easy", "Going well", "Hard or lost"]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Greys", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            share = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if share > 0.5 else "black")
    ax.set_xticks(range(3), classes, rotation=20, ha="right")
    ax.set_yticks(range(3), true_labels)
    ax.set_xlabel("Predicted by Stage 1")
    ax.set_ylabel("Learner's check-in")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    fig.savefig(OUT / "fig_stage1_confusion.png")
    plt.close(fig)


def policy_comparison() -> None:
    v2 = json.loads((RESULTS / "baseline_comparison.json").read_text())["simulators"]["v2"]
    names = ["Random", "Staircase (errors only)", "State rules", "DQN", "DQN + guardrails"]
    means = [v2[n]["mean_reward"] for n in names]
    err = np.array([[v2[n]["mean_reward"] - v2[n]["ci95"][0], v2[n]["ci95"][1] - v2[n]["mean_reward"]] for n in names]).T
    drop = [v2[n]["dropout_rate"] * 100 for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    y = np.arange(len(names))
    a1.barh(y, means, xerr=err, color="0.6", edgecolor="black", capsize=3)
    a1.axvline(0, color="black", linewidth=0.8)
    a1.set_yticks(y, names)
    a1.set_xlabel("Mean episode reward (95% CI)")
    a2.barh(y, drop, color="0.85", edgecolor="black")
    a2.set_xlabel("Learners who dropped out (%)")
    a2.set_xlim(0, 100)
    fig.savefig(OUT / "fig_policy_comparison.png")
    plt.close(fig)


def plausibility_by_state() -> None:
    p = json.loads((RESULTS / "plausibility.json").read_text())
    states = [("rushing", "Under-challenged"), ("struggling", "Needs support"), ("on_task", "On task")]
    raw = [p["by_state (dqn alone)"][s]["plausible_rate (rated 2 or 3)"] * 100 for s, _ in states]
    guarded = [p["by_state (with guardrails)"][s]["plausible_rate (rated 2 or 3)"] * 100 for s, _ in states]
    x = np.arange(len(states))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.bar(x - 0.18, raw, 0.36, color="0.55", edgecolor="black", label="DQN alone")
    ax.bar(x + 0.18, guarded, 0.36, color="0.9", edgecolor="black", label="DQN with guardrails")
    for xi, r, g in zip(x, raw, guarded):
        ax.text(xi - 0.18, r + 2, f"{r:.0f}%", ha="center", fontsize=10)
        ax.text(xi + 0.18, g + 2, f"{g:.0f}%", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{name}\n(n = 20)" for _, name in states])
    ax.set_ylabel("Decisions rated acceptable\nor better (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    fig.savefig(OUT / "fig_plausibility_by_state.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    error_rate_by_checkin()
    stage1_confusion()
    policy_comparison()
    plausibility_by_state()
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
