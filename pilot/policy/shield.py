"""Guardrails ("shielding"): rules that rule out actions no teacher would
choose, applied on top of a learned policy. Each rule is a small class, so
rules can be added or tested on their own."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from environment.custom_env import ACTION_NAMES
from pilot.core.states import BehaviouralState
from pilot.core.tasks import MAX_LEVEL, MIN_LEVEL
from pilot.policy.dqn import ActionScorer


class GuardrailRule(ABC):
    @abstractmethod
    def ruled_out(self, state: BehaviouralState, difficulty: int) -> dict[str, str]:
        """Actions this rule forbids here, each with the reason."""


@dataclass(frozen=True)
class StateRule(GuardrailRule):
    """Forbid some actions whenever the learner is in a given state."""
    state: BehaviouralState
    reasons: tuple[tuple[str, str], ...]   # (action, reason)

    def ruled_out(self, state, difficulty):
        return dict(self.reasons) if state == self.state else {}


@dataclass(frozen=True)
class DifficultyBoundsRule(GuardrailRule):
    """Don't lower difficulty at the easiest level or raise it at the hardest."""

    def ruled_out(self, state, difficulty):
        out = {}
        if difficulty <= MIN_LEVEL:
            out["decrease_difficulty"] = "already at the easiest level"
        if difficulty >= MAX_LEVEL:
            out["increase_difficulty"] = "already at the hardest level"
        return out


def _not_when(state: BehaviouralState) -> StateRule:
    word = state.label.lower()
    return StateRule(state, (
        ("advance_topic", f"do not move on while the learner is {word}"),
        ("increase_difficulty", f"do not make it harder while the learner is {word}"),
        ("introduce_challenge", f"do not add a challenge while the learner is {word}"),
    ))


# The rules evaluated in the report (Section 4.3.4). The analysis scripts use
# these, so the report's figures can be reproduced exactly.
DEFAULT_RULES: tuple[GuardrailRule, ...] = (
    StateRule(BehaviouralState.ON_TASK,
              (("decrease_difficulty", "do not make it easier for a learner who is coping"),)),
    _not_when(BehaviouralState.STUCK),
    _not_when(BehaviouralState.STRUGGLING),
    DifficultyBoundsRule(),
)

# The rules the running prototype uses, added after the defense. The pilot data
# showed the policy offering "simpler" questions to learners who were coping, so
# both ways of making it easier are ruled out for them.
LIVE_RULES: tuple[GuardrailRule, ...] = (
    StateRule(BehaviouralState.ON_TASK, (
        ("decrease_difficulty", "do not make it easier for a learner who is coping"),
        ("repeat_simplified", "do not make it easier for a learner who is coping"),
    )),
    _not_when(BehaviouralState.STUCK),
    _not_when(BehaviouralState.STRUGGLING),
    DifficultyBoundsRule(),
)

# Live only: right after a wrong answer, never push the learner on, whatever the label.
AFTER_WRONG = {
    "increase_difficulty": "do not make it harder right after a wrong answer",
    "introduce_challenge": "do not add a challenge right after a wrong answer",
    "advance_topic": "do not move on right after a wrong answer",
}

# Live only: when a coping learner has the policy's choice ruled out, keep the
# level and change the kind of puzzle, rather than take the policy's next-best
# choice, which tended to be a hint or a simpler question.
ON_TASK_FALLBACK = "change_task_type"


@dataclass(frozen=True)
class Decision:
    model: str
    raw_action: str            # the policy's own first choice
    action: str                # after guardrails
    guardrail: str | None      # why the raw choice was ruled out, if it was
    scores: tuple[float, ...]

    @property
    def raw_action_index(self) -> int:
        return ACTION_NAMES.index(self.raw_action)

    @property
    def action_index(self) -> int:
        return ACTION_NAMES.index(self.action)


class Shield:
    """`Shield(scorer)` applies the report's rules. `Shield.live(scorer)` applies
    the prototype's post-defense rules: LIVE_RULES, no pushing on right after a
    wrong answer, and a fixed fallback for learners who are coping."""

    def __init__(self, scorer: ActionScorer, rules: tuple[GuardrailRule, ...] = DEFAULT_RULES,
                 after_wrong: bool = False, on_task_fallback: str | None = None) -> None:
        self.scorer = scorer
        self.rules = rules
        self.after_wrong = after_wrong
        self.on_task_fallback = on_task_fallback

    @classmethod
    def live(cls, scorer: ActionScorer) -> Shield:
        return cls(scorer, LIVE_RULES, after_wrong=True, on_task_fallback=ON_TASK_FALLBACK)

    def ruled_out(self, state: BehaviouralState, difficulty: int) -> dict[str, str]:
        blocked: dict[str, str] = {}
        for rule in self.rules:
            for action, reason in rule.ruled_out(state, difficulty).items():
                blocked.setdefault(action, reason)
        return blocked

    def decide(self, observation: np.ndarray, state: BehaviouralState, difficulty: int,
               last_correct: bool | None = None) -> Decision:
        scores = self.scorer.scores(observation)
        raw = ACTION_NAMES[int(np.argmax(scores))]
        blocked = self.ruled_out(state, difficulty)
        if self.after_wrong and last_correct is False:
            for action, reason in AFTER_WRONG.items():
                blocked.setdefault(action, reason)
        allowed = [i for i, name in enumerate(ACTION_NAMES) if name not in blocked]
        fallback = self.on_task_fallback
        if raw in blocked and state == BehaviouralState.ON_TASK and fallback and fallback not in blocked:
            final = fallback
        else:
            final = ACTION_NAMES[max(allowed, key=lambda i: scores[i])]
        return Decision(
            model=self.scorer.model_id,
            raw_action=raw,
            action=final,
            guardrail=blocked.get(raw) if final != raw else None,
            scores=tuple(round(float(s), 4) for s in scores),
        )
