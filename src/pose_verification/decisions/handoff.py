"""Label-free handoff decisions for the transfer comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math

from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    ViewDecision,
    select_view_decisions,
)


def threshold_winners(
    decisions: Sequence[ViewDecision],
    probabilities: Mapping[str, float],
    threshold: float,
) -> list[ViewDecision]:
    """Apply a probability threshold to already selected winners."""

    decided = []
    for decision in decisions:
        probability = None if decision.winner_key is None else float(probabilities[decision.winner_key])
        decided.append(
            replace(
                decision,
                winner_score=probability,
                forwarded=probability is not None and probability >= threshold,
            )
        )
    return decided


def rank_views(
    ledger: Sequence[tuple[str, str, bool]],
    view_keys: Sequence[str],
    scores: Mapping[str, float | None],
    *,
    seed: int = TIE_BREAK_SEED,
) -> list[ViewDecision]:
    """Select one winner per view from ``(candidate_key, view_key, eligible)`` rows."""

    scored = []
    for key, view_key, eligible in ledger:
        value = scores.get(key) if eligible else None
        if value is not None and not math.isfinite(value):
            raise ValueError(f"nonfinite score for {key}")
        scored.append(
            CandidateScore(
                candidate_key=key,
                view_key=view_key,
                score=0.0 if value is None else float(value),
                eligible=eligible and value is not None,
            )
        )
    return select_view_decisions(scored, view_keys, threshold=None, seed=seed)


def serialize_decisions(decisions: Sequence[ViewDecision]) -> list[dict[str, object]]:
    return [
        {
            "view_key": d.view_key,
            "winner_key": d.winner_key,
            "winner_score": d.winner_score,
            "forwarded": d.forwarded,
            "candidate_count": d.candidate_count,
            "eligible_count": d.eligible_count,
            "empty": d.empty,
            "all_ineligible": d.all_ineligible,
            "tie_broken": d.tie_broken,
            "ranked_eligible_keys": list(d.ranked_eligible_keys),
        }
        for d in decisions
    ]


def deserialize_decisions(rows: Sequence[Mapping[str, object]]) -> list[ViewDecision]:
    return [
        ViewDecision(**{**row, "ranked_eligible_keys": tuple(row["ranked_eligible_keys"])})
        for row in rows
    ]
