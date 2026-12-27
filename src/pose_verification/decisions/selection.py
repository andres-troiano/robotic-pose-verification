"""Rank eligible candidates and decide whether to hand off one pose per view."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random

# Frozen tie-break seed. Exact within-view score ties are ordered by a seeded
# permutation of unique candidate keys, independent of input order and labels.
TIE_BREAK_SEED = 17


@dataclass(frozen=True)
class CandidateScore:
    """Label-free candidate used for ranking and abstention."""

    candidate_key: str
    view_key: str
    score: float
    eligible: bool = True


@dataclass(frozen=True)
class ViewDecision:
    """One decision for one view, recorded before any label join."""

    view_key: str
    winner_key: str | None
    winner_score: float | None
    forwarded: bool
    candidate_count: int
    eligible_count: int
    empty: bool
    all_ineligible: bool
    tie_broken: bool
    ranked_eligible_keys: tuple[str, ...]


def select_view_decisions(
    candidates: Sequence[CandidateScore],
    view_inventory: Sequence[str],
    *,
    threshold: float | None,
    seed: int = TIE_BREAK_SEED,
) -> list[ViewDecision]:
    """Select at most one eligible candidate per inventoried view.

    Ranking uses score alone. Exact ties use a seeded permutation of unique
    candidate keys. A threshold, when given, is applied to the winner only.
    Views in the inventory with no candidates, or with no eligible candidates,
    abstain. Labels, file paths and table field names are not used.
    """

    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("threshold must be finite when provided")

    inventory = _unique_inventory(view_inventory)
    grouped = _group_candidates(candidates, inventory)
    decisions: list[ViewDecision] = []
    for view_key in inventory:
        view_candidates = grouped[view_key]
        decisions.append(
            _decide_view(
                view_key,
                view_candidates,
                threshold=threshold,
                seed=seed,
            )
        )
    return decisions


def _unique_inventory(view_inventory: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for view_key in view_inventory:
        if view_key in seen:
            raise ValueError(f"duplicate view key in inventory: {view_key}")
        seen.add(view_key)
        ordered.append(view_key)
    return ordered


def _group_candidates(
    candidates: Sequence[CandidateScore],
    inventory: Sequence[str],
) -> dict[str, list[CandidateScore]]:
    inventory_set = set(inventory)
    grouped: dict[str, list[CandidateScore]] = {view_key: [] for view_key in inventory}
    seen_keys: set[str] = set()
    for candidate in candidates:
        if candidate.candidate_key in seen_keys:
            raise ValueError(f"duplicate candidate key: {candidate.candidate_key}")
        seen_keys.add(candidate.candidate_key)
        if candidate.view_key not in inventory_set:
            raise ValueError(
                f"candidate {candidate.candidate_key} refers to view "
                f"{candidate.view_key} missing from the inventory"
            )
        if not math.isfinite(candidate.score):
            raise ValueError(f"nonfinite score for candidate {candidate.candidate_key}")
        grouped[candidate.view_key].append(candidate)
    return grouped


def _decide_view(
    view_key: str,
    candidates: Sequence[CandidateScore],
    *,
    threshold: float | None,
    seed: int,
) -> ViewDecision:
    eligible = [candidate for candidate in candidates if candidate.eligible]
    empty = len(candidates) == 0
    all_ineligible = (not empty) and len(eligible) == 0
    if not eligible:
        return ViewDecision(
            view_key=view_key,
            winner_key=None,
            winner_score=None,
            forwarded=False,
            candidate_count=len(candidates),
            eligible_count=0,
            empty=empty,
            all_ineligible=all_ineligible,
            tie_broken=False,
            ranked_eligible_keys=(),
        )

    ranked = _rank_eligible(eligible, seed=seed)
    winner = ranked[0]
    top_score = winner.score
    tie_broken = sum(1 for candidate in eligible if candidate.score == top_score) > 1
    forwarded = True if threshold is None else winner.score >= threshold
    return ViewDecision(
        view_key=view_key,
        winner_key=winner.candidate_key,
        winner_score=winner.score,
        forwarded=forwarded,
        candidate_count=len(candidates),
        eligible_count=len(eligible),
        empty=False,
        all_ineligible=False,
        tie_broken=tie_broken,
        ranked_eligible_keys=tuple(candidate.candidate_key for candidate in ranked),
    )


def _rank_eligible(
    eligible: Sequence[CandidateScore],
    *,
    seed: int,
) -> list[CandidateScore]:
    permutation = _seeded_permutation(
        [candidate.candidate_key for candidate in eligible],
        seed=seed,
    )
    return sorted(
        eligible,
        key=lambda candidate: (-candidate.score, permutation[candidate.candidate_key]),
    )


def _seeded_permutation(keys: Sequence[str], *, seed: int) -> dict[str, int]:
    ordered = sorted(keys)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return {key: index for index, key in enumerate(ordered)}
