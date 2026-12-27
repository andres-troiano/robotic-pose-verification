"""Join recorded decisions to reference labels and count view outcomes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from pose_verification.decisions.selection import ViewDecision

CORRECT_HANDOFF = "correct_handoff"
INCORRECT_HANDOFF_VALID_ALTERNATIVE = "incorrect_handoff_valid_alternative"
INCORRECT_HANDOFF_NO_VALID_OPTION = "incorrect_handoff_no_valid_option"
AVOIDABLE_ABSTENTION = "avoidable_abstention"
ABSTENTION_WITHOUT_VALID_OPTION = "abstention_without_valid_option"

OUTCOME_NAMES = (
    CORRECT_HANDOFF,
    INCORRECT_HANDOFF_VALID_ALTERNATIVE,
    INCORRECT_HANDOFF_NO_VALID_OPTION,
    AVOIDABLE_ABSTENTION,
    ABSTENTION_WITHOUT_VALID_OPTION,
)


@dataclass(frozen=True)
class CandidateReference:
    """Evaluation-only label for one generated proposal."""

    candidate_key: str
    view_key: str
    valid: bool
    displacement_mm: float


@dataclass(frozen=True)
class ViewOutcome:
    """Retrospective outcome for one view after the decision is frozen."""

    view_key: str
    winner_key: str | None
    winner_score: float | None
    winner_displacement_mm: float | None
    forwarded: bool
    available: bool
    eligible_available: bool
    first_valid_rank: int | None
    outcome: str
    empty: bool
    all_ineligible: bool


@dataclass(frozen=True)
class OutcomeCounts:
    """Simple counts over a view inventory."""

    views: int
    views_with_valid_option: int
    eligible_views_with_valid_option: int
    handoffs: int
    correct_handoffs: int
    incorrect_handoffs: int
    incorrect_handoff_valid_alternative: int
    incorrect_handoff_no_valid_option: int
    avoidable_abstentions: int
    abstentions_without_valid_option: int
    empty_views: int
    all_ineligible_views: int
    coverage: float
    selective_risk: float | None

    def partitioned_total(self) -> int:
        return (
            self.correct_handoffs
            + self.incorrect_handoff_valid_alternative
            + self.incorrect_handoff_no_valid_option
            + self.avoidable_abstentions
            + self.abstentions_without_valid_option
        )


def operational_references(
    references: Sequence[CandidateReference],
    valid_transform_keys: set[str],
) -> list[CandidateReference]:
    """Drop invalid transforms from availability and later candidate losses."""

    return [
        reference
        for reference in references
        if reference.candidate_key in valid_transform_keys
    ]


def evaluate_view_outcomes(
    decisions: Sequence[ViewDecision],
    references: Sequence[CandidateReference],
    view_inventory: Sequence[str],
) -> list[ViewOutcome]:
    """Attach labels to frozen decisions. Availability uses every generated proposal."""

    inventory = list(view_inventory)
    decision_by_view = _index_decisions(decisions, inventory)
    references_by_view = _group_references(references, inventory)
    outcomes: list[ViewOutcome] = []
    for view_key in inventory:
        decision = decision_by_view[view_key]
        view_references = references_by_view[view_key]
        outcomes.append(_evaluate_view(decision, view_references))
    return outcomes


def summarize_outcomes(outcomes: Sequence[ViewOutcome]) -> OutcomeCounts:
    counts = {name: 0 for name in OUTCOME_NAMES}
    views_with_valid_option = 0
    eligible_views_with_valid_option = 0
    handoffs = 0
    empty_views = 0
    all_ineligible_views = 0
    for outcome in outcomes:
        counts[outcome.outcome] += 1
        if outcome.available:
            views_with_valid_option += 1
        if outcome.eligible_available:
            eligible_views_with_valid_option += 1
        if outcome.forwarded:
            handoffs += 1
        if outcome.empty:
            empty_views += 1
        if outcome.all_ineligible:
            all_ineligible_views += 1

    views = len(outcomes)
    incorrect = (
        counts[INCORRECT_HANDOFF_VALID_ALTERNATIVE]
        + counts[INCORRECT_HANDOFF_NO_VALID_OPTION]
    )
    coverage = (handoffs / views) if views else 0.0
    selective_risk = (incorrect / handoffs) if handoffs else None
    summary = OutcomeCounts(
        views=views,
        views_with_valid_option=views_with_valid_option,
        eligible_views_with_valid_option=eligible_views_with_valid_option,
        handoffs=handoffs,
        correct_handoffs=counts[CORRECT_HANDOFF],
        incorrect_handoffs=incorrect,
        incorrect_handoff_valid_alternative=counts[INCORRECT_HANDOFF_VALID_ALTERNATIVE],
        incorrect_handoff_no_valid_option=counts[INCORRECT_HANDOFF_NO_VALID_OPTION],
        avoidable_abstentions=counts[AVOIDABLE_ABSTENTION],
        abstentions_without_valid_option=counts[ABSTENTION_WITHOUT_VALID_OPTION],
        empty_views=empty_views,
        all_ineligible_views=all_ineligible_views,
        coverage=coverage,
        selective_risk=selective_risk,
    )
    if summary.partitioned_total() != views:
        raise RuntimeError("outcome counts do not partition the view inventory")
    return summary


def _index_decisions(
    decisions: Sequence[ViewDecision],
    inventory: Sequence[str],
) -> dict[str, ViewDecision]:
    indexed = {decision.view_key: decision for decision in decisions}
    if len(indexed) != len(decisions):
        raise ValueError("duplicate view decision")
    missing = [view_key for view_key in inventory if view_key not in indexed]
    extra = [view_key for view_key in indexed if view_key not in set(inventory)]
    if missing or extra:
        raise ValueError("decisions must cover the view inventory exactly")
    return indexed


def _group_references(
    references: Sequence[CandidateReference],
    inventory: Sequence[str],
) -> dict[str, list[CandidateReference]]:
    inventory_set = set(inventory)
    grouped: dict[str, list[CandidateReference]] = defaultdict(list)
    seen: set[str] = set()
    for reference in references:
        if reference.candidate_key in seen:
            raise ValueError(f"duplicate reference key: {reference.candidate_key}")
        seen.add(reference.candidate_key)
        if reference.view_key not in inventory_set:
            raise ValueError(
                f"reference {reference.candidate_key} refers to view "
                f"{reference.view_key} missing from the inventory"
            )
        grouped[reference.view_key].append(reference)
    return grouped


def _evaluate_view(
    decision: ViewDecision,
    references: Sequence[CandidateReference],
) -> ViewOutcome:
    by_key = {reference.candidate_key: reference for reference in references}
    available = any(reference.valid for reference in references)
    eligible_keys = set(decision.ranked_eligible_keys)
    eligible_available = any(
        reference.valid and reference.candidate_key in eligible_keys
        for reference in references
    )
    first_valid_rank = _first_valid_rank(decision.ranked_eligible_keys, by_key)
    winner_reference = (
        by_key.get(decision.winner_key) if decision.winner_key is not None else None
    )
    winner_displacement = (
        winner_reference.displacement_mm if winner_reference is not None else None
    )

    if decision.forwarded:
        if decision.winner_key is None or winner_reference is None:
            raise ValueError(
                f"forwarded view {decision.view_key} is missing a winner reference"
            )
        if winner_reference.valid:
            outcome = CORRECT_HANDOFF
        elif available:
            outcome = INCORRECT_HANDOFF_VALID_ALTERNATIVE
        else:
            outcome = INCORRECT_HANDOFF_NO_VALID_OPTION
    elif available:
        outcome = AVOIDABLE_ABSTENTION
    else:
        outcome = ABSTENTION_WITHOUT_VALID_OPTION

    return ViewOutcome(
        view_key=decision.view_key,
        winner_key=decision.winner_key,
        winner_score=decision.winner_score,
        winner_displacement_mm=winner_displacement,
        forwarded=decision.forwarded,
        available=available,
        eligible_available=eligible_available,
        first_valid_rank=first_valid_rank,
        outcome=outcome,
        empty=decision.empty,
        all_ineligible=decision.all_ineligible,
    )


def _first_valid_rank(
    ranked_eligible_keys: Sequence[str],
    references: dict[str, CandidateReference],
) -> int | None:
    for index, candidate_key in enumerate(ranked_eligible_keys, start=1):
        reference = references.get(candidate_key)
        if reference is not None and reference.valid:
            return index
    return None
