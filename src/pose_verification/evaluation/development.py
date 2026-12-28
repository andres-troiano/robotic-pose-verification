"""Development ledgers, availability and policy accounting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
from pathlib import Path

from pose_verification.evaluation.eligibility import (
    candidate_is_evaluation_weighted,
    candidate_is_rank_eligible,
)
from pose_verification.evaluation.handoffs import (
    ABSTENTION_WITHOUT_VALID_OPTION,
    AVOIDABLE_ABSTENTION,
    CORRECT_HANDOFF,
    INCORRECT_HANDOFF_NO_VALID_OPTION,
    INCORRECT_HANDOFF_VALID_ALTERNATIVE,
)
from pose_verification.evaluation.labels import TOLERANCES
from pose_verification.evaluation.weighting import (
    hierarchical_candidate_mean,
    hierarchical_view_mean,
)

POLICIES = ("always_forward", "support_ge_0.70", "agreement_given_valid")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_run_tables(run_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    return (
        read_csv(run_dir / "candidates.csv"),
        read_csv(run_dir / "references.csv"),
        read_csv(run_dir / "views.csv"),
    )


def summarize_development_run(
    candidates: Sequence[dict[str, str]],
    references: Sequence[dict[str, str]],
    views: Sequence[dict[str, str]],
) -> dict[str, object]:
    view_category = {row["view_key"]: row["category"] for row in views}
    view_scene = {row["view_key"]: int(row["scene"]) for row in views}
    references_by_key = {row["candidate_key"]: row for row in references}
    _assert_invalid_rows_cannot_win(candidates, views)
    counts = _count_ledger(candidates, references_by_key)
    availability = {}
    decisions = {}
    for tolerance in TOLERANCES:
        availability[tolerance.name] = _availability(
            candidates, references_by_key, views, tolerance.name, view_category, view_scene
        )
        decisions[tolerance.name] = {
            policy: _policy_summary(
                views, policy, tolerance.name, view_category, view_scene
            )
            for policy in POLICIES
        }
    comparison = _compare_as_av(views, candidates, view_category, view_scene, exclude_view=None)
    comparison_without_view10 = _compare_as_av(
        views, candidates, view_category, view_scene, exclude_view=10
    )
    return {
        "n_views": len(views),
        "n_candidates": len(candidates),
        "counts": counts,
        "availability": availability,
        "decisions": decisions,
        "as_versus_av": comparison,
        "as_versus_av_excluding_view_10": comparison_without_view10,
        "determinant_flags": [
            row["candidate_key"]
            for row in candidates
            if row.get("unit_determinant_flag") == "True"
        ],
        "determinant_flag_admission": {
            "flagged": [
                row["candidate_key"]
                for row in candidates
                if row.get("unit_determinant_flag") == "True"
            ],
            "admitted": [
                row["candidate_key"]
                for row in candidates
                if row.get("unit_determinant_flag") == "True"
                and row.get("valid_transform") == "True"
            ],
            "rejected": [
                row["candidate_key"]
                for row in candidates
                if row.get("unit_determinant_flag") == "True"
                and row.get("valid_transform") != "True"
            ],
        },
        "invalid_candidates": [
            {
                "candidate_key": row["candidate_key"],
                "reasons": row.get("transform_reasons", ""),
            }
            for row in candidates
            if row.get("valid_transform") != "True"
        ],
        "empty_views": [row["view_key"] for row in views if row.get("empty") == "True"],
        "remaining_opportunity": _remaining_opportunity(
            candidates, references_by_key, views
        ),
    }


def _remaining_opportunity(candidates, references_by_key, views) -> dict[str, object]:
    by_view: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        by_view[row["view_key"]].append(row)
    no_acceptable = []
    selection_failures = []
    high_support_errors = []
    low_evidence_winners = []
    for view in views:
        view_key = view["view_key"]
        rows = by_view.get(view_key, [])
        acceptable = [
            row
            for row in rows
            if row.get("valid_transform") == "True"
            and references_by_key[row["candidate_key"]].get("label_10pct") == "True"
        ]
        if not acceptable:
            no_acceptable.append(view_key)
        winner_key = view.get("always_forward_winner") or ""
        winner = next((row for row in rows if row["candidate_key"] == winner_key), None)
        if acceptable and view.get("always_forward_outcome_10pct") != "correct_handoff":
            selection_failures.append(
                {
                    "view_key": view_key,
                    "winner_key": winner_key,
                    "first_valid_rank": view.get("first_valid_rank_10pct"),
                    "acceptable_keys": [row["candidate_key"] for row in acceptable],
                }
            )
        if winner is not None and winner.get("support") not in ("", None):
            support = float(winner["support"])
            label = references_by_key[winner_key].get("label_10pct") == "True"
            if (not label) and support >= 0.70:
                high_support_errors.append(
                    {
                        "candidate_key": winner_key,
                        "view_key": view_key,
                        "support": support,
                        "agreement": winner.get("agreement"),
                        "valid_returns": winner.get("valid_returns"),
                        "coverage": winner.get("coverage"),
                    }
                )
            valid_returns = (
                None
                if winner.get("valid_returns") in ("", None)
                else int(float(winner["valid_returns"]))
            )
            coverage = (
                None
                if winner.get("coverage") in ("", None)
                else float(winner["coverage"])
            )
            if valid_returns is not None and (
                valid_returns <= 50 or (coverage is not None and coverage < 0.20)
            ):
                low_evidence_winners.append(
                    {
                        "candidate_key": winner_key,
                        "view_key": view_key,
                        "valid_returns": valid_returns,
                        "coverage": coverage,
                        "support": support,
                        "label_10pct": label,
                    }
                )
    return {
        "views_without_acceptable_proposal": no_acceptable,
        "n_views_without_acceptable_proposal": len(no_acceptable),
        "selection_failures": selection_failures,
        "n_selection_failures": len(selection_failures),
        "high_support_errors": high_support_errors[:20],
        "n_high_support_errors": len(high_support_errors),
        "low_evidence_winners": low_evidence_winners[:20],
        "n_low_evidence_winners": len(low_evidence_winners),
    }


def _assert_invalid_rows_cannot_win(
    candidates: Sequence[dict[str, str]],
    views: Sequence[dict[str, str]],
) -> None:
    blocked = {
        row["candidate_key"]
        for row in candidates
        if not candidate_is_rank_eligible(row) and row.get("valid_transform") != "True"
    }
    winner_fields = (
        "always_forward_winner",
        "agreement_given_valid_winner",
    )
    for view in views:
        for field in winner_fields:
            winner = view.get(field) or ""
            if winner and winner in blocked:
                raise ValueError(f"invalid candidate {winner} entered {field}")
    for row in candidates:
        if row.get("valid_transform") != "True" and candidate_is_evaluation_weighted(row):
            raise ValueError(
                f"invalid candidate {row['candidate_key']} entered evaluation weights"
            )


def _count_ledger(candidates, references_by_key) -> dict[str, object]:
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for row in candidates:
        category = row["category"]
        by_category[category]["source"] += 1
        if row.get("valid_transform") == "True":
            by_category[category]["valid"] += 1
        else:
            by_category[category]["invalid"] += 1
        if row.get("off_image") == "True":
            by_category[category]["off_image"] += 1
        if row.get("zero_valid_returns") == "True":
            by_category[category]["zero_valid_returns"] += 1
        if row.get("eligible") == "True":
            by_category[category]["rank_eligible"] += 1
        reference = references_by_key[row["candidate_key"]]
        if row.get("valid_transform") == "True":
            for tolerance in TOLERANCES:
                if reference.get(f"label_{tolerance.name}") == "True":
                    by_category[category][f"acceptable_{tolerance.name}"] += 1
    totals = Counter()
    for item in by_category.values():
        totals.update(item)
    return {
        "by_category": {key: dict(value) for key, value in by_category.items()},
        "total": dict(totals),
    }


def _availability(
    candidates,
    references_by_key,
    views,
    tolerance: str,
    view_category,
    view_scene,
) -> dict[str, object]:
    valid_available = {row["view_key"]: 0.0 for row in views}
    eligible_available = {row["view_key"]: 0.0 for row in views}
    candidate_labels = []
    for row in candidates:
        if row.get("valid_transform") != "True":
            continue
        label = references_by_key[row["candidate_key"]].get(f"label_{tolerance}") == "True"
        candidate_labels.append((row["view_key"], 1.0 if label else 0.0))
        if label:
            valid_available[row["view_key"]] = 1.0
            if row.get("eligible") == "True":
                eligible_available[row["view_key"]] = 1.0
    return {
        "views_with_valid_option_raw": int(sum(valid_available.values())),
        "views_with_eligible_option_raw": int(sum(eligible_available.values())),
        "valid_option_rate": hierarchical_view_mean(
            valid_available, view_category, view_scene
        ),
        "eligible_option_rate": hierarchical_view_mean(
            eligible_available, view_category, view_scene
        ),
        "acceptable_candidate_rate": hierarchical_candidate_mean(
            candidate_labels, view_category, view_scene
        ),
    }


def _policy_summary(views, policy: str, tolerance: str, view_category, view_scene):
    outcome_field = _outcome_field(policy, tolerance)
    forwarded_field = _forwarded_field(policy)
    raw = Counter(row[outcome_field] for row in views)
    by_category = {}
    for category in sorted({row["category"] for row in views}):
        subset = [row for row in views if row["category"] == category]
        by_category[category] = _policy_counts(subset, outcome_field, forwarded_field)
    overall = _policy_counts(views, outcome_field, forwarded_field)
    weighted = {}
    for outcome in (
        CORRECT_HANDOFF,
        INCORRECT_HANDOFF_VALID_ALTERNATIVE,
        INCORRECT_HANDOFF_NO_VALID_OPTION,
        AVOIDABLE_ABSTENTION,
        ABSTENTION_WITHOUT_VALID_OPTION,
    ):
        weighted[outcome] = hierarchical_view_mean(
            {row["view_key"]: 1.0 if row[outcome_field] == outcome else 0.0 for row in views},
            view_category,
            view_scene,
        )
    coverage = hierarchical_view_mean(
        {row["view_key"]: 1.0 if row[forwarded_field] == "True" else 0.0 for row in views},
        view_category,
        view_scene,
    )
    return {
        "raw": dict(raw),
        "overall": overall,
        "by_category": by_category,
        "weighted_outcomes": weighted,
        "weighted_coverage": coverage,
    }


def _policy_counts(views, outcome_field: str, forwarded_field: str) -> dict[str, object]:
    counts = Counter(row[outcome_field] for row in views)
    handoffs = sum(row[forwarded_field] == "True" for row in views)
    incorrect = counts[INCORRECT_HANDOFF_VALID_ALTERNATIVE] + counts[INCORRECT_HANDOFF_NO_VALID_OPTION]
    n_views = len(views)
    return {
        "views": n_views,
        "correct_handoffs": counts[CORRECT_HANDOFF],
        "incorrect_handoff_valid_alternative": counts[INCORRECT_HANDOFF_VALID_ALTERNATIVE],
        "incorrect_handoff_no_valid_option": counts[INCORRECT_HANDOFF_NO_VALID_OPTION],
        "avoidable_abstentions": counts[AVOIDABLE_ABSTENTION],
        "abstentions_without_valid_option": counts[ABSTENTION_WITHOUT_VALID_OPTION],
        "handoffs": handoffs,
        "coverage": (handoffs / n_views) if n_views else 0.0,
        "risk": (incorrect / handoffs) if handoffs else None,
        "correct_per_1000_views": (1000.0 * counts[CORRECT_HANDOFF] / n_views) if n_views else 0.0,
    }


def _compare_as_av(views, candidates, view_category, view_scene, exclude_view: int | None):
    selected = [
        row
        for row in views
        if exclude_view is None or int(row["view"]) != exclude_view
    ]
    candidate_by_key = {row["candidate_key"]: row for row in candidates}
    corrections = 0
    regressions = 0
    winner_changes_same_correctness = 0
    abstention_transitions = Counter()
    winner_valid_returns = []
    winner_coverage = []
    scene_delta: dict[str, list[int]] = defaultdict(list)
    for row in selected:
        as_correct = row["always_forward_outcome_10pct"] == CORRECT_HANDOFF
        av_correct = row["agreement_given_valid_outcome_10pct"] == CORRECT_HANDOFF
        if (not as_correct) and av_correct:
            corrections += 1
        if as_correct and (not av_correct):
            regressions += 1
        if (
            row["always_forward_winner"] != row["agreement_given_valid_winner"]
            and as_correct == av_correct
        ):
            winner_changes_same_correctness += 1
        as_forward = row["always_forward_forwarded"] == "True"
        av_forward = row["agreement_given_valid_forwarded"] == "True"
        if as_forward != av_forward:
            abstention_transitions[f"as_{as_forward}_av_{av_forward}"] += 1
        winner = row["agreement_given_valid_winner"]
        if winner and winner in candidate_by_key:
            cand = candidate_by_key[winner]
            if cand.get("valid_returns") not in ("", None):
                winner_valid_returns.append(int(float(cand["valid_returns"])))
            if cand.get("coverage") not in ("", None):
                winner_coverage.append(float(cand["coverage"]))
        scene_delta[f"{row['category']}|{row['scene']}"].append(
            int(av_correct) - int(as_correct)
        )
    as_correct_flags = {
        row["view_key"]: 1.0 if row["always_forward_outcome_10pct"] == CORRECT_HANDOFF else 0.0
        for row in selected
    }
    av_correct_flags = {
        row["view_key"]: 1.0
        if row["agreement_given_valid_outcome_10pct"] == CORRECT_HANDOFF
        else 0.0
        for row in selected
    }
    selected_category = {row["view_key"]: row["category"] for row in selected}
    selected_scene = {row["view_key"]: int(row["scene"]) for row in selected}
    return {
        "n_views": len(selected),
        "corrections": corrections,
        "regressions": regressions,
        "winner_changes_same_correctness": winner_changes_same_correctness,
        "abstention_transitions": dict(abstention_transitions),
        "as_correct_rate": hierarchical_view_mean(
            as_correct_flags, selected_category, selected_scene
        )
        if selected
        else None,
        "av_correct_rate": hierarchical_view_mean(
            av_correct_flags, selected_category, selected_scene
        )
        if selected
        else None,
        "scene_correctness_delta": {
            key: (sum(values) / len(values) if values else None)
            for key, values in sorted(scene_delta.items())
        },
        "av_winner_valid_returns": _distribution(winner_valid_returns),
        "av_winner_coverage": _distribution(winner_coverage),
    }


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    ordered = sorted(values)
    mid = len(ordered) // 2
    median = (
        ordered[mid]
        if len(ordered) % 2
        else 0.5 * (ordered[mid - 1] + ordered[mid])
    )
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": median,
        "max": ordered[-1],
    }


def _outcome_field(policy: str, tolerance: str) -> str:
    return f"{policy}_outcome_{tolerance}"


def _forwarded_field(policy: str) -> str:
    if policy == "support_ge_0.70":
        return "support_ge_0.70_forwarded"
    return f"{policy}_forwarded"


