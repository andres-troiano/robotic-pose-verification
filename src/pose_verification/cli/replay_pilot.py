"""Replay one support-based decision per view from a derived pilot table."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
from pathlib import Path
import sys

from pose_verification.datasets.robi import (
    PilotProposal,
    PilotTableError,
    file_sha256,
    load_pilot_table,
    reconcile_recorded_labels,
    view_inventory,
)
from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    ViewDecision,
    select_view_decisions,
)
from pose_verification.evaluation.handoffs import (
    CandidateReference,
    OutcomeCounts,
    ViewOutcome,
    evaluate_view_outcomes,
    summarize_outcomes,
)
from pose_verification.evaluation.labels import TOLERANCES, label_candidate

ALWAYS_FORWARD = "always_forward"
SUPPORT_GE_070 = "support_ge_0.70"
SUPPORT_THRESHOLD = 0.70
POLICIES = (
    (ALWAYS_FORWARD, None),
    (SUPPORT_GE_070, SUPPORT_THRESHOLD),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay one geometric-support decision per view from a derived "
            "ROBI pilot table."
        )
    )
    parser.add_argument("--csv", required=True, type=Path, help="Path to the derived pilot CSV")
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for the per-view audit table",
    )
    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help="Path for the Markdown summary",
    )
    args = parser.parse_args(argv)

    try:
        proposals = load_pilot_table(args.csv)
        discrepancies = reconcile_recorded_labels(proposals)
        if discrepancies:
            _print_discrepancies(discrepancies)
            return 2
        checksum = file_sha256(args.csv)
        inventory = view_inventory(proposals)
        candidates = _label_free_candidates(proposals)
        decisions_by_policy = {
            name: select_view_decisions(
                candidates,
                inventory,
                threshold=threshold,
                seed=TIE_BREAK_SEED,
            )
            for name, threshold in POLICIES
        }
        selected_mismatches = _reconcile_selected_v10(
            proposals,
            decisions_by_policy[ALWAYS_FORWARD],
        )
        outcomes_by_policy_tolerance: dict[tuple[str, str], list[ViewOutcome]] = {}
        summaries: dict[tuple[str, str], OutcomeCounts] = {}
        category_summaries: dict[tuple[str, str, str], OutcomeCounts] = {}
        proposal_by_key = {proposal.candidate_key: proposal for proposal in proposals}
        for policy_name, _threshold in POLICIES:
            decisions = decisions_by_policy[policy_name]
            for tolerance in TOLERANCES:
                references = _references_for_tolerance(proposals, tolerance)
                outcomes = evaluate_view_outcomes(decisions, references, inventory)
                outcomes_by_policy_tolerance[(policy_name, tolerance.name)] = outcomes
                summaries[(policy_name, tolerance.name)] = summarize_outcomes(outcomes)
                for category, category_outcomes in _group_outcomes_by_category(
                    outcomes, proposal_by_key
                ).items():
                    category_summaries[(policy_name, tolerance.name, category)] = (
                        summarize_outcomes(category_outcomes)
                    )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        audit_path = args.output_dir / "replay_audit.csv"
        _write_audit_table(
            audit_path,
            outcomes_by_policy_tolerance,
            proposal_by_key,
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            _render_report(
                csv_path=args.csv,
                checksum=checksum,
                audit_path=audit_path,
                proposals=proposals,
                inventory=inventory,
                decisions_by_policy=decisions_by_policy,
                summaries=summaries,
                category_summaries=category_summaries,
                selected_mismatches=selected_mismatches,
                command=_format_command(args),
            ),
            encoding="utf-8",
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except PilotTableError as exc:
        print(f"invalid pilot table: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {audit_path}")
    print(f"wrote {args.report}")
    return 0


def _label_free_candidates(proposals: Sequence[PilotProposal]) -> list[CandidateScore]:
    return [
        CandidateScore(
            candidate_key=proposal.candidate_key,
            view_key=proposal.view_key,
            score=proposal.support_v10,
            eligible=proposal.eligible,
        )
        for proposal in proposals
    ]


def _references_for_tolerance(proposals, tolerance) -> list[CandidateReference]:
    return [
        CandidateReference(
            candidate_key=proposal.candidate_key,
            view_key=proposal.view_key,
            valid=label_candidate(
                proposal.max_displacement_sym_mm,
                proposal.nominal_diameter_mm,
                tolerance,
            ),
            displacement_mm=proposal.max_displacement_sym_mm,
        )
        for proposal in proposals
    ]


def _reconcile_selected_v10(
    proposals: Sequence[PilotProposal],
    decisions: Sequence[ViewDecision],
) -> list[str]:
    selected = {
        proposal.view_key: proposal.candidate_key
        for proposal in proposals
        if proposal.selected_v10
    }
    selected_counts: dict[str, int] = defaultdict(int)
    for proposal in proposals:
        if proposal.selected_v10:
            selected_counts[proposal.view_key] += 1
    mismatches: list[str] = []
    for decision in decisions:
        count = selected_counts.get(decision.view_key, 0)
        if count != 1:
            mismatches.append(
                f"{decision.view_key}: expected one selected_v10 row, found {count}"
            )
            continue
        recorded = selected[decision.view_key]
        if decision.winner_key != recorded:
            mismatches.append(
                f"{decision.view_key}: ranked winner {decision.winner_key} "
                f"!= selected_v10 {recorded}"
            )
    return mismatches


def _group_outcomes_by_category(
    outcomes: Sequence[ViewOutcome],
    proposal_by_key: dict[str, PilotProposal],
) -> dict[str, list[ViewOutcome]]:
    grouped: dict[str, list[ViewOutcome]] = defaultdict(list)
    proposals_by_view: dict[str, PilotProposal] = {}
    for proposal in proposal_by_key.values():
        proposals_by_view.setdefault(proposal.view_key, proposal)
    for outcome in outcomes:
        proposal = proposals_by_view.get(outcome.view_key)
        category = proposal.category if proposal is not None else "unknown"
        grouped[category].append(outcome)
    return grouped


def _write_audit_table(
    path: Path,
    outcomes_by_policy_tolerance: dict[tuple[str, str], list[ViewOutcome]],
    proposal_by_key: dict[str, PilotProposal],
) -> None:
    fieldnames = [
        "view_key",
        "category",
        "scene",
        "policy",
        "tolerance",
        "winner_id",
        "raw_support",
        "maximum_error_mm",
        "first_valid_rank",
        "availability",
        "eligible_availability",
        "forwarded",
        "outcome",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        proposals_by_view = {}
        for proposal in proposal_by_key.values():
            proposals_by_view.setdefault(proposal.view_key, proposal)
        for (policy, tolerance), outcomes in outcomes_by_policy_tolerance.items():
            for outcome in outcomes:
                proposal = proposals_by_view.get(outcome.view_key)
                writer.writerow(
                    {
                        "view_key": outcome.view_key,
                        "category": proposal.category if proposal else "",
                        "scene": proposal.scene if proposal else "",
                        "policy": policy,
                        "tolerance": tolerance,
                        "winner_id": outcome.winner_key or "",
                        "raw_support": (
                            "" if outcome.winner_score is None else outcome.winner_score
                        ),
                        "maximum_error_mm": (
                            ""
                            if outcome.winner_displacement_mm is None
                            else outcome.winner_displacement_mm
                        ),
                        "first_valid_rank": (
                            ""
                            if outcome.first_valid_rank is None
                            else outcome.first_valid_rank
                        ),
                        "availability": outcome.available,
                        "eligible_availability": outcome.eligible_available,
                        "forwarded": outcome.forwarded,
                        "outcome": outcome.outcome,
                    }
                )


def _render_report(
    *,
    csv_path: Path,
    checksum: str,
    audit_path: Path,
    proposals: Sequence[PilotProposal],
    inventory: Sequence[str],
    decisions_by_policy: dict[str, list[ViewDecision]],
    summaries: dict[tuple[str, str], OutcomeCounts],
    category_summaries: dict[tuple[str, str, str], OutcomeCounts],
    selected_mismatches: Sequence[str],
    command: str,
) -> str:
    categories = sorted({proposal.category for proposal in proposals})
    scenes = {(proposal.category, proposal.scene) for proposal in proposals}
    sensors = sorted({proposal.sensor for proposal in proposals})
    generators = sorted({proposal.generator for proposal in proposals})
    views = sorted({proposal.source_view for proposal in proposals})
    tie_count = sum(
        1 for decision in decisions_by_policy[ALWAYS_FORWARD] if decision.tie_broken
    )
    lines = [
        "# Pilot decision replay",
        "",
        "This provisional development report replays one support-based decision per view.",
        "It verifies ranking, abstention and outcome accounting on a derived fixture.",
        "It does not reconstruct CAD geometry, annotations or rendering.",
        "",
        "## Provenance",
        "",
        "Derived from ROBI (Yang et al., IROS 2021), CC BY-NC-SA 4.0.",
        "https://www.trailab.utias.utoronto.ca/robi",
        "",
        "Transformations applied here:",
        "",
        "- Read named CSV fields and ignored an optional exported row index.",
        "- Ranked eligible proposals by `support_v10` only.",
        f"- Broke exact within-view score ties with seed `{TIE_BREAK_SEED}`.",
        "- Applied always-forward and raw-support `>= 0.70` policies to the winner.",
        "- Recomputed inclusive maximum-displacement labels from stored errors and diameters.",
        "- Joined labels only after recording each winner and decision.",
        "- Used `selected_v10` only to reconcile the ranked winner.",
        "",
        "## Command",
        "",
        "```bash",
        command,
        "```",
        "",
        f"- Input: `{csv_path}`",
        f"- SHA-256: `{checksum}`",
        f"- Audit table: `{audit_path}`",
        f"- Proposals: {len(proposals)}",
        f"- Views: {len(inventory)}",
        f"- Scenes: {len(scenes)}",
        f"- Categories: {', '.join(categories)}",
        f"- Sensors: {', '.join(sensors)}",
        f"- Generators: {', '.join(generators)}",
        f"- Source views: {', '.join(views)}",
        f"- Views with an exact top-score tie: {tie_count}",
        "",
        "## Label counts",
        "",
        "| Tolerance | Acceptable proposals |",
        "|---|---:|",
    ]
    for tolerance in TOLERANCES:
        accepted = sum(
            1
            for proposal in proposals
            if label_candidate(
                proposal.max_displacement_sym_mm,
                proposal.nominal_diameter_mm,
                tolerance,
            )
        )
        lines.append(f"| {tolerance.name} | {accepted} / {len(proposals)} |")

    lines.extend(
        [
            "",
            "## selected_v10 reconciliation",
            "",
        ]
    )
    if selected_mismatches:
        lines.append("The ranked winner differed from `selected_v10` on:")
        lines.append("")
        lines.extend(f"- {item}" for item in selected_mismatches)
    else:
        lines.append("Every view winner matched the recorded `selected_v10` row.")

    for policy_name, _threshold in POLICIES:
        lines.extend(["", f"## Policy: {policy_name}", ""])
        if policy_name == SUPPORT_GE_070:
            lines.append(
                "The 0.70 cutoff is a development illustration on raw support. "
                "It is not a probability."
            )
            lines.append("")
        lines.extend(
            [
                "| Tolerance | Views | Valid option | Correct | Wrong with alternative | Wrong without option | Avoidable abstention | Abstention without option | Coverage | Selective risk |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tolerance in TOLERANCES:
            summary = summaries[(policy_name, tolerance.name)]
            lines.append(_summary_row(tolerance.name, summary))
        lines.extend(["", "### Per category", ""])
        for category in categories:
            lines.append(f"#### {category}")
            lines.append("")
            lines.extend(
                [
                    "| Tolerance | Views | Valid option | Correct | Wrong with alternative | Wrong without option | Avoidable abstention | Abstention without option | Coverage | Selective risk |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for tolerance in TOLERANCES:
                summary = category_summaries[(policy_name, tolerance.name, category)]
                lines.append(_summary_row(tolerance.name, summary))
            lines.append("")

    lines.extend(
        [
            "## Limitations",
            "",
            "- The input table is a derived development fixture.",
            "- Displacement values are taken from the fixture and are not recomputed from CAD.",
            "- View 30 support is unused.",
            "- Weighted risk-coverage curves and calibrated thresholds are out of scope.",
            "",
        ]
    )
    return "\n".join(lines)


def _summary_row(name: str, summary: OutcomeCounts) -> str:
    risk = "undefined" if summary.selective_risk is None else f"{summary.selective_risk:.4f}"
    return (
        f"| {name} | {summary.views} | {summary.views_with_valid_option} | "
        f"{summary.correct_handoffs} | {summary.incorrect_handoff_valid_alternative} | "
        f"{summary.incorrect_handoff_no_valid_option} | {summary.avoidable_abstentions} | "
        f"{summary.abstentions_without_valid_option} | {summary.coverage:.4f} | {risk} |"
    )


def _format_command(args: argparse.Namespace) -> str:
    return (
        "uv run python -m pose_verification.cli.replay_pilot "
        f"--csv {args.csv} --output-dir {args.output_dir} --report {args.report}"
    )


def _print_discrepancies(discrepancies) -> None:
    print(
        "label discrepancies found; assumptions were left unchanged:",
        file=sys.stderr,
    )
    for item in discrepancies:
        print(
            f"{item.candidate_key} {item.tolerance}: recorded={item.recorded} "
            f"recomputed={item.recomputed} displacement={item.displacement_mm} "
            f"bound={item.bound_mm}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    raise SystemExit(main())
