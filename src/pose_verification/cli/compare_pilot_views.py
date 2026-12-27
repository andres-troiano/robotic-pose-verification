"""Reconcile reconstructed development views with the derived pilot table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from pose_verification.datasets.robi import load_pilot_table, make_candidate_key
from pose_verification.datasets.robi_inventory import development_view_inventory
from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    select_view_decisions,
)
from pose_verification.evaluation.labels import TOLERANCES

SUPPORT_ATOL = 1e-6
ERROR_ATOL_MM = 0.05


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Join reconstructed development views to the pilot fixture."
    )
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--pilot-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    inventory = [view.view_key for view in development_view_inventory()]
    reconstructed = {
        row["candidate_key"]: row
        for row in csv.DictReader(args.candidates.open(encoding="utf-8"))
    }
    references = {
        row["candidate_key"]: row
        for row in csv.DictReader(args.references.open(encoding="utf-8"))
    }
    views = {
        row["view_key"]: row for row in csv.DictReader(args.views.open(encoding="utf-8"))
    }
    pilot = [
        proposal
        for proposal in load_pilot_table(args.pilot_csv)
        if proposal.view_key in set(inventory)
    ]
    identity_errors = _pilot_identity_errors(args.pilot_csv, set(inventory))
    pilot_keys = {proposal.candidate_key for proposal in pilot}
    recon_keys = set(reconstructed)
    missing = sorted(pilot_keys - recon_keys)
    extra = sorted(recon_keys - pilot_keys)

    rows = []
    label_disagreements = []
    for proposal in pilot:
        key = proposal.candidate_key
        if key not in reconstructed or key not in references:
            continue
        recon = reconstructed[key]
        refer = references[key]
        support_defined = recon.get("support", "") != ""
        row = {
            "candidate_key": key,
            "view_key": proposal.view_key,
            "support_defined": support_defined,
            "support_reconstructed": float(recon["support"]) if support_defined else None,
            "support_pilot": proposal.support_v10,
            "support_abs_delta": (
                abs(float(recon["support"]) - proposal.support_v10)
                if support_defined
                else None
            ),
            "error_sym_reconstructed": float(refer["max_displacement_sym_mm"]),
            "error_sym_pilot": proposal.max_displacement_sym_mm,
            "error_sym_abs_delta": abs(
                float(refer["max_displacement_sym_mm"]) - proposal.max_displacement_sym_mm
            ),
            "error_no_sym_reconstructed": float(refer["max_displacement_no_sym_mm"]),
            "error_no_sym_pilot": identity_errors[key],
            "error_no_sym_abs_delta": abs(
                float(refer["max_displacement_no_sym_mm"]) - identity_errors[key]
            ),
        }
        for tolerance in TOLERANCES:
            recon_label = str(refer[f"label_{tolerance.name}"]) == "True"
            if recon_label != proposal.recorded_labels[tolerance.name]:
                label_disagreements.append(
                    {
                        "candidate_key": key,
                        "tolerance": tolerance.name,
                        "reconstructed": recon_label,
                        "pilot": proposal.recorded_labels[tolerance.name],
                    }
                )
        rows.append(row)

    ranking_changes = []
    decision_changes = []
    for view_key in inventory:
        view_pilot = [proposal for proposal in pilot if proposal.view_key == view_key]
        recon_view = [
            reconstructed[proposal.candidate_key]
            for proposal in view_pilot
            if proposal.candidate_key in reconstructed
        ]
        ranking_recon = [
            row["candidate_key"]
            for row in sorted(
                recon_view,
                key=lambda item: (
                    int(item["rank"]) if item["rank"] != "" else 10**9,
                    int(item["candidate_index0"]),
                ),
            )
            if row["rank"] != ""
        ]
        ranking_pilot = [
            decision.ranked_eligible_keys
            for decision in select_view_decisions(
                [
                    CandidateScore(
                        candidate_key=proposal.candidate_key,
                        view_key=proposal.view_key,
                        score=proposal.support_v10,
                        eligible=True,
                    )
                    for proposal in view_pilot
                ],
                [view_key],
                threshold=None,
                seed=TIE_BREAK_SEED,
            )
        ][0]
        if ranking_recon != list(ranking_pilot):
            ranking_changes.append(
                {
                    "view_key": view_key,
                    "reconstructed": ranking_recon,
                    "pilot": list(ranking_pilot),
                }
            )
        recon_winner = views[view_key]["always_forward_winner"]
        pilot_winner = ranking_pilot[0] if ranking_pilot else None
        if recon_winner != pilot_winner:
            recon_score = float(views[view_key]["always_forward_score"] or 0.0)
            decision_changes.append(
                {
                    "view_key": view_key,
                    "reconstructed_winner": recon_winner,
                    "pilot_winner": pilot_winner,
                    "reconstructed_score": recon_score,
                    "near_threshold": abs(recon_score - 0.70),
                }
            )
        recon_forward = views[view_key]["support_ge_0.70_forwarded"] == "True"
        pilot_forward = bool(ranking_pilot) and next(
            proposal.support_v10
            for proposal in view_pilot
            if proposal.candidate_key == ranking_pilot[0]
        ) >= 0.70
        if recon_forward != pilot_forward:
            decision_changes.append(
                {
                    "view_key": view_key,
                    "policy": "support_ge_0.70",
                    "reconstructed_forwarded": recon_forward,
                    "pilot_forwarded": pilot_forward,
                    "reconstructed_score": float(
                        views[view_key]["always_forward_score"] or 0.0
                    ),
                }
            )

    payload = {
        "inventory": inventory,
        "n_pilot": len(pilot),
        "n_reconstructed": len(reconstructed),
        "missing_keys": missing,
        "extra_keys": extra,
        "support_atol": SUPPORT_ATOL,
        "error_atol_mm": ERROR_ATOL_MM,
        "max_support_abs_delta": max(
            (
                row["support_abs_delta"]
                for row in rows
                if row["support_abs_delta"] is not None
            ),
            default=None,
        ),
        "max_error_sym_abs_delta": max(
            (row["error_sym_abs_delta"] for row in rows), default=None
        ),
        "n_support_outside_atol": sum(
            row["support_abs_delta"] is not None
            and row["support_abs_delta"] > SUPPORT_ATOL
            for row in rows
        ),
        "n_undefined_support": sum(not row["support_defined"] for row in rows),
        "n_sym_error_outside_atol": sum(
            row["error_sym_abs_delta"] > ERROR_ATOL_MM for row in rows
        ),
        "label_disagreements": label_disagreements,
        "ranking_changes": ranking_changes,
        "decision_changes": decision_changes,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


def _pilot_identity_errors(path: Path, inventory: set[str]) -> dict[str, float]:
    errors: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            view_key = "|".join(
                (
                    row["category"],
                    row["scene"],
                    row["sensor"],
                    row["generator"],
                    row["source_view"],
                )
            )
            if view_key in inventory:
                key = make_candidate_key(view_key, int(row["candidate_index0"]))
                errors[key] = float(row["max_displacement_no_sym_mm"])
    return errors


if __name__ == "__main__":
    raise SystemExit(main())
