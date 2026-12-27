"""Compare reconstructed view outputs with the derived pilot table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from pose_verification.datasets.robi import load_pilot_table
from pose_verification.evaluation.labels import TOLERANCES, label_candidate

SUPPORT_ATOL = 1e-6
ERROR_ATOL_MM = 0.05


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Join reconstructed candidates to the pilot fixture."
    )
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--pilot-csv", required=True, type=Path)
    parser.add_argument("--category", default="tube_fitting")
    parser.add_argument("--scene", default="4")
    parser.add_argument("--sensor", default="Ensenso")
    parser.add_argument("--generator", default="PPF")
    parser.add_argument("--view", default="10")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    reconstructed = {
        int(row["candidate_index0"]): row
        for row in csv.DictReader(args.candidates.open(encoding="utf-8"))
    }
    references = {
        int(row["candidate_index0"]): row
        for row in csv.DictReader(args.references.open(encoding="utf-8"))
    }
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    pilot = [
        proposal
        for proposal in load_pilot_table(args.pilot_csv)
        if proposal.category == args.category
        and proposal.scene == str(args.scene)
        and proposal.sensor == args.sensor
        and proposal.generator == args.generator
        and proposal.source_view == str(args.view)
    ]
    if len(pilot) != len({proposal.candidate_index0 for proposal in pilot}):
        raise ValueError("pilot keys for this view are not unique")
    pilot_by_index = {proposal.candidate_index0: proposal for proposal in pilot}
    missing = sorted(set(pilot_by_index) - set(reconstructed))
    extra = sorted(set(reconstructed) - set(pilot_by_index))
    identity_errors = _pilot_identity_errors(args.pilot_csv, args)
    rows = []
    disagreements = []
    for index in sorted(set(reconstructed) & set(pilot_by_index)):
        recon = reconstructed[index]
        refer = references[index]
        fixture = pilot_by_index[index]
        row = {
            "candidate_index0": index,
            "support_reconstructed": float(recon["support"]),
            "support_pilot": fixture.support_v10,
            "support_abs_delta": abs(float(recon["support"]) - fixture.support_v10),
            "error_sym_reconstructed": float(refer["max_displacement_sym_mm"]),
            "error_sym_pilot": fixture.max_displacement_sym_mm,
            "error_sym_abs_delta": abs(
                float(refer["max_displacement_sym_mm"]) - fixture.max_displacement_sym_mm
            ),
            "error_no_sym_reconstructed": float(refer["max_displacement_no_sym_mm"]),
            "error_no_sym_pilot": identity_errors[index],
            "error_no_sym_abs_delta": abs(
                float(refer["max_displacement_no_sym_mm"]) - identity_errors[index]
            ),
        }
        for tolerance in TOLERANCES:
            recon_label = label_candidate(
                float(refer["max_displacement_sym_mm"]),
                fixture.nominal_diameter_mm,
                tolerance,
            )
            if recon_label != fixture.recorded_labels[tolerance.name]:
                disagreements.append(
                    {
                        "candidate_index0": index,
                        "tolerance": tolerance.name,
                        "reconstructed": recon_label,
                        "pilot": fixture.recorded_labels[tolerance.name],
                    }
                )
        rows.append(row)

    ranking_recon = [
        int(key.rsplit("|", 1)[-1])
        for key in decisions["always_forward"]["ranked_eligible_keys"]
    ]
    ranking_pilot = [
        proposal.candidate_index0
        for proposal in sorted(
            pilot, key=lambda item: (-item.support_v10, item.candidate_index0)
        )
    ]
    payload = {
        "missing_keys": missing,
        "extra_keys": extra,
        "support_atol": SUPPORT_ATOL,
        "error_atol_mm": ERROR_ATOL_MM,
        "max_support_abs_delta": max((row["support_abs_delta"] for row in rows), default=None),
        "max_error_sym_abs_delta": max(
            (row["error_sym_abs_delta"] for row in rows), default=None
        ),
        "max_error_no_sym_abs_delta": max(
            (row["error_no_sym_abs_delta"] for row in rows), default=None
        ),
        "support_within_tol": all(row["support_abs_delta"] <= SUPPORT_ATOL for row in rows),
        "sym_error_within_tol": all(
            row["error_sym_abs_delta"] <= ERROR_ATOL_MM for row in rows
        ),
        "label_disagreements": disagreements,
        "ranking_reconstructed": ranking_recon,
        "ranking_pilot_support": ranking_pilot,
        "ranking_equal": ranking_recon == ranking_pilot[: len(ranking_recon)],
        "always_forward_winner": decisions["always_forward"]["winner_key"],
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


def _pilot_identity_errors(path: Path, args: argparse.Namespace) -> dict[int, float]:
    errors: dict[int, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (
                row["category"] == args.category
                and row["scene"] == str(args.scene)
                and row["sensor"] == args.sensor
                and row["generator"] == args.generator
                and row["source_view"] == str(args.view)
            ):
                errors[int(row["candidate_index0"])] = float(
                    row["max_displacement_no_sym_mm"]
                )
    return errors


if __name__ == "__main__":
    raise SystemExit(main())
