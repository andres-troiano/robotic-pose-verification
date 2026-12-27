from pathlib import Path

from pose_verification.cli.replay_pilot import main


HEADER = (
    "category,scene,sensor,generator,source_view,candidate_index0,"
    "support_v10,selected_v10,max_displacement_sym_mm,nominal_diameter_mm,"
    "max_le_2mm,max_le_05pct,max_le_10pct,max_le_15pct"
)


def test_cli_replays_synthetic_table(tmp_path: Path) -> None:
    csv_path = tmp_path / "pilot.csv"
    csv_path.write_text(
        HEADER + "\n"
        "part,1,ensenso,ppf,10,0,0.90,1,1.00,20.0,1,1,1,1\n"
        "part,1,ensenso,ppf,10,1,0.40,0,5.00,20.0,0,0,0,0\n"
        "part,2,ensenso,ppf,10,0,0.50,1,1.00,20.0,1,1,1,1\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"
    report_path = tmp_path / "report.md"
    status = main(
        [
            "--csv",
            str(csv_path),
            "--output-dir",
            str(output_dir),
            "--report",
            str(report_path),
        ]
    )
    assert status == 0
    audit = (output_dir / "replay_audit.csv").read_text(encoding="utf-8")
    report = report_path.read_text(encoding="utf-8")
    assert "winner_id" in audit
    assert "always_forward" in audit
    assert "support_ge_0.70" in audit
    assert "SHA-256" in report
    assert "CC BY-NC-SA 4.0" in report


def test_cli_reports_missing_input(tmp_path: Path) -> None:
    status = main(
        [
            "--csv",
            str(tmp_path / "missing.csv"),
            "--output-dir",
            str(tmp_path / "out"),
            "--report",
            str(tmp_path / "report.md"),
        ]
    )
    assert status == 1
    assert not (tmp_path / "report.md").exists()
