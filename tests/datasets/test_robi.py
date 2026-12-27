from pathlib import Path

import pytest

from pose_verification.datasets.robi import (
    PilotTableError,
    load_pilot_table,
    reconcile_recorded_labels,
    view_inventory,
)


HEADER = (
    "category,scene,sensor,generator,source_view,candidate_index0,"
    "support_v10,selected_v10,max_displacement_sym_mm,nominal_diameter_mm,"
    "max_le_2mm,max_le_05pct,max_le_10pct,max_le_15pct"
)


def _write_csv(path: Path, rows: list[str], header: str = HEADER) -> Path:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_load_named_fields_and_optional_index(tmp_path: Path) -> None:
    path = tmp_path / "pilot.csv"
    path.write_text(
        "," + HEADER + "\n"
        "0,tube fitting,1,ensenso,ppf,10,0,0.81,1,2.00,24.5,1,0,1,1\n"
        "1,tube fitting,1,ensenso,ppf,10,1,0.40,0,3.00,24.5,0,0,0,1\n",
        encoding="utf-8",
    )
    proposals = load_pilot_table(path)
    assert len(proposals) == 2
    assert proposals[0].candidate_index0 == 0
    assert proposals[0].support_v10 == 0.81
    assert view_inventory(proposals) == ["tube fitting|1|ensenso|ppf|10"]
    assert reconcile_recorded_labels(proposals) == []


def test_inclusive_label_boundaries(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "pilot.csv",
        [
            "zigzag,2,ensenso,ppf,10,0,0.5,1,2.00,76.2,1,1,1,1",
            "zigzag,2,ensenso,ppf,10,1,0.4,0,3.81,76.2,0,1,1,1",
            "zigzag,2,ensenso,ppf,10,2,0.3,0,7.62,76.2,0,0,1,1",
            "zigzag,2,ensenso,ppf,10,3,0.2,0,11.43,76.2,0,0,0,1",
        ],
    )
    proposals = load_pilot_table(path)
    assert reconcile_recorded_labels(proposals) == []
    assert proposals[0].recorded_labels["2mm"] is True
    assert proposals[1].recorded_labels["5pct"] is True
    assert proposals[2].recorded_labels["10pct"] is True
    assert proposals[3].recorded_labels["15pct"] is True


def test_duplicate_candidate_keys_are_rejected(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "pilot.csv",
        [
            "zigzag,2,ensenso,ppf,10,0,0.5,1,1.0,76.2,1,1,1,1",
            "zigzag,2,ensenso,ppf,10,0,0.4,0,1.1,76.2,1,1,1,1",
        ],
    )
    with pytest.raises(PilotTableError, match="duplicate candidate key"):
        load_pilot_table(path)


@pytest.mark.parametrize(
    "row",
    [
        "zigzag,2,ensenso,ppf,10,0,nan,1,1.0,76.2,1,1,1,1",
        "zigzag,2,ensenso,ppf,10,0,0.5,1,inf,76.2,1,1,1,1",
        "zigzag,2,ensenso,ppf,10,0,1.2,1,1.0,76.2,1,1,1,1",
        "zigzag,2,ensenso,ppf,10,0,0.5,1,-0.1,76.2,1,1,1,1",
        "zigzag,2,ensenso,ppf,10,0,0.5,1,1.0,0,1,1,1,1",
    ],
)
def test_nonfinite_and_out_of_range_values_are_rejected(tmp_path: Path, row: str) -> None:
    path = _write_csv(tmp_path / "pilot.csv", [row])
    with pytest.raises(PilotTableError):
        load_pilot_table(path)


def test_missing_required_field_reports_header(tmp_path: Path) -> None:
    path = tmp_path / "pilot.csv"
    path.write_text("category,scene\nzigzag,1\n", encoding="utf-8")
    with pytest.raises(PilotTableError, match="missing required fields"):
        load_pilot_table(path)
