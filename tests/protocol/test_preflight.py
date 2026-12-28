import json
from pathlib import Path

import pytest

from pose_verification.cli.preflight_transfer import main
from pose_verification.protocol.preflight import (
    compare_development_ledger,
    reserved_inventory_expectations,
    run_preflight,
    validate_preflight_request,
)
from pose_verification.protocol.specification import TRANSFER_TARGETS, packaged_specification
from preflight_fixtures import write_synthetic_root


SPEC = packaged_specification()


def test_reserved_expectations_are_source_counts_only() -> None:
    expected = reserved_inventory_expectations(SPEC)
    assert expected["scenes"] == 45
    assert expected["listed_views"] == 3480
    assert expected["original_proposals"] == 251219
    assert expected["empty_lists"] == 24
    assert expected["by_category"]["din_connector"]["empty_lists"] == 11
    assert expected["by_category"]["chrome_screw"]["exclusion_counts"] == "not inferred"
    assert expected["by_category"]["gear"]["observed_in_this_task"] is False


def test_synthetic_development_preflight_records_structure(tmp_path: Path) -> None:
    root = tmp_path / "root"
    hashes = write_synthetic_root(
        root,
        ("tube_fitting", "zigzag"),
        views=(1, 2),
        empty_views=(("zigzag", 5, 1),),
        invalid_camera_views=(("tube_fitting", 1, 1),),
        invalid_prediction_views=(("zigzag", 1, 1),),
        duplicate_prediction=True,
    )
    output = tmp_path / "out"
    report = run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        cad_identities=hashes,
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["observed"]["listed_views"] == 36
    assert inventory["observed"]["scenes"] == 18
    assert inventory["observed"]["extra"] == []
    assert inventory["observed"]["missing"] == []
    assert inventory["observed"]["empty_lists"] == 1
    assert inventory["observed"]["excluded_views"] == 1
    invalid = json.loads((output / "invalid_proposals.json").read_text())
    assert invalid["n_invalid"] >= 1
    exclusions = json.loads((output / "exclusions.json").read_text())
    assert exclusions["views"][0]["reason"] == "invalid_camera"
    assert report["outer_execution"] == "blocked"
    assert report["training_permission"] is False
    assert report["real_transfer_check"] is False
    visibility = json.loads((output / "visibility_encoding.json").read_text())
    assert visibility["status"] == "passed"
    alignment = json.loads((output / "frame_alignment.json").read_text())
    assert alignment["status"] == "passed"
    shared = json.loads((output / "shared_arrangements.json").read_text())
    assert shared["scene_number_is_not_identity"] is True
    assert shared["matching_scene_numbers"]


def test_empty_list_is_not_counted_as_unreadable(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("zigzag",), empty_views=(("zigzag", 5, 1),))
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["observed"]["empty_lists"] == 1
    assert inventory["observed"]["unreadable"] == []
    assert "zigzag|5|Ensenso|PPF|1" in inventory["observed"]["empty_list_keys"]


def test_missing_and_altered_inputs_fail(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",))
    missing = root / "Tube_fitting" / "Scene_1" / "Ensenso" / "Depth" / "DEPTH_view_1.png"
    missing.unlink()
    output = tmp_path / "missing"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["status"] == "failed"
    assert inventory["observed"]["missing"]

    altered_root = tmp_path / "altered"
    write_synthetic_root(altered_root, ("tube_fitting",))
    depth = altered_root / "Tube_fitting" / "Scene_1" / "Ensenso" / "Depth" / "DEPTH_view_1.png"
    depth.write_bytes(b"not-a-png")
    output_altered = tmp_path / "altered_out"
    run_preflight(
        specification=SPEC,
        root=altered_root,
        output_dir=output_altered,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=altered_root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    altered = json.loads((output_altered / "inventory_reconciliation.json").read_text())
    assert altered["status"] == "failed"
    assert altered["observed"]["unreadable"]


def test_duplicate_view_keys_fail(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",))
    list_path = root / "Tube_fitting" / "Scene_1" / "Ensenso" / "list.txt"
    list_path.write_text("view_1\nview_1\n", encoding="utf-8")
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["status"] == "failed"
    assert "duplicate" in inventory["reason"]


def test_bad_annotation_transform_fails(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",))
    path = root / "Tube_fitting" / "Scene_2" / "GT_world2obj.json"
    path.write_text(
        json.dumps({"Object_1": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 40, 0, 0, 0, 2]}),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["status"] == "failed"
    assert any(item["reason"] == "invalid annotation transform" for item in inventory["observed"]["failures"])


def test_frame_inversion_fails_alignment(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(
        root,
        ("tube_fitting",),
        inverted_annotation_scenes=(("tube_fitting", 1),),
    )
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    alignment = json.loads((output / "frame_alignment.json").read_text())
    failed = [row for row in alignment["scenes"] if row["scene"] == "tube_fitting|1"]
    assert failed[0]["status"] == "failed"


def test_visibility_encoding_rejects_values_outside_unit_interval(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",), visibility_value=1.5)
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    visibility = json.loads((output / "visibility_encoding.json").read_text())
    assert visibility["status"] == "failed"
    assert visibility["n_issues"] > 0


def test_shared_arrangement_across_categories_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(
        root,
        ("chrome_screw", "din_connector"),
        shared_annotation=(("chrome_screw", 1), ("din_connector", 1)),
    )
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    shared = json.loads((output / "shared_arrangements.json").read_text())
    assert shared["fold_conflicts"]
    assert any("fold boundary" in item["reason"] for item in shared["fold_conflicts"])
    assert shared["scene_number_is_not_identity"] is True


def test_multiple_listed_views_report_a_genuine_extra_file(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",), views=(1, 2))
    extra = root / "Tube_fitting" / "Scene_1" / "Ensenso" / "Depth" / "DEPTH_view_99.png"
    extra.write_bytes(
        (root / "Tube_fitting" / "Scene_1" / "Ensenso" / "Depth" / "DEPTH_view_1.png").read_bytes()
    )
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["status"] == "failed"
    assert "tube_fitting|1|depth|99" in inventory["observed"]["extra"]
    assert inventory["observed"]["listed_views"] == 18


def test_common_camera_sequence_is_not_a_shared_arrangement(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",), views=(1, 2))
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    shared = json.loads((output / "shared_arrangements.json").read_text())
    assert shared["shared_camera_sequences"]
    assert shared["fold_conflicts"] == []
    assert shared["finding"] == "no shared arrangements detected by the recorded checks"


def test_renamed_placement_copies_are_detected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",))
    source = json.loads(
        (root / "Tube_fitting" / "Scene_1" / "GT_world2obj.json").read_text(encoding="utf-8")
    )
    renamed = {"Object_9": source["Object_1"]}
    (root / "Tube_fitting" / "Scene_2" / "GT_world2obj.json").write_text(
        json.dumps(renamed, indent=2) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    shared = json.loads((output / "shared_arrangements.json").read_text())
    assert shared["shared_placement_sets"]
    assert any("identical parsed placement set" in item["reason"] for item in shared["fold_conflicts"])


def test_cross_scope_duplicate_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting", "chrome_screw"))
    source = (root / "Tube_fitting" / "Scene_1" / "GT_world2obj.json").read_text(encoding="utf-8")
    (root / "Chrome_screw" / "Scene_1" / "GT_world2obj.json").write_text(
        source + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    shared = json.loads((output / "shared_arrangements.json").read_text())
    assert shared["cross_category_placement_matches"]
    assert any("fold boundary" in item["reason"] for item in shared["fold_conflicts"])


def test_partial_evidence_leaves_inventory_unresolved(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting",))
    (root / "Tube_fitting" / "Scene_9" / "Ensenso" / "list.txt").unlink()
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="synthetic",
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
    )
    inventory = json.loads((output / "inventory_reconciliation.json").read_text())
    assert inventory["status"] == "unresolved"
    assert "tube_fitting|9" in inventory["missing_lists"]


def test_stale_cad_identity_is_recorded(tmp_path: Path) -> None:
    root = tmp_path / "root"
    hashes = write_synthetic_root(root, ("tube_fitting",))
    hashes["tube_fitting"]["sha256"] = "0" * 64
    output = tmp_path / "out"
    run_preflight(
        specification=SPEC,
        root=root,
        output_dir=output,
        scope="synthetic",
        evidence_kind="measured",
        cad_identities=hashes,
        camera_path=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
        cad_archive=tmp_path / "missing.zip",
    )
    source = json.loads((output / "source_identity.json").read_text())
    assert source["complete"] is False
    assert any("CAD" in issue or "archive" in issue or "geometry" in issue for issue in source["issues"])


def test_development_evidence_cannot_claim_real_transfer(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting", "zigzag"))
    with pytest.raises(ValueError, match="real transfer check"):
        validate_preflight_request(
            specification=SPEC,
            scope="development",
            evidence_kind="measured",
            root=root,
            output_dir=tmp_path / "out",
            claim_real_transfer=True,
        )
    with pytest.raises(ValueError, match="development scene folders"):
        validate_preflight_request(
            specification=SPEC,
            scope="transfer",
            evidence_kind="measured",
            root=root,
            output_dir=tmp_path / "out2",
        )


def test_synthetic_transfer_command_is_not_a_real_check(tmp_path: Path) -> None:
    root = tmp_path / "root"
    hashes = write_synthetic_root(root, TRANSFER_TARGETS)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(SPEC), encoding="utf-8")
    identities = tmp_path / "cad.json"
    identities.write_text(json.dumps({"members": hashes}), encoding="utf-8")
    output = tmp_path / "out"
    code = main(
        [
            "--specification",
            str(spec_path),
            "--root",
            str(root),
            "--output-dir",
            str(output),
            "--scope",
            "transfer",
            "--evidence",
            "synthetic",
            "--cad-identities",
            str(identities),
            "--camera",
            str(root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"),
        ]
    )
    assert code == 0
    report = json.loads((output / "preflight.json").read_text())
    assert report["real_transfer_check"] is False
    assert report["scope"] == "transfer"
    assert report["authorizes_outer_run"] is False
    expected = json.loads((output / "preflight.json").read_text())[
        "reserved_source_census_expectations"
    ]
    assert expected["listed_views"] == 3480
    code = main(
        [
            "--specification",
            str(spec_path),
            "--root",
            str(root),
            "--output-dir",
            str(tmp_path / "claimed"),
            "--scope",
            "transfer",
            "--evidence",
            "synthetic",
            "--claim-real-transfer",
        ]
    )
    assert code == 1


def test_ledger_comparison_ignores_outcome_columns(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    (ledger_dir / "views.csv").write_text(
        "view_key,category,scene,view,n_candidates,empty,always_forward_outcome_10pct\n"
        "tube_fitting|1|Ensenso|PPF|1,tube_fitting,1,1,1,False,correct_handoff\n",
        encoding="utf-8",
    )
    (ledger_dir / "candidates.csv").write_text(
        "view_key,candidate_key,candidate_index0,valid_transform,transform_reasons,rank,support\n"
        "tube_fitting|1|Ensenso|PPF|1,tube_fitting|1|Ensenso|PPF|1|0,0,True,,1,0.9\n",
        encoding="utf-8",
    )
    (ledger_dir / "exclusions.json").write_text(
        json.dumps({"views": []}), encoding="utf-8"
    )
    (ledger_dir / "references.csv").write_text("label_10pct\nTrue\n", encoding="utf-8")
    comparison = compare_development_ledger(
        {
            "views": [
                {
                    "view_key": "tube_fitting|1|Ensenso|PPF|1",
                    "status": "admitted",
                }
            ],
            "candidates": [
                {
                    "candidate_key": "tube_fitting|1|Ensenso|PPF|1|0",
                    "view_status": "admitted",
                }
            ],
        },
        ledger_dir,
    )
    assert comparison["matched"] is True
    assert "always_forward_outcome_10pct" not in comparison["identity_columns"]["views"]
    assert comparison["unread_outcome_files"] == ["references.csv"]


def test_preflight_does_not_import_outcome_pipelines() -> None:
    import pose_verification.protocol.preflight as preflight
    import pose_verification.cli.preflight_transfer as cli

    source = Path(preflight.__file__).read_text(encoding="utf-8") + Path(cli.__file__).read_text(
        encoding="utf-8"
    )
    for banned in (
        "summarize_development",
        "reconstruct_development",
        "evaluate_view_outcomes",
        "label_candidate",
        "run_development_spatial",
    ):
        assert banned not in source
