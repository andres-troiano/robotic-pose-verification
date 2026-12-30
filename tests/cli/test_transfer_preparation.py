"""The two transfer commands, on generated files with replaced trust anchors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import pose_verification
from pose_verification.cli import issued_evidence, prepare_transfer, reconstruct_features
from pose_verification.cli import verify_transfer_inputs
from pose_verification.cli.issued_evidence import IssuedEvidence
from pose_verification.datasets.category_plan import TRANSFER
from pose_verification.datasets.input_receipt import load_input_receipt
from pose_verification.evaluation import reserved_features
from pose_verification.evaluation.run_guard import IdentityError
from pose_verification.protocol import original_run_timing
from pose_verification.protocol.structural_evidence import RUN_MANIFEST, StoredRecord

from feature_fixtures import install_stand_in_build, install_stand_in_renderer, recorded_opens
from issued_lock_location import LOCKS
from seven_category_fixtures import identities, rehearsal
from verified_input_fixtures import (
    ANCHORS,
    FILES_NS,
    REFERENCE_NS,
    SPECIFICATION,
    certified_parts,
    disguise_as_extracted,
    extract_after_the_manifest,
    review_generated_run,
    set_time,
    trust_generated_parts,
    write_inputs,
)

WORKSPACE = Path(pose_verification.__file__).resolve().parents[2]
LOCK = LOCKS[0]
DESIGN = "internal/project_design.md"
DEPTH = "Gear/Scene_2/Ensenso/Depth/DEPTH_view_10.png"


@pytest.fixture
def root(tmp_path) -> Path:
    path = write_inputs(tmp_path / "root")
    disguise_as_extracted(path)
    return path


@pytest.fixture
def issued(monkeypatch) -> IssuedEvidence:
    """Stand in for the issued lock and stored evidence, which describe another tree."""

    parts = certified_parts()
    evidence = IssuedEvidence(
        specification=SPECIFICATION,
        identities=identities(),
        compatibility=parts.compatibility,
        expected_compatibility=json.loads(json.dumps(parts.compatibility)),
        geometry=parts.geometry,
    )
    for module in (verify_transfer_inputs, prepare_transfer):
        monkeypatch.setattr(module, "read_issued_evidence", lambda _args: evidence)
    monkeypatch.setattr(verify_transfer_inputs, "recorded_anchors", lambda *_arguments: ANCHORS)
    return evidence


def _issued_arguments(tmp_path: Path) -> list[str]:
    names = ("design", "protocol-dir", "preflight-dir", "preflight-run-manifest")
    names += ("original-geometry", "original-lock")
    paths = [item for name in names for item in (f"--{name}", str(tmp_path / "records" / name))]
    return ["--workspace", str(WORKSPACE), *paths]


def _verify(root: Path, output: Path) -> int:
    return verify_transfer_inputs.main(
        [*_issued_arguments(output.parent), "--root", str(root), "--output-dir", str(output)]
    )


def _prepare(root: Path, tmp_path: Path, build: dict[str, Path], command="features", *extra) -> int:
    return prepare_transfer.main(
        [
            command,
            *_issued_arguments(tmp_path),
            "--root", str(root),
            "--input-receipt", str(tmp_path / "receipt/input_receipt.json"),
            "--development-dir", str(tmp_path / "development"),
            "--library", str(build["library"]),
            "--build-record", str(build["build_record"]),
            "--local-record", str(build["local_record"]),
            "--output-dir", str(tmp_path / command),
            *extra,
        ]
    )


def test_verified_tree_gets_one_private_receipt(root, issued, tmp_path, capsys) -> None:
    assert _verify(root, tmp_path / "receipt") == 0
    report = json.loads(capsys.readouterr().out)
    receipt = load_input_receipt(Path(report["receipt"]))
    assert report["status"] == "verified" and report["receipt_sha256"] == receipt.sha256
    assert receipt.scope == TRANSFER and receipt.payload["authorizes_outer_run"] is False
    assert [path.name for path in (tmp_path / "receipt").iterdir()] == ["input_receipt.json"]
    # A second result never replaces the first.
    assert _verify(root, tmp_path / "receipt") == 1
    assert "must be new" in capsys.readouterr().err


@pytest.mark.parametrize("late", [False, True])
def test_failed_verification_reports_and_writes_nothing(root, issued, tmp_path, capsys, late) -> None:
    path = root / DEPTH
    if not late:
        payload = path.read_bytes()
        path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    set_time(path, REFERENCE_NS if late else FILES_NS)
    assert _verify(root, tmp_path / "receipt") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == ("timestamp_uncertain" if late else "content_mismatch")
    assert report["receipt"] is None and not (tmp_path / "receipt").exists()


def test_command_applies_the_first_read_limit(root, issued, tmp_path, capsys, monkeypatch) -> None:
    latest = extract_after_the_manifest(root)
    assert _verify(root, tmp_path / "receipt") == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "timestamp_uncertain" and failed["times"]["measurement_rule"] is None
    anchors = review_generated_run(monkeypatch, issued.compatibility, latest + 1)
    monkeypatch.setattr(verify_transfer_inputs, "recorded_anchors", lambda *_arguments: anchors)
    assert _verify(root, tmp_path / "receipt") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["times"]["n_files_not_older_than_run_manifest"] == len(failed["late_files"])
    receipt = load_input_receipt(Path(report["receipt"]))
    assert receipt.input_check["times"] == report["times"]


def test_copied_witness_stops_every_command_before_the_dataset(
    root, tmp_path, monkeypatch, capsys
) -> None:
    """The records are read for each command. Only their hash is made that of the real run."""

    monkeypatch.setattr(issued_evidence, "verify_locked_identities", lambda **_paths: identities())
    run = original_run_timing.REVIEWED_RUN
    later = {
        RUN_MANIFEST: StoredRecord(run.run_manifest_sha256, {}, run.run_manifest_modified_ns),
        run.witness: StoredRecord(run.witness_sha256, {}, run.witness_modified_ns + 1),
        run.duration_record: StoredRecord(
            run.duration_sha256, {"wall_time_s": float(run.duration_s)}, 1
        ),
    }
    monkeypatch.setattr(issued_evidence, "original_evidence", lambda _args: later)
    build = {name: tmp_path / name for name in ("library", "build_record", "local_record")}
    with recorded_opens() as opened:
        assert _verify(root, tmp_path / "receipt") == 1
        assert _prepare(root, tmp_path, build) == 1
    assert capsys.readouterr().err.count("frame_alignment.json time") == 2
    assert not [path for path in opened if str(root) in path]


def test_receipt_cannot_be_written_inside_the_dataset(root, issued, tmp_path, capsys) -> None:
    with recorded_opens() as opened:
        assert _verify(root, root / "receipt") == 1
    assert "outside the dataset" in capsys.readouterr().err
    assert not [path for path in opened if str(root) in path]


def test_current_tree_or_missing_lock_stops_before_the_dataset(root, tmp_path, capsys) -> None:
    """Nothing is replaced here, so the real identity check decides."""

    build = {name: tmp_path / name for name in ("library", "build_record", "local_record")}
    with recorded_opens() as opened:
        assert _verify(root, tmp_path / "receipt") == 1
        for command, extra in (
            ("features", ()), ("labels", ("--features-dir", str(tmp_path / "features"))),
        ):
            assert _prepare(root, tmp_path, build, command, *extra) == 1
    assert capsys.readouterr().err.count("stopped") == 3
    assert not [path for path in opened if str(root) in path]
    assert not (tmp_path / "receipt").exists() and not (tmp_path / "features").exists()


@pytest.mark.skipif(
    not (WORKSPACE / LOCK).is_file() or not (WORKSPACE / DESIGN).is_file(),
    reason="the unpublished lock and design are absent",
)
def test_first_issued_lock_does_not_start_the_commands_in_this_tree(root, tmp_path, capsys) -> None:
    """The first lock of this version describes a tree without these commands.

    It is refused while it is in force, because the sources differ, and after a replacement,
    because the issued record names another lock.
    """

    arguments = _issued_arguments(tmp_path)
    arguments[arguments.index("--design") + 1] = str(WORKSPACE / DESIGN)
    arguments[arguments.index("--protocol-dir") + 1] = str((WORKSPACE / LOCK).parent)
    with recorded_opens() as opened:
        assert verify_transfer_inputs.main(
            [*arguments, "--root", str(root), "--output-dir", str(tmp_path / "receipt")]
        ) == 1
    refusals = ("locked source hash conflict", "lock SHA-256 does not match the issued identity")
    error = capsys.readouterr().err
    assert any(text in error for text in refusals), error
    assert not [path for path in opened if str(root) in path]
    assert not (tmp_path / "receipt").exists()


def test_lock_conflict_is_reported_before_any_evidence_is_read(root, tmp_path, monkeypatch, capsys) -> None:
    def conflict(**_paths):
        raise IdentityError("hash conflict for a locked source")

    monkeypatch.setattr(issued_evidence, "verify_locked_identities", conflict)
    with recorded_opens() as opened:
        assert _verify(root, tmp_path / "receipt") == 1
    assert "hash conflict" in capsys.readouterr().err
    assert not [path for path in opened if str(root) in path or "records" in path]


def test_prepare_command_passes_verified_evidence_on(
    root, issued, tmp_path, monkeypatch, capsys
) -> None:
    folder = tmp_path / "build"
    folder.mkdir()
    build = install_stand_in_build(folder, monkeypatch, attested_by="generated test")
    install_stand_in_renderer(monkeypatch)
    trust_generated_parts(monkeypatch)
    assert _verify(root, tmp_path / "receipt") == 0
    capsys.readouterr()
    # Without a development run the command stops after its evidence was accepted.
    assert _prepare(root, tmp_path, build) == 1
    assert "missing artifact: run_manifest.json" in capsys.readouterr().err
    assert not (tmp_path / "features").exists()
    seen = {}
    monkeypatch.setattr(
        prepare_transfer, "prepare_reserved_features", lambda **options: seen.update(options) or {}
    )
    assert _prepare(root, tmp_path, build, "features", "--resume", "--workers", "2") == 0
    assert seen["scope"] == TRANSFER and seen["selection"].attested and seen["resume"] is True
    assert seen["expected_counts"] == reserved_features.specification_counts(SPECIFICATION)
    assert {item["views"] for item in seen["expected_counts"].values()} == {696}


def test_unattested_host_is_refused_before_the_receipt(root, issued, tmp_path, monkeypatch, capsys) -> None:
    folder = tmp_path / "build"
    folder.mkdir()
    build = install_stand_in_build(folder, monkeypatch)
    with recorded_opens() as opened:
        assert _prepare(root, tmp_path, build) == 1
    assert "attest" in capsys.readouterr().err
    assert not [path for path in opened if str(root) in path or "receipt" in path]


def test_other_commands_cannot_reach_transfer(root, tmp_path, capsys) -> None:
    base = ["--root", str(root), "--output-dir", str(tmp_path / "run"), "--skip-candidate"]
    base += ["--specification", "unused", "--lock", "unused", "--scope", TRANSFER]
    with recorded_opens() as opened:
        for supplied in (None, rehearsal(write_inputs(tmp_path / "generated"))):
            assert reconstruct_features.main(base, rehearsal=supplied) == 1
    assert capsys.readouterr().err.count("transfer scope is rejected before scene access") == 2
    assert not [path for path in opened if str(root) in path] and not (tmp_path / "run").exists()
