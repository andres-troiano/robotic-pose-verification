"""The gate and run commands, on generated files with replaced trust anchors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import pose_verification
from pose_verification.cli import run_transfer as command
from pose_verification.cli.issued_evidence import IssuedEvidence
from pose_verification.evaluation import transfer_run

from feature_fixtures import recorded_opens
from transfer_run_fixtures import TransferCase, build_transfer_case, stand_in_pair

WORKSPACE = Path(pose_verification.__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def case(tmp_path_factory) -> TransferCase:
    with pytest.MonkeyPatch.context() as patch:
        yield build_transfer_case(tmp_path_factory.mktemp("command").resolve(), patch)


@pytest.fixture
def issued(case, monkeypatch) -> None:
    """Stand in for the issued lock and stored evidence. Networks are untrained here."""

    evidence = case.common["evidence"]
    record = IssuedEvidence(
        specification=case.common["specification"],
        identities=case.common["identities"],
        compatibility=evidence.compatibility,
        expected_compatibility=evidence.expected_compatibility,
        geometry=evidence.geometry,
    )
    monkeypatch.setattr(command, "read_issued_evidence", lambda _args: record)
    monkeypatch.setattr(transfer_run, "fit_fold_spatial_pair", stand_in_pair)


def _call(case: TransferCase, name: str, output: Path, *extra: str) -> int:
    records = ("design", "protocol-dir", "preflight-dir", "preflight-run-manifest")
    records += ("original-geometry", "original-lock")
    paths = [part for item in records for part in (f"--{item}", str(case.folder / "records" / item))]
    return command.main(
        [
            name,
            "--workspace", str(WORKSPACE),
            *paths,
            "--root", str(case.common["root"]),
            "--input-receipt", str(case.folder / "receipt/input_receipt.json"),
            "--development-dir", str(case.development),
            "--features-dir", str(case.features),
            "--library", str(case.folder / "build/library.bin"),
            "--build-record", str(case.folder / "build/build.json"),
            "--local-record", str(case.folder / "build/local.json"),
            "--output-dir", str(output),
            *extra,
        ]
    )


def test_gates_then_a_resumed_run_reach_the_seal(case, issued, tmp_path, capsys) -> None:
    gates, run = tmp_path / "gates", tmp_path / "run"
    with recorded_opens() as opened:
        assert _call(case, "gates", gates) == 0
    assert not [path for path in opened if str(case.labels) in path]
    assert len(list(gates.iterdir())) == 2
    inputs = ("--labels-dir", str(case.labels), "--gates-dir", str(gates))
    capsys.readouterr()
    assert _call(case, "run", run, *inputs, "--max-new-pairs", "1") == 0
    assert '"status": "partial"' in capsys.readouterr().out
    assert _call(case, "run", run, *inputs) == 1
    assert "refusing to reuse" in capsys.readouterr().err
    assert _call(case, "run", run, *inputs, "--resume") == 0
    assert '"status": "complete"' in capsys.readouterr().out
    assert json.loads((run / "SEALED.json").read_text())["n_paired_fits"] == 15


def test_run_without_gate_records_opens_no_label(case, issued, tmp_path, capsys) -> None:
    (tmp_path / "gates").mkdir()
    inputs = ("--labels-dir", str(case.labels), "--gates-dir", str(tmp_path / "gates"))
    with recorded_opens() as opened:
        assert _call(case, "run", tmp_path / "run", *inputs) == 1
    assert "transfer stopped" in capsys.readouterr().err
    assert not [path for path in opened if str(case.labels) in path]
    assert not (tmp_path / "run").exists()


def test_invented_gate_records_do_not_start_a_run(case, issued, tmp_path, capsys) -> None:
    """The command has no option for expected gates. It derives them from the outputs."""

    assert _call(case, "gates", tmp_path / "gates") == 0
    for path in (tmp_path / "gates").iterdir():
        record = json.loads(path.read_text(encoding="utf-8"))
        record["reserved"] = {"run_dir": "invented"}
        path.write_text(json.dumps(record), encoding="utf-8")
    inputs = ("--labels-dir", str(case.labels), "--gates-dir", str(tmp_path / "gates"))
    capsys.readouterr()
    with recorded_opens() as opened:
        assert _call(case, "run", tmp_path / "run", *inputs) == 1
    assert "not supported by the prepared" in capsys.readouterr().err
    assert not [path for path in opened if str(case.labels) in path]
    with pytest.raises(SystemExit):
        _call(case, "run", tmp_path / "run", *inputs, "--expected-gates", str(tmp_path / "gates"))
    assert not (tmp_path / "run").exists()


def test_gate_records_stay_outside_the_inputs(case, issued, capsys) -> None:
    assert _call(case, "gates", case.features / "gates") == 1
    assert "outside the input directories" in capsys.readouterr().err
    assert not (case.features / "gates").exists()


def test_interrupt_is_not_reported_as_success(case, issued, tmp_path, capsys, monkeypatch) -> None:
    def stopped(**_options):
        raise KeyboardInterrupt

    monkeypatch.setattr(command, "derive_prepared_transfer", stopped)
    assert _call(case, "gates", tmp_path / "gates") == 130
    assert "interrupted" in capsys.readouterr().err


def test_current_tree_or_missing_lock_stops_before_every_input(case, tmp_path, capsys) -> None:
    """The issued evidence is not replaced here, so the real identity check decides."""

    inputs = ("--labels-dir", str(case.labels), "--gates-dir", str(tmp_path / "gates"))
    with recorded_opens() as opened:
        assert _call(case, "gates", tmp_path / "new") == 1
        assert _call(case, "run", tmp_path / "new", *inputs) == 1
    assert capsys.readouterr().err.count("transfer stopped") == 2
    used = (case.common["root"], case.features, case.development, case.labels, tmp_path)
    assert not [path for path in opened if any(str(folder) in path for folder in used)]
    assert not (tmp_path / "new").exists()
