"""The first-read limit from receipt to gates, launch and resume, on generated files.

The reserved files are newer than the generated run manifest. The time rule is the
production one in every step. The network pair is an untrained stand-in.
"""

from __future__ import annotations

from dataclasses import replace
import json

import pytest

from pose_verification.datasets.input_receipt import load_input_receipt
from pose_verification.evaluation import transfer_run
from pose_verification.preprocessing.storage import fingerprint
from pose_verification.protocol import original_run_timing
from pose_verification.protocol.launch import LaunchBlocked

from transfer_run_fixtures import TransferCase, build_transfer_case, stand_in_pair
from verified_input_fixtures import reserved_files

REAL_RUN = original_run_timing.REVIEWED_RUN


@pytest.fixture(scope="module")
def late_case(tmp_path_factory) -> TransferCase:
    with pytest.MonkeyPatch.context() as patch:
        yield build_transfer_case(
            tmp_path_factory.mktemp("late").resolve(), patch, extracted_late=True
        )


@pytest.fixture
def jobs(monkeypatch) -> list[int]:
    seeds = []

    def fit(specification, training, seed, *tensors):
        seeds.append(seed)
        return stand_in_pair(specification, training, seed, *tensors)

    monkeypatch.setattr(transfer_run, "fit_fold_spatial_pair", fit)
    return seeds


def _earlier_limit():
    run = original_run_timing.REVIEWED_RUN
    return replace(run, witness_modified_ns=run.witness_modified_ns - 1)


def _with_receipt_limit(case: TransferCase, folder, before_ns: int):
    """Substitute the limit in a receipt and seal it again, as a careful forger would."""

    evidence = case.common["evidence"]
    payload = json.loads(json.dumps(evidence.inputs.payload))
    payload["anchors"]["measurement"]["before_ns"] = before_ns
    payload["input_check"]["times"]["measurement_rule"]["before_ns"] = before_ns
    body = {name: value for name, value in payload.items() if name != "receipt_sha256"}
    path = folder / "input_receipt.json"
    path.write_text(json.dumps({**body, "receipt_sha256": fingerprint(body)}), encoding="utf-8")
    return replace(evidence, inputs=load_input_receipt(path))


def test_late_reserved_files_reach_a_sealed_run(late_case, jobs, tmp_path) -> None:
    times = late_case.common["evidence"].inputs.input_check["times"]
    n_reserved = len(reserved_files(late_case.common["root"]))
    assert times["measurement_rule"]["n_files"] == n_reserved > 0
    # Acceptance does not hide that the manifest rule refuses these files.
    assert times["n_files_not_older_than_run_manifest"] == n_reserved
    gates = late_case.derive().gates
    run = tmp_path / "run"
    assert late_case.run(run, gates, max_new_pairs=1)["status"] == "partial"
    assert late_case.run(run, gates, resume=True)["status"] == "complete"
    assert len(jobs) == 15 and (run / "SEALED.json").is_file()


@pytest.mark.parametrize("rule", ["earlier limit", "manifest for every file", "limit in the receipt"])
def test_stale_or_substituted_limit_stops_gates_launch_and_resume(
    late_case, jobs, tmp_path, monkeypatch, rule
) -> None:
    gates, run = late_case.derive().gates, tmp_path / "run"
    assert late_case.run(run, gates, max_new_pairs=1)["status"] == "partial"
    changes = {}
    if rule == "limit in the receipt":
        changes["evidence"] = _with_receipt_limit(late_case, tmp_path, 2**62)
    else:
        # The real reviewed run does not cover generated evidence, so the manifest rule applies.
        other = _earlier_limit() if rule == "earlier limit" else REAL_RUN
        monkeypatch.setattr(original_run_timing, "REVIEWED_RUN", other)
    message = "input receipt used other identities"
    with pytest.raises(LaunchBlocked, match=message):
        late_case.derive(**changes)
    with pytest.raises(LaunchBlocked, match=message):
        late_case.run(tmp_path / "new", gates, **changes)
    with pytest.raises(LaunchBlocked, match=message):
        late_case.run(run, gates, resume=True, **changes)
    assert len(jobs) == 1 and not (tmp_path / "new").exists()
