"""The limit of the reviewed run comes from its stored times. No scene or archive is involved."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pose_verification.protocol.original_run_timing import (
    REVIEWED_RUN,
    TIMER_STEP_NS,
    earliest_start_ns,
    elapsed_ns,
    measurement_limit,
    timing_problems,
)
from pose_verification.protocol.specification import TRANSFER_TARGETS
from pose_verification.protocol.structural_evidence import RUN_MANIFEST, StoredRecord

from evidence_fixtures import Case


def _origin(**changes) -> dict:
    return {
        "run_manifest_sha256": REVIEWED_RUN.run_manifest_sha256,
        "run_manifest_modified_ns": REVIEWED_RUN.run_manifest_modified_ns,
        "evidence_sha256": {
            REVIEWED_RUN.witness: REVIEWED_RUN.witness_sha256,
            REVIEWED_RUN.duration_record: REVIEWED_RUN.duration_sha256,
        },
        **changes,
    }


def _evidence() -> dict[str, StoredRecord]:
    run = REVIEWED_RUN
    return {
        RUN_MANIFEST: StoredRecord(run.run_manifest_sha256, {}, run.run_manifest_modified_ns),
        run.witness: StoredRecord(run.witness_sha256, {}, run.witness_modified_ns),
        run.duration_record: StoredRecord(
            run.duration_sha256, {"wall_time_s": float(run.duration_s)}, 1
        ),
    }


def test_limit_is_the_witness_minus_the_whole_duration() -> None:
    limit = measurement_limit(_origin())
    assert limit["before_ns"] == 1798500492820703775 == earliest_start_ns(REVIEWED_RUN)
    assert limit["elapsed_ns"] == 6793761054208 + TIMER_STEP_NS
    assert limit["categories"] == list(TRANSFER_TARGETS)
    assert limit["timing"]["witness_sha256"] == REVIEWED_RUN.witness_sha256
    # The creation of the output directory precedes the first read and follows the limit.
    assert REVIEWED_RUN.output_created_ns - limit["before_ns"] == 4862952877


@pytest.mark.parametrize(
    "stored, whole_ns",
    [("1.5", 1_500_000_000), ("1.0000000001", 1_000_000_001), ("0.9999999999", 1_000_000_000)],
)
def test_duration_is_rounded_up(stored, whole_ns) -> None:
    assert elapsed_ns(stored) == whole_ns + TIMER_STEP_NS


@pytest.mark.parametrize("stored", ["0", "-1", "nan", "inf"])
def test_impossible_duration_is_refused(stored) -> None:
    with pytest.raises(ValueError):
        elapsed_ns(stored)


def test_late_duration_record_cannot_move_the_limit() -> None:
    """Subtracting from the time of a delayed duration record would accept a later edit."""

    start = REVIEWED_RUN.output_created_ns
    edited_during_the_run = start + 60 * 10**9
    delayed_record_ns = start + elapsed_ns(REVIEWED_RUN.duration_s) + 120 * 10**9
    assert edited_during_the_run < delayed_record_ns - elapsed_ns(REVIEWED_RUN.duration_s)
    assert edited_during_the_run > earliest_start_ns(REVIEWED_RUN)


@pytest.mark.parametrize(
    "changes",
    [
        # Sleep that the timer omitted would put the limit after the directory was created.
        {"witness_modified_ns": REVIEWED_RUN.witness_modified_ns + 10 * 10**9},
        {"duration_s": "1.0"},
        {"duration_s": "20000"},
        {"output_created_ns": REVIEWED_RUN.witness_modified_ns},
    ],
)
def test_inconsistent_times_support_no_limit(changes) -> None:
    with pytest.raises(ValueError, match="do not support a limit"):
        earliest_start_ns(replace(REVIEWED_RUN, **changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"run_manifest_sha256": "0" * 64},
        {"run_manifest_modified_ns": REVIEWED_RUN.run_manifest_modified_ns + 1},
        {"evidence_sha256": {}},
        {"evidence_sha256": {**_origin()["evidence_sha256"], REVIEWED_RUN.witness: "0" * 64}},
        {"evidence_sha256": {**_origin()["evidence_sha256"], REVIEWED_RUN.duration_record: "0"}},
    ],
)
def test_other_evidence_keeps_the_manifest_rule(changes) -> None:
    assert measurement_limit(_origin(**changes)) is None
    assert measurement_limit(Case().build()[0]["origin"]) is None


def _record(name: str, **changes):
    return lambda evidence: evidence.update({name: replace(evidence[name], **changes)})


@pytest.mark.parametrize(
    "change, message",
    [
        (_record(RUN_MANIFEST, modified_ns=1), "run manifest time"),
        (_record(REVIEWED_RUN.witness, sha256="0" * 64), "frame_alignment.json content"),
        (
            _record(REVIEWED_RUN.witness, modified_ns=REVIEWED_RUN.witness_modified_ns + 1),
            "frame_alignment.json time",
        ),
        (_record(REVIEWED_RUN.witness, sha256=None, payload=None, modified_ns=None), "content"),
        (_record(REVIEWED_RUN.duration_record, sha256="0" * 64), "resources.json content"),
        (_record(REVIEWED_RUN.duration_record, payload=None), "resources.json duration"),
        (_record(REVIEWED_RUN.duration_record, payload={"wall_time_s": 1.0}), "resources.json duration"),
    ],
)
def test_altered_copied_or_missing_records_are_named(change, message) -> None:
    evidence = _evidence()
    assert timing_problems(evidence) == []
    change(evidence)
    assert any(message in item for item in timing_problems(evidence))


def test_evidence_of_another_run_is_left_to_its_own_check() -> None:
    assert timing_problems(Case().evidence()) == []
