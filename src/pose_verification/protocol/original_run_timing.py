"""Bound when the original structural run could first read the reserved files.

The run manifest was written before the reserved files were extracted, as a commitment.
Its time therefore says nothing about whether those files changed after they were read.
This module holds the reviewed times of that one run and derives an earlier limit than its
first read. The correction was made after a verification had failed on timestamps alone,
with equal contents and before any outer fit. It applies to no other run.

The run started a timer, created its output directory, read the extracted files, wrote the
witness, stopped the timer and stored the duration. The witness time minus the full
duration therefore precedes the start, provided the timer omitted no time. That timer
stops while the machine sleeps, so the creation time of the output directory, which the
run made before its first read, must confirm the limit independently.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import ROUND_CEILING, Decimal

from pose_verification.protocol.specification import TRANSFER_TARGETS
from pose_verification.protocol.structural_evidence import RUN_MANIFEST, StoredRecord

# One step of the timer is 41.7 ns, and both of its readings are rounded down.
TIMER_STEP_NS = 42
BASIS = (
    "post-freeze correction: reserved files must precede the first read of the original run, "
    "not its earlier commitment; the limit is the witness time minus the whole run duration"
)


@dataclass(frozen=True)
class RunTiming:
    """Reviewed identities and times of one stored run. ``duration_s`` is its exact text."""

    run_manifest_sha256: str
    run_manifest_modified_ns: int
    output_created_ns: int
    witness: str
    witness_sha256: str
    witness_modified_ns: int
    duration_record: str
    duration_sha256: str
    duration_s: str


REVIEWED_RUN = RunTiming(
    run_manifest_sha256="a5cb5c3655f57ce288950612086790d4721085f8cdb31ad7b434337f86d8760f",
    run_manifest_modified_ns=1798495819207698047,
    output_created_ns=1798500497683656652,
    witness="frame_alignment.json",
    witness_sha256="651e288b35ce808fc672d2c3faee25b30a021e44d195cceffa2b4488c29b3d0c",
    witness_modified_ns=1798507286581758025,
    duration_record="resources.json",
    duration_sha256="68cf0d7c3b8fafb6594af399236352d85556cdead1c4781fad22acdf85701a3b",
    duration_s="6793.761054208",
)


def elapsed_ns(duration_s: str) -> int:
    """Round a stored duration up to nanoseconds and add one step of the timer."""

    exact = Decimal(duration_s) * 10**9
    if not exact.is_finite() or exact <= 0:
        raise ValueError(f"not a run duration: {duration_s}")
    return int(exact.to_integral_value(ROUND_CEILING)) + TIMER_STEP_NS


def earliest_start_ns(timing: RunTiming) -> int:
    """Subtract the whole duration from the witness time and check the order of events."""

    limit = timing.witness_modified_ns - elapsed_ns(timing.duration_s)
    if not (
        timing.run_manifest_modified_ns < limit < timing.output_created_ns
        and timing.output_created_ns < timing.witness_modified_ns
    ):
        raise ValueError("the recorded times of the original run do not support a limit")
    return limit


def measurement_limit(origin: Mapping[str, object]) -> dict[str, object] | None:
    """Return the limit for the reserved files, or ``None`` for any other evidence.

    ``origin`` belongs to a compatibility record. Without a limit the time of the run
    manifest applies to every file, which is the stricter rule.
    """

    timing, evidence = REVIEWED_RUN, origin.get("evidence_sha256") or {}
    if (
        origin.get("run_manifest_sha256") != timing.run_manifest_sha256
        or origin.get("run_manifest_modified_ns") != timing.run_manifest_modified_ns
        or evidence.get(timing.witness) != timing.witness_sha256
        or evidence.get(timing.duration_record) != timing.duration_sha256
    ):
        return None
    return {
        "categories": list(TRANSFER_TARGETS),
        "before_ns": earliest_start_ns(timing),
        "elapsed_ns": elapsed_ns(timing.duration_s),
        "timing": asdict(timing),
        "basis": BASIS,
    }


def timing_problems(evidence: Mapping[str, StoredRecord]) -> list[str]:
    """Compare the stored records of the reviewed run with the reviewed identities and times.

    A copy of the witness with a later time is refused, although its content is equal.
    """

    timing = REVIEWED_RUN
    if evidence[RUN_MANIFEST].sha256 != timing.run_manifest_sha256:
        return []  # Another run has no limit here, and its identity is judged elsewhere.
    witness, duration = evidence[timing.witness], evidence[timing.duration_record]
    expected = (
        ("run manifest time", evidence[RUN_MANIFEST].modified_ns, timing.run_manifest_modified_ns),
        (f"{timing.witness} content", witness.sha256, timing.witness_sha256),
        (f"{timing.witness} time", witness.modified_ns, timing.witness_modified_ns),
        (f"{timing.duration_record} content", duration.sha256, timing.duration_sha256),
        (
            f"{timing.duration_record} duration",
            repr((duration.payload or {}).get("wall_time_s")),
            timing.duration_s,
        ),
    )
    return [
        f"original run timing differs from the reviewed one: {label}"
        for label, found, want in expected
        if found != want
    ]
