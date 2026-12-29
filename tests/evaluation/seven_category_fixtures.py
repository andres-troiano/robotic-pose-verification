"""Evidence and trees for seven-category tests. Everything here is generated."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, category_plan
from pose_verification.datasets.synthetic_scenes import (
    synthetic_census,
    synthetic_geometry_record,
    synthetic_input_receipt,
)
from pose_verification.evaluation.renderer_dispatch import (
    Rehearsal,
    RendererSelection,
    select_compiled_renderer,
)
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.protocol.specification import fingerprint, packaged_specification
from pose_verification.rendering import qualification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))

from evidence_fixtures import LOCK_SHA256, Case
from feature_fixtures import locked_identity_record

LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")
PLAN = category_plan(SYNTHETIC_TRANSFER)
PYTHON = RendererSelection(scope=SYNTHETIC_TRANSFER)
GEOMETRY = {
    "geometry": synthetic_geometry_record(fingerprint(packaged_specification())),
    "specification": packaged_specification(),
}


def identities(**_paths) -> dict[str, object]:
    """Stand in for the lock check, with the lock that the synthetic evidence names."""

    return {**locked_identity_record(), "lock_sha256": LOCK_SHA256}


def preparation(root: Path) -> PreparationEvidence:
    record, _lock = Case().build()
    return PreparationEvidence(
        compatibility=record,
        expected_compatibility=copy.deepcopy(record),
        inputs=synthetic_input_receipt(
            root,
            PLAN,
            specification_fingerprint=identities()["specification_fingerprint"],
            lock_sha256=LOCK_SHA256,
        ),
    )


def rehearsal(root: Path, selection: RendererSelection = PYTHON) -> Rehearsal:
    return Rehearsal(
        selection=selection, census=synthetic_census(PLAN), preparation=preparation(root)
    )


def native_skip_reason() -> str | None:
    if not LIBRARY:
        return "compiled rasterizer library is not configured"
    problems = [
        *qualification.build_problems(
            qualification.QUALIFICATION,
            library=Path(LIBRARY),
            build_record=Path(LIBRARY).with_name("compile.json"),
        ),
        *qualification.host_problems(qualification.QUALIFICATION),
    ]
    return "; ".join(problems) or None


NATIVE_SKIP = native_skip_reason()


def native_selection(scope: str, folder: Path) -> RendererSelection:
    """Select the qualified build for generated inputs, without an operator attestation."""

    local = folder / "local.json"
    record = qualification.expected_record(qualification.observe_host())
    local.write_text(json.dumps({**record, "operator_attestation": None}), encoding="utf-8")
    return select_compiled_renderer(
        scope=scope,
        library=Path(LIBRARY),
        build_record=Path(LIBRARY).with_name("compile.json"),
        local_record=local,
    )
