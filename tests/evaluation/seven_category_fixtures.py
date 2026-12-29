"""Evidence and trees for seven-category tests. Everything here is generated."""

from __future__ import annotations

import copy
from pathlib import Path
import sys

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, category_plan
from pose_verification.datasets.synthetic_scenes import (
    synthetic_census,
    synthetic_geometry_record,
    synthetic_input_receipt,
)
from pose_verification.evaluation.renderer_dispatch import Rehearsal, RendererSelection
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.protocol.specification import fingerprint, packaged_specification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))

from evidence_fixtures import LOCK_SHA256, Case
from feature_fixtures import locked_identity_record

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
