"""Compare prepared ledgers with the proposal lists and cameras they were made from.

Later outputs can agree with each other and still lack a proposal or a view. Only the
verified source files show that. They are read again here, one view at a time. No image,
mesh, annotation or label is opened, and an excluded view never adds a proposal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import CategoryPlan
from pose_verification.datasets.inference_view import inference_paths
from pose_verification.datasets.robi_inventory import ViewSpec
from pose_verification.datasets.robi_scene import (
    LoadedPose,
    load_camera_pose_only,
    load_pose_table,
)
from pose_verification.evaluation.prepared_ledger import PreparedLedger
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    check_camera_transform,
    check_ppf_transform,
)
from pose_verification.preprocessing.storage import IntegrityError
from pose_verification.protocol.input_verification import VerifiedInputs


def listed_counts(views: Sequence[ViewSpec], sizes: Sequence[int]) -> dict[str, int]:
    """Count one category from the number of proposals listed for each of its views."""

    return {
        "scenes": len({view.scene for view in views}),
        "views": len(views),
        "proposals": sum(sizes),
        "empty_lists": list(sizes).count(0),
    }


def read_listed_proposals(
    root: Path, view: ViewSpec, *, plan: CategoryPlan, inputs: VerifiedInputs
) -> list[LoadedPose]:
    """Read one verified proposal list with the validity rule of the feature step."""

    path = _verified(root, view, "predictions", plan, inputs)
    return load_pose_table(
        path, checker=lambda matrix: check_ppf_transform(matrix, PPF_POLICY_ORIENTED)
    )


def require_source_inventory(
    root: Path,
    plan: CategoryPlan,
    ledgers: Sequence[PreparedLedger],
    inputs: VerifiedInputs,
) -> dict[str, dict[str, int]]:
    """Require every listed view and proposal to be accounted for, then count the sources.

    An admitted view must hold exactly its listed proposals, in order and with the same
    validity. A view may be excluded only if its own camera pose is refused. The returned
    counts include excluded views, as the recorded inventory does.
    """

    listed = inputs.receipt.inventory(plan.categories)
    admitted = {view.view_key for ledger in ledgers for view in ledger.views}
    excluded = {key for ledger in ledgers for key in ledger.excluded}
    if admitted & excluded or admitted | excluded != {view.view_key for view in listed}:
        raise IntegrityError("prepared ledgers do not cover the verified inventory once")
    rows: dict[str, list[Mapping[str, str]]] = {key: [] for key in admitted}
    for ledger in ledgers:
        for row in ledger.rows:
            rows[row["view_key"]].append(row)
    sizes: dict[str, int] = {}
    for view in listed:
        key = view.view_key
        camera = load_camera_pose_only(_verified(root, view, "depth_meta", plan, inputs))
        if check_camera_transform(camera, CAMERA_POLICY_GRAM).valid != (key in admitted):
            raise IntegrityError(f"the camera does not justify how {key} was treated")
        proposals = read_listed_proposals(root, view, plan=plan, inputs=inputs)
        sizes[key] = len(proposals)
        if key in admitted and [_stored(row) for row in rows[key]] != [
            _expected(item) for item in proposals
        ]:
            raise IntegrityError(f"prepared ledger holds other proposals than its source: {key}")
    counts = {}
    for category in plan.categories:
        views = [view for view in listed if view.category == category]
        counts[category] = listed_counts(views, [sizes[view.view_key] for view in views])
    return counts


def _verified(
    root: Path, view: ViewSpec, name: str, plan: CategoryPlan, inputs: VerifiedInputs
) -> Path:
    """Return one input path after its metadata and bytes matched the receipt."""

    path = inference_paths(root, view, plan=plan)[name]
    inputs.authorize(root, [path])
    inputs.check(root, {name: path}, {name: sha256_file(path)})
    return path


def _stored(row: Mapping[str, str]) -> tuple[str, ...]:
    names = ("candidate_index0", "valid_transform", "transform_reasons", "unit_determinant_flag")
    return tuple(row[name] for name in names)


def _expected(item: LoadedPose) -> tuple[str, ...]:
    check = item.check
    return (
        str(item.index0),
        str(bool(check.valid)),
        ",".join(check.reasons),
        str(bool(check.unit_determinant_flag)),
    )
