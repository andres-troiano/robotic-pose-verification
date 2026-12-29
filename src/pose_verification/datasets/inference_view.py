"""Inference-time ROBI inputs without annotations, visibility or labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pose_verification.datasets.category_plan import (
    DEVELOPMENT_CATEGORIES,
    DEVELOPMENT_PLAN,
    RESERVED_CATEGORIES,
    TRANSFER,
    CategoryPlan,
    ScopeError,
    category_plan,
)
from pose_verification.datasets.fixture_root import INVENTORY_FILE, authorize_fixture_root
from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    ViewPaths,
    ViewSpec,
    listed_development_inventory,
    parse_listed_view_ids,
)
from pose_verification.datasets.robi_layout import layout_view_paths, listed_layout_inventory
from pose_verification.datasets.robi_scene import (
    LoadedPose,
    load_camera_pose_only,
    load_pose_table,
    pose_names_follow_numeric_order,
)
from pose_verification.geometry.camera import CameraIntrinsics, DepthMap, load_camera_yaml, load_depth_png
from pose_verification.geometry.mesh import TriangleMesh, load_stl_mm
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    TransformCheck,
    check_camera_transform,
    check_ppf_transform,
)

ALLOWED_SCOPES = ("development", "synthetic")
INFERENCE_INPUT_NAMES = (
    "cad",
    "depth",
    "depth_meta",
    "camera",
    "predictions",
    "view_list",
)
FORBIDDEN_FEATURE_INPUTS = ("annotations", "visibility", "labels", "references")


def require_development_scope(scope: str) -> str:
    """Accept only explicit development or synthetic scope."""

    if scope == "transfer":
        raise ScopeError("transfer scope is rejected before scene access")
    if scope not in ALLOWED_SCOPES:
        raise ScopeError(f"unsupported reconstruction scope: {scope}")
    return scope


def require_development_category(category: str) -> str:
    if category in RESERVED_CATEGORIES:
        raise ScopeError(f"reserved category is outside this reconstruction: {category}")
    if category not in DEVELOPMENT_CATEGORIES:
        raise ScopeError(f"unsupported development category: {category}")
    return category


def listed_feature_inventory(root: Path, *, scope: str) -> list[ViewSpec]:
    """Enumerate the listed views of a scope after checking the scope.

    Transfer views come from the verified input receipt and never from this function.
    """

    if scope == TRANSFER:
        raise ScopeError("transfer scope is rejected before scene access")
    plan = category_plan(scope)
    if plan.reserved:
        # The root is authorized before its inventory, and the lists before they are opened.
        declared = listed_synthetic_inventory(root, plan=plan)
        lists = {layout_view_paths(Path(root), view).view_list for view in declared}
        authorize_fixture_root(root, plan, sorted(lists))
        inventory = listed_layout_inventory(root, plan.categories)
        if inventory != declared:
            raise ScopeError("scene lists differ from the declared synthetic inventory")
        return inventory
    if scope == "synthetic":
        # A scope name or an inventory file alone never opens a directory.
        authorize_fixture_root(root, plan, [Path(root) / INVENTORY_FILE])
        inventory = listed_synthetic_inventory(root)
        planned = [layout_view_paths(Path(root), view) for view in inventory]
        files = [path for paths in planned for path in feature_input_record(paths).values()]
        authorize_fixture_root(root, plan, [*files, *(paths.annotations for paths in planned)])
        return inventory
    inventory = listed_development_inventory(root)
    for view in inventory:
        require_development_category(view.category)
    return inventory


def listed_synthetic_inventory(
    root: Path, *, plan: CategoryPlan = DEVELOPMENT_PLAN
) -> list[ViewSpec]:
    """Load an explicit synthetic inventory used only by offline fixtures."""

    import json

    path = Path(root) / INVENTORY_FILE
    if plan.reserved:
        authorize_fixture_root(root, plan, [path])
    if not path.is_file():
        raise ScopeError(f"synthetic inventory is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = payload.get("ordered_view_keys")
    if not isinstance(keys, list) or not keys:
        raise ScopeError("synthetic inventory must list ordered_view_keys")
    inventory = [plan.parse_view_key(str(key)) for key in keys]
    if len({view.view_key for view in inventory}) != len(inventory):
        raise ScopeError("synthetic inventory contains duplicate view keys")
    return inventory


def inference_paths(
    root: Path, view: ViewSpec, *, plan: CategoryPlan = DEVELOPMENT_PLAN
) -> dict[str, Path]:
    plan.require_category(view.category)
    paths = layout_view_paths(root, view)
    return {name: getattr(paths, name) for name in INFERENCE_INPUT_NAMES}


def annotation_path(root: Path, view: ViewSpec) -> Path:
    """Return the annotation path for the separate label step."""

    require_development_category(view.category)
    return layout_view_paths(root, view).annotations


@dataclass(frozen=True)
class InferenceView:
    category: str
    scene: int
    sensor: str
    generator: str
    view: int
    camera_pose_world: np.ndarray
    camera_check: TransformCheck
    depth: DepthMap
    intrinsics: CameraIntrinsics
    mesh: TriangleMesh
    predictions_world: list[LoadedPose]
    view_listed: bool
    ppf_policy: str
    camera_policy: str

    @property
    def view_key(self) -> str:
        return "|".join(
            (
                self.category,
                str(self.scene),
                self.sensor,
                self.generator,
                str(self.view),
            )
        )


def load_inference_view(
    *,
    cad_path: Path,
    depth_path: Path,
    depth_meta_path: Path,
    camera_path: Path,
    prediction_path: Path,
    view_list_path: Path,
    category: str,
    scene: int,
    sensor: str,
    generator: str,
    view: int,
    mesh: TriangleMesh | None = None,
    intrinsics: CameraIntrinsics | None = None,
    view_listed: bool | None = None,
    ppf_policy: str = PPF_POLICY_ORIENTED,
    camera_policy: str = CAMERA_POLICY_GRAM,
) -> InferenceView:
    """Load CAD, depth, camera pose and predictions. Do not open annotations.

    The caller names every file, so only development categories are accepted.
    """

    require_development_category(category)
    return _read_inference_view(
        cad_path=cad_path,
        depth_path=depth_path,
        depth_meta_path=depth_meta_path,
        camera_path=camera_path,
        prediction_path=prediction_path,
        view_list_path=view_list_path,
        category=category,
        scene=scene,
        sensor=sensor,
        generator=generator,
        view=view,
        mesh=mesh,
        intrinsics=intrinsics,
        view_listed=view_listed,
        ppf_policy=ppf_policy,
        camera_policy=camera_policy,
    )


def _read_inference_view(
    *,
    cad_path: Path,
    depth_path: Path,
    depth_meta_path: Path,
    camera_path: Path,
    prediction_path: Path,
    view_list_path: Path,
    category: str,
    scene: int,
    sensor: str,
    generator: str,
    view: int,
    mesh: TriangleMesh | None,
    intrinsics: CameraIntrinsics | None,
    view_listed: bool | None,
    ppf_policy: str = PPF_POLICY_ORIENTED,
    camera_policy: str = CAMERA_POLICY_GRAM,
) -> InferenceView:
    loaded_intrinsics = load_camera_yaml(camera_path) if intrinsics is None else intrinsics
    if loaded_intrinsics.depth_unit_mm <= 0.0:
        raise ValueError(f"nonpositive depth unit in {camera_path}")
    camera_pose = load_camera_pose_only(depth_meta_path)
    listed = True if view_listed is None else view_listed
    if view_listed is None:
        listed = f"view_{view}" in {
            line.strip()
            for line in view_list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    depth = load_depth_png(depth_path, loaded_intrinsics)
    if not np.isfinite(depth.depth_mm).all():
        raise ValueError(f"nonfinite depth values in {depth_path}")
    loaded_mesh = load_stl_mm(cad_path) if mesh is None else mesh
    predictions = load_pose_table(
        prediction_path,
        checker=lambda matrix: check_ppf_transform(matrix, ppf_policy),
    )
    if not pose_names_follow_numeric_order(predictions) and predictions:
        raise ValueError("prediction identifiers are not in numeric order")
    return InferenceView(
        category=category,
        scene=scene,
        sensor=sensor,
        generator=generator,
        view=view,
        camera_pose_world=camera_pose,
        camera_check=check_camera_transform(camera_pose, camera_policy),
        depth=depth,
        intrinsics=loaded_intrinsics,
        mesh=loaded_mesh,
        predictions_world=predictions,
        view_listed=listed,
        ppf_policy=ppf_policy,
        camera_policy=camera_policy,
    )


def load_view_inference(
    root: Path,
    view: ViewSpec,
    *,
    mesh: TriangleMesh | None = None,
    intrinsics: CameraIntrinsics | None = None,
    view_listed: bool | None = None,
    plan: CategoryPlan = DEVELOPMENT_PLAN,
    inputs=None,
) -> InferenceView:
    """Load one planned view.

    Reserved views come from an authorized generated tree or, in transfer scope, from the
    files that ``inputs``, a ``VerifiedInputs``, allows.
    """

    plan.require_category(view.category)
    paths = layout_view_paths(root, view)
    if plan.reserved:
        if mesh is not None or intrinsics is not None:
            raise ScopeError("reserved categories take their mesh and camera from the fixture")
        files = list(feature_input_record(paths).values())
        if plan.scope != TRANSFER:
            authorize_fixture_root(root, plan, files)
        elif inputs is None:
            raise ScopeError("transfer views need verified inputs")
        if inputs is not None:
            inputs.authorize(root, files)
    return _read_inference_view(
        cad_path=paths.cad,
        depth_path=paths.depth,
        depth_meta_path=paths.depth_meta,
        camera_path=paths.camera,
        prediction_path=paths.predictions,
        view_list_path=paths.view_list,
        category=view.category,
        scene=view.scene,
        sensor=view.sensor,
        generator=view.generator,
        view=view.view,
        mesh=mesh,
        intrinsics=intrinsics,
        view_listed=view_listed,
    )


def camera_is_admitted(view: InferenceView) -> bool:
    return bool(view.camera_check.valid)


def listed_ids_for_scene(root: Path, category: str, scene: int) -> list[int]:
    require_development_category(category)
    spec = CATEGORIES[category]
    list_path = root / spec.folder / f"Scene_{scene}" / "Ensenso" / "list.txt"
    return parse_listed_view_ids(list_path)


def feature_input_record(paths: ViewPaths) -> dict[str, Path]:
    return {name: getattr(paths, name) for name in INFERENCE_INPUT_NAMES}
