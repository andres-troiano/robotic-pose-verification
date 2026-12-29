"""Primary symmetries follow from the plan and its geometry record, never from the caller."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, SYNTHETIC_TRANSFER, category_plan
from pose_verification.datasets.robi_inventory import ViewSpec
from pose_verification.datasets.robi_layout import category_layout
from pose_verification.datasets.synthetic_scenes import EYE_BOLT_POINT_MM, SCREW_POINT_MM, _mesh
from pose_verification.evaluation import label_store
from pose_verification.evaluation.axial_labels import label_axial_candidate
from pose_verification.evaluation.category_symmetry import AxialGrid, category_symmetries
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate
from pose_verification.evaluation.label_store import write_label_store
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.symmetry import AxisLine, rotation_about_axis, sixfold_local_y
from pose_verification.protocol.specification import packaged_specification

from feature_fixtures import recorded_opens
from seven_category_fixtures import GEOMETRY, PLAN
from verified_input_fixtures import certified_parts


def _stored(category: str) -> TriangleMesh:
    mesh = _mesh(category)
    return TriangleMesh(mesh.vertices_mm.astype(np.float32).astype(np.float64), mesh.faces)


def test_primary_symmetries_follow_the_layout() -> None:
    found = category_symmetries(PLAN, **GEOMETRY)
    assert {name: len(found[name]) for name in PLAN.categories if name != "chrome_screw"} == {
        "tube_fitting": 6, "zigzag": 1, "din_connector": 1, "d_sub_connector": 1, "eye_bolt": 2,
        # The twelvefold Gear symmetry is a sensitivity analysis, not a primary label.
        "gear": 1,
    }
    screw = found["chrome_screw"]
    assert isinstance(screw, AxialGrid) and (screw.n, screw.refined_n) == (410, 4100)


def test_development_symmetries_need_no_record_and_are_unchanged() -> None:
    found = category_symmetries(DEVELOPMENT_PLAN)
    assert np.array_equal(found["tube_fitting"], sixfold_local_y())
    assert np.array_equal(found["zigzag"], identity_symmetry())


def _forge_axis(record: dict) -> None:
    record["axis_transforms"]["eye_bolt_point_mm"] = [0.0, 0.0, 0.0]


def _claim_cad(record: dict) -> None:
    record["evidence_kind"] = "cad"


def _other_version(record: dict) -> None:
    record["specification_fingerprint"] = "0" * 64


def _coarse_grid(record: dict) -> None:
    record["grid_sizes"]["chrome_screw_n"] = 41


@pytest.mark.parametrize("change", [_forge_axis, _claim_cad, _other_version, _coarse_grid, dict.clear])
def test_other_geometry_records_are_refused_before_any_file(tmp_path, change) -> None:
    geometry = copy.deepcopy(GEOMETRY["geometry"])
    change(geometry)
    _refused_label_stage(tmp_path, "does not describe the generated parts", geometry=geometry,
                         specification=packaged_specification())


@pytest.mark.parametrize("missing", ["geometry", "specification"])
def test_missing_geometry_or_specification_is_refused_before_any_file(tmp_path, missing) -> None:
    _refused_label_stage(tmp_path, "require the geometry record", **{**GEOMETRY, missing: None})


def _refused_label_stage(tmp_path, message: str, **evidence) -> None:
    view = ViewSpec("chrome_screw", 1, "Ensenso", "PPF", 10)
    with recorded_opens() as opened, pytest.raises(ValueError, match=message):
        write_label_store(
            root=tmp_path / "root",
            inventory=[view],
            admitted_keys=[view.view_key],
            output_dir=tmp_path / "labels",
            plan=PLAN,
            **evidence,
        )
    assert [path for path in opened if str(tmp_path) in path] == []
    assert not (tmp_path / "labels").exists()


def test_eye_bolt_uses_its_offset_axis() -> None:
    mesh = _stored("eye_bolt")
    axis = AxisLine(np.array(EYE_BOLT_POINT_MM), np.array([0.0, 1.0, 0.0]))
    turned = rotation_about_axis(axis, np.pi)
    symmetries = category_symmetries(PLAN, **GEOMETRY)["eye_bolt"]
    match = match_candidate(mesh, turned, [np.eye(4)], symmetries)
    assert match.error_mm < 1e-9 and match.symmetry_index0 == 1
    # The same turn about the origin would leave twice the axis offset.
    centred = rotation_about_axis(AxisLine(np.zeros(3), np.array([0.0, 1.0, 0.0])), np.pi)
    error = match_candidate(mesh, turned, [np.eye(4)], (np.eye(4), centred)).error_mm
    assert error == pytest.approx(2 * abs(EYE_BOLT_POINT_MM[2]), rel=1e-6)


@pytest.mark.parametrize("shift_mm", [0.0, 1.97, 2.0, 2.9, 12.0])
@pytest.mark.parametrize("step", [0.0, 0.05, 0.5, 137.3])
def test_screw_labels_equal_the_independent_axial_rule(step, shift_mm) -> None:
    mesh, grid = _stored("chrome_screw"), category_symmetries(PLAN, **GEOMETRY)["chrome_screw"]
    diameter = category_layout("chrome_screw").diameter_mm
    candidate = rotation_about_axis(grid.axis, 2 * np.pi * step / grid.n)
    candidate[2, 3] += shift_mm
    far = np.eye(4)
    far[0, 3] = 500.0
    references = [far, np.eye(4)]
    match, result = grid.match(mesh, candidate, references, diameter)
    assert result == label_axial_candidate(
        mesh.vertices_mm, candidate, references, grid.axis, diameter, grid.r_max_mm
    )
    assert match.error_mm == result.used_error_mm and match.instance_index0 == 1
    assert result.refined_n in (None, 4100)


def test_borderline_screw_row_is_decided_on_the_refined_grid() -> None:
    """Half a coarse step plus almost 2 mm fails on 410 angles and passes on 4,100."""

    mesh, grid = _stored("chrome_screw"), category_symmetries(PLAN, **GEOMETRY)["chrome_screw"]
    pose = rotation_about_axis(grid.axis, np.pi / grid.n)
    pose[2, 3] = 1.9999
    prediction = SimpleNamespace(index0=0, matrix=pose, check=SimpleNamespace(valid=True))
    (row,) = label_store._label_rows(
        mesh=mesh,
        predictions=[prediction],
        annotations=[np.eye(4)],
        category="chrome_screw",
        scene=1,
        view_key="chrome_screw|1|Ensenso|PPF|10",
        symmetries=grid,
    )
    result = label_axial_candidate(
        mesh.vertices_mm, pose, [np.eye(4)], grid.axis, 29.1, grid.r_max_mm
    )
    assert result.coarse_error_mm > 2.0 >= result.refined_error_mm
    assert row["axial_samples"] == 4100 and row["label_2mm"] is True
    assert row["max_displacement_sym_mm"] == result.refined_error_mm
    assert row["unresolved_continuous"] == ""


def test_screw_grid_must_belong_to_the_mesh() -> None:
    grid = category_symmetries(PLAN, **GEOMETRY)["chrome_screw"]
    with pytest.raises(ValueError, match="CAD radius differs"):
        grid.match(_stored("gear"), np.eye(4), [np.eye(4)], 29.1)
    with pytest.raises(ValueError, match="does not follow from its radius"):
        AxialGrid(grid.axis, grid.r_max_mm, 41, 410)
    with pytest.raises(ValueError, match="not the nested grid"):
        AxialGrid(grid.axis, grid.r_max_mm, 410, 410)
    assert PLAN.scope == SYNTHETIC_TRANSFER


def test_certified_record_gives_transfer_its_offset_axes_and_grids() -> None:
    """The certificate describes the generated parts and passes the real certificate check."""

    record = certified_parts().geometry.payload
    found = category_symmetries(
        category_plan("transfer"), geometry=record, specification=packaged_specification()
    )
    generated = category_symmetries(PLAN, **GEOMETRY)
    assert np.array_equal(found["eye_bolt"], generated["eye_bolt"])
    screw = found["chrome_screw"]
    assert (screw.n, screw.refined_n) == (410, 4100)
    assert screw.axis.point_mm.tolist() == list(SCREW_POINT_MM)
    assert {name: len(found[name]) for name in ("gear", "din_connector", "d_sub_connector")} == {
        "gear": 1, "din_connector": 1, "d_sub_connector": 1,
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda record: record.update(certified=False),
        lambda record: record.update(evidence_kind="synthetic"),
        lambda record: record.update(specification_fingerprint="0" * 64),
        lambda record: record["grid_sizes"].update(chrome_screw_n=41),
        lambda record: record.pop("axis_transforms"),
    ],
)
def test_uncertified_records_are_refused_for_transfer(change) -> None:
    record = copy.deepcopy(certified_parts().geometry.payload)
    change(record)
    for geometry in (record, GEOMETRY["geometry"]):
        with pytest.raises(ValueError):
            category_symmetries(
                category_plan("transfer"), geometry=geometry, specification=packaged_specification()
            )
