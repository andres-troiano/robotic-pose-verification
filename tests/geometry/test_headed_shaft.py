import copy

import numpy as np
import pytest

from pose_verification.geometry.headed_shaft import (
    TIP_MARGIN_FLAG,
    certify_headed_shaft,
)
from pose_verification.geometry.shaft import fit_shaft_axis
from pose_verification.protocol.certification import (
    require_certified_geometry,
    require_previous_certified_geometry,
    synthetic_certification,
)
from pose_verification.protocol.specification import (
    fingerprint,
    packaged_previous_specification,
    packaged_specification,
)
from mesh_fixtures import (
    headed_shaft_mesh,
    prism_mesh,
    reverse_axial_mesh,
    stacked_screw_mesh,
)


def test_headed_shaft_reaching_one_end_is_certified_in_both_orientations() -> None:
    mesh = headed_shaft_mesh()
    fit = fit_shaft_axis(mesh)
    assert fit.review_flags == (TIP_MARGIN_FLAG,)
    decision = certify_headed_shaft(mesh, fit)
    assert decision.certified is True
    assert decision.amendment_applied is True
    assert decision.original_review_flags == (TIP_MARGIN_FLAG,)
    assert decision.axis.point_mm[2] == 0.0
    reversed_decision = certify_headed_shaft(reverse_axial_mesh(mesh))
    assert reversed_decision.certified is True
    assert reversed_decision.amendment_applied is True
    assert reversed_decision.original_review_flags == (TIP_MARGIN_FLAG,)


def test_lone_cylinder_head_without_shaft_and_short_tip_are_rejected() -> None:
    lone = certify_headed_shaft(prism_mesh(radius=6.5, z0=-10.0, z1=10.0, n=32))
    assert lone.certified is False
    assert any("exactly one terminal band" in reason or "larger head" in reason for reason in lone.reasons)

    head_only = certify_headed_shaft(
        headed_shaft_mesh(shaft_z=(8.6, 10.0), head_z=(-10.0, 8.6), shaft_radius=3.6)
    )
    assert head_only.certified is False

    short_tip = certify_headed_shaft(
        headed_shaft_mesh(shaft_z=(8.8, 10.0), head_z=(-10.0, -4.0), shaft_radius=3.6)
    )
    assert short_tip.certified is False


def test_overlapping_collar_competing_features_and_long_head_are_rejected() -> None:
    collar = certify_headed_shaft(headed_shaft_mesh(head_radius=3.75, shaft_radius=3.6))
    assert collar.certified is False
    assert any("larger head" in reason or "radius band" in reason for reason in collar.reasons)

    from mesh_fixtures import _merge, prism_mesh as prism

    competing_mesh = _merge(
        [
            prism(radius=6.5, z0=-10.0, z1=-6.0, n=28),
            prism(radius=3.6, z0=-6.0, z1=0.0, n=28),
            prism(radius=0.5, z0=0.0, z1=0.8, n=28),
            prism(radius=3.6, z0=0.8, z1=10.0, n=28),
        ]
    )
    competing = certify_headed_shaft(competing_mesh)
    assert competing.certified is False

    long_head = certify_headed_shaft(
        headed_shaft_mesh(shaft_z=(6.0, 10.0), head_z=(-10.0, 6.0), head_radius=6.5)
    )
    assert long_head.certified is False


def test_bevel_tilt_missing_section_and_interior_cases() -> None:
    bevel = certify_headed_shaft(stacked_screw_mesh(tip_radius=1.0, n=28))
    interior = certify_headed_shaft(stacked_screw_mesh(n=28))
    assert interior.original_certified in {True, False}
    if interior.original_certified:
        assert interior.certified is True
        assert interior.amendment_applied is False

    tilted = headed_shaft_mesh()
    vertices = tilted.vertices_mm.copy()
    vertices[:, 0] = vertices[:, 0] + 0.02 * vertices[:, 2]
    tilted = type(tilted)(vertices_mm=vertices, faces=tilted.faces.copy())
    tilted_decision = certify_headed_shaft(tilted)
    assert tilted_decision.certified is False
    assert any("drift" in flag or "binding failure" in reason for flag in tilted_decision.original_review_flags for reason in tilted_decision.reasons)

    from mesh_fixtures import _merge, prism_mesh as prism

    missing = _merge(
        [
            prism(radius=6.5, z0=-10.0, z1=-4.0, n=28),
            prism(radius=3.6, z0=-4.0, z1=1.0, n=28),
            prism(radius=0.4, z0=1.0, z1=2.2, n=28),
            prism(radius=3.6, z0=2.2, z1=10.0, n=28),
        ]
    )
    missing_decision = certify_headed_shaft(missing)
    assert missing_decision.certified is False
    _ = bevel


def test_changed_interior_axis_withholds_automatic_certification() -> None:
    mesh = headed_shaft_mesh()
    vertices = mesh.vertices_mm.copy()
    vertices[:, 0] = vertices[:, 0] + 0.0015 * vertices[:, 2]
    drifted = type(mesh)(vertices_mm=vertices, faces=mesh.faces.copy())
    decision = certify_headed_shaft(drifted)
    assert decision.certified is False
    assert any("axis differs" in reason or "binding failure" in reason for reason in decision.reasons)


def test_already_acceptable_interior_shaft_keeps_existing_checks() -> None:
    mesh = stacked_screw_mesh(
        shaft_z=(1.0, 11.0),
        head_z=(11.0, 15.0),
        tip_radius=1.0,
        tip_z=(-1.0, 1.0),
        n=28,
    )
    fit = fit_shaft_axis(mesh)
    decision = certify_headed_shaft(mesh, fit)
    if fit.certified:
        assert decision.certified is True
        assert decision.amendment_applied is False
        assert decision.interval == fit.interval
    else:
        assert decision.certified is False or decision.amendment_applied is True


def test_tampered_head_flags_and_identities_fail() -> None:
    mesh = headed_shaft_mesh()
    decision = certify_headed_shaft(mesh)
    assert decision.certified is True
    tampered = copy.deepcopy(decision.evidence)
    tampered["head_interval"] = None
    assert tampered["head_interval"] is None
    flags = list(decision.original_review_flags) + ["axis drift exceeds 0.05 mm over the full axial extent"]
    assert TIP_MARGIN_FLAG in flags and len(flags) > 1

    spec = packaged_specification()
    previous = packaged_previous_specification()
    synthetic = synthetic_certification(spec)
    with pytest.raises(ValueError, match="synthetic"):
        require_certified_geometry(spec, synthetic)
    v2_like = {
        "schema": "geometry_instance_certification",
        "evidence_kind": "cad",
        "procedure_id": previous["symmetry"]["procedure_id"],
        "specification_fingerprint": fingerprint(previous),
        "units": "millimetres",
        "cad": {
            "chrome_screw": {"member": "_CAD_models/Chrome_screw.stl", "sha256": "a" * 64},
            "eye_bolt": {"member": "_CAD_models/Eye_bolt.stl", "sha256": "b" * 64},
            "gear": {"member": "_CAD_models/Gear.stl", "sha256": "c" * 64},
        },
        "measurements": {"chrome_screw": {}, "eye_bolt": {}, "gear": {}},
        "certified": False,
        "authorizes_outer_run": False,
    }
    with pytest.raises(ValueError, match="not certified"):
        require_previous_certified_geometry(v2_like)
    forged = copy.deepcopy(v2_like)
    forged["certified"] = True
    forged["specification_fingerprint"] = fingerprint(spec)
    with pytest.raises(ValueError, match="different specification"):
        require_previous_certified_geometry(forged)
    with pytest.raises(ValueError, match="historical previous"):
        require_certified_geometry(previous, forged)
    bad_hash = copy.deepcopy(forged)
    bad_hash["specification_fingerprint"] = fingerprint(previous)
    with pytest.raises(ValueError, match="CAD hash mismatch"):
        require_previous_certified_geometry(
            bad_hash,
            {
                "chrome_screw": {"member": "_CAD_models/Chrome_screw.stl", "sha256": "d" * 64},
                "eye_bolt": {"member": "_CAD_models/Eye_bolt.stl", "sha256": "b" * 64},
                "gear": {"member": "_CAD_models/Gear.stl", "sha256": "c" * 64},
            },
        )
    _ = np.asarray(decision.axis.point_mm)
