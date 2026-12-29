import copy

import pytest

from pose_verification.protocol.certification import (
    rebind_geometry_certification,
    require_certified_geometry,
    require_previous_certified_geometry,
    require_rebound_geometry,
    synthetic_certification,
    validate_geometry_certification,
)
from pose_verification.protocol.specification import (
    bind_settings,
    fingerprint,
    packaged_draft_specification,
    packaged_previous_specification,
    packaged_specification,
    require_frozen,
)

from evidence_fixtures import digest, geometry_source


def _cad_record(spec):
    record = {
        "schema": "geometry_instance_certification",
        "evidence_kind": "cad",
        "procedure_id": spec["symmetry"]["procedure_id"],
        "specification_fingerprint": fingerprint(spec),
        "units": "millimetres",
        "cad": {
            "chrome_screw": {"member": "_CAD_models/Chrome_screw.stl", "sha256": "a" * 64},
            "eye_bolt": {"member": "_CAD_models/Eye_bolt.stl", "sha256": "b" * 64},
            "gear": {"member": "_CAD_models/Gear.stl", "sha256": "c" * 64},
        },
        "measurements": {
            "chrome_screw": {"n": 12},
            "eye_bolt": {"axis": "y"},
            "gear": {"axis": "z"},
        },
        "certified": True,
        "authorizes_outer_run": False,
    }
    return record


def test_v1_draft_still_fails_require_frozen() -> None:
    draft = packaged_draft_specification()
    assert draft["status"] == "draft"
    with pytest.raises(ValueError, match="unresolved"):
        require_frozen(draft)


def test_previous_failed_geometry_still_fails_its_own_gate() -> None:
    previous = packaged_previous_specification()
    record = _cad_record(previous)
    record["certified"] = False
    with pytest.raises(ValueError, match="not certified"):
        require_previous_certified_geometry(record, record["cad"])
    current = packaged_specification()
    with pytest.raises(ValueError, match="historical previous"):
        require_certified_geometry(previous, record, record["cad"])
    stale = _cad_record(current)
    stale["specification_fingerprint"] = fingerprint(previous)
    with pytest.raises(ValueError, match="different specification"):
        validate_geometry_certification(stale, current, stale["cad"])


def test_frozen_specification_still_needs_matching_geometry() -> None:
    spec = packaged_specification()
    require_frozen(spec)
    with pytest.raises(ValueError, match="missing geometry"):
        require_certified_geometry(spec, None)
    synthetic = synthetic_certification(spec)
    with pytest.raises(ValueError, match="synthetic"):
        require_certified_geometry(spec, synthetic)
    record = _cad_record(spec)
    identities = record["cad"]
    assert require_certified_geometry(spec, record, identities)["certified"] is True


def test_wrong_hash_stale_procedure_and_device_override_fail() -> None:
    spec = packaged_specification()
    record = _cad_record(spec)
    bad_hash = copy.deepcopy(record)
    bad_hash["cad"]["gear"]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="CAD hash mismatch"):
        validate_geometry_certification(bad_hash, spec, record["cad"])
    stale = copy.deepcopy(record)
    stale["procedure_id"] = "reserved_symmetry_measurement_v0"
    with pytest.raises(ValueError, match="procedure"):
        validate_geometry_certification(stale, spec, record["cad"])
    with pytest.raises(ValueError, match="contradicts"):
        bind_settings(spec, {"models.spatial.execution.device": "mps"})
    with pytest.raises(ValueError, match="contradicts"):
        bind_settings(spec, {"models.spatial.execution.device": "cuda"})


def test_reference_renderer_geometry_is_rebound_without_a_new_measurement() -> None:
    specification = packaged_specification()
    source = geometry_source()
    rebound = rebind_geometry_certification(source, digest(source), specification)
    for name in ("cad", "measurements", "axis_transforms", "grid_sizes"):
        assert rebound[name] == source[name]
    assert rebound["rebound_from"]["measured_again"] is False
    require_rebound_geometry(rebound, source, digest(source), specification)
    with pytest.raises(ValueError, match="different specification"):
        require_certified_geometry(specification, source)
    with pytest.raises(ValueError):
        rebind_geometry_certification(rebound, digest(rebound), specification)
    with pytest.raises(ValueError, match="not the certified source"):
        require_rebound_geometry(rebound, source, "0" * 64, specification)
