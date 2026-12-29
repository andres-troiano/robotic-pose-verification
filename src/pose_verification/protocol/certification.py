"""Geometry-instance certification bound to a frozen transfer specification."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import json

from pose_verification.geometry.conventions import PROCEDURE_ID, UNITS
from pose_verification.protocol.specification import (
    fingerprint,
    lookup,
    packaged_previous_specification,
    packaged_reference_renderer_specification,
    require_frozen,
    validate_specification,
)

CERTIFICATION_SCHEMA = "geometry_instance_certification"
REQUIRED_CATEGORIES = ("chrome_screw", "eye_bolt", "gear")
# Settings that determine a certified measurement or say which mesh it belongs to.
GEOMETRY_SETTINGS = (
    "symmetry",
    "labels",
    "data.cad_archive_sha256",
    "data.categories",
    "geometry.units",
    "geometry.mesh",
)


def synthetic_certification(
    specification: Mapping[str, object],
    *,
    procedure_id: str = PROCEDURE_ID,
) -> dict[str, object]:
    """Return a synthetic record that can exercise evaluators and cannot authorize a run."""

    validated = validate_specification(specification)
    return {
        "schema": CERTIFICATION_SCHEMA,
        "evidence_kind": "synthetic",
        "procedure_id": procedure_id,
        "specification_fingerprint": fingerprint(validated),
        "units": UNITS,
        "cad": {},
        "measurements": {},
        "certified": False,
        "authorizes_outer_run": False,
    }


def validate_geometry_certification(
    record: Mapping[str, object],
    specification: Mapping[str, object],
    cad_identities: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, object]:
    return _validate_record(
        record,
        cad_identities,
        procedure_id=PROCEDURE_ID,
        specification_fingerprint=fingerprint(validate_specification(specification)),
        units=UNITS,
    )


def require_certified_geometry(
    specification: Mapping[str, object],
    record: Mapping[str, object] | None,
    cad_identities: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, object]:
    """Refuse execution unless the frozen procedure has a matching CAD certification."""

    require_frozen(specification)
    if record is None:
        raise ValueError("missing geometry certification")
    return validate_geometry_certification(record, specification, cad_identities)


def validate_previous_geometry_certification(
    record: Mapping[str, object],
    cad_identities: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, object]:
    """Validate a geometry record against the archived previous frozen specification."""

    return _validate_historical(record, packaged_previous_specification(), cad_identities)


def _validate_historical(
    record: Mapping[str, object],
    specification: Mapping[str, object],
    cad_identities: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, object]:
    return _validate_record(
        record,
        cad_identities,
        procedure_id=specification["symmetry"]["procedure_id"],
        specification_fingerprint=fingerprint(specification),
        units=specification["symmetry"]["units"],
    )


def _validate_record(
    record: Mapping[str, object],
    cad_identities: Mapping[str, Mapping[str, str]] | None,
    *,
    procedure_id: str,
    specification_fingerprint: str,
    units: str,
) -> dict[str, object]:
    if not isinstance(record, Mapping):
        raise ValueError("geometry certification must be a JSON object")
    payload = copy.deepcopy(dict(record))
    if payload.get("schema") != CERTIFICATION_SCHEMA:
        raise ValueError("unsupported geometry certification schema")
    if payload.get("procedure_id") != procedure_id:
        raise ValueError("stale or unknown geometry procedure identifier")
    if payload.get("specification_fingerprint") != specification_fingerprint:
        raise ValueError("geometry certification is bound to a different specification")
    if payload.get("units") != units:
        raise ValueError("geometry certification units must be millimetres")
    if payload.get("evidence_kind") != "cad":
        raise ValueError("synthetic geometry evidence cannot authorize an outer run")
    if payload.get("certified") is not True:
        raise ValueError("geometry instance is not certified")
    if payload.get("authorizes_outer_run") is True:
        raise ValueError("a geometry record cannot by itself authorize an outer run")
    cad = payload.get("cad")
    if not isinstance(cad, Mapping):
        raise ValueError("geometry certification is missing CAD identities")
    expected = cad_identities or {}
    for category in REQUIRED_CATEGORIES:
        entry = cad.get(category)
        if not isinstance(entry, Mapping):
            raise ValueError(f"missing CAD identity for {category}")
        if not entry.get("sha256") or not entry.get("member"):
            raise ValueError(f"incomplete CAD identity for {category}")
        if category in expected:
            wanted = expected[category]
            if entry.get("sha256") != wanted.get("sha256") or entry.get("member") != wanted.get("member"):
                raise ValueError(f"CAD hash mismatch for {category}")
    measurements = payload.get("measurements")
    if not isinstance(measurements, Mapping):
        raise ValueError("geometry certification is missing measurements")
    for category in REQUIRED_CATEGORIES:
        if category not in measurements:
            raise ValueError(f"missing measurements for {category}")
    return payload


def rebind_geometry_certification(
    source: Mapping[str, object],
    source_sha256: str,
    specification: Mapping[str, object],
) -> dict[str, object]:
    """Bind an unchanged certified geometry to the active specification in a new record.

    Nothing is measured. The source must be certified under the preceding version, and
    every setting that determines the measurements must be equal in both versions.
    """

    base = packaged_reference_renderer_specification()
    validated = _validate_historical(source, base, None)
    active = validate_specification(specification)
    if "rebound_from" in validated:
        raise ValueError("a rebound geometry record cannot be rebound again")
    equality = {name: lookup(base, name) == lookup(active, name) for name in GEOMETRY_SETTINGS}
    changed = [name for name, equal in equality.items() if not equal]
    if changed:
        raise ValueError(f"geometry settings changed since the measurement: {changed[0]}")
    return {
        **validated,
        "specification_fingerprint": fingerprint(active),
        "rebound_from": {
            "record_sha256": source_sha256,
            "certification_fingerprint": certification_fingerprint(source),
            "specification_fingerprint": fingerprint(base),
            "rule_equality": equality,
            "measured_again": False,
        },
    }


def require_rebound_geometry(
    record: Mapping[str, object],
    source: Mapping[str, object],
    source_sha256: str,
    specification: Mapping[str, object],
    cad_identities: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, object]:
    """Accept a rebound record only if it is exactly the one derived from its source."""

    validated = require_certified_geometry(specification, record, cad_identities)
    if validated != rebind_geometry_certification(source, source_sha256, specification):
        raise ValueError("geometry record is not the certified source rebound to this version")
    return validated


def require_previous_certified_geometry(
    record: Mapping[str, object] | None,
    cad_identities: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, object]:
    """Apply the archived previous geometry gate without treating it as the active procedure."""

    if record is None:
        raise ValueError("missing geometry certification")
    return validate_previous_geometry_certification(record, cad_identities)


def certification_fingerprint(record: Mapping[str, object]) -> str:
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    from hashlib import sha256

    return sha256(encoded).hexdigest()
