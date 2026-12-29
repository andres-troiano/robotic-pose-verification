"""Identity checks for the one compiled rasterizer build compared on development data.

The checks hash files and read host properties. They never compile or load a
library, and passing them does not authorize a run.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import ctypes
import hashlib
from importlib import resources
import json
from pathlib import Path
import platform

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.preprocessing.storage import fingerprint
from pose_verification.rendering.compiled import COMPILE_FLAGS

DEPTH_SHA256 = "60c2d98b384a8cee5b1f9ae420716c1a52f63c20cc6ce9614a569bd5648f2d42"
CANDIDATE_SOURCE_SHA256 = "f41d5d356121f8b541d0e782ff6a1c9794a71a697bc31b27343a6b5c82251041"
COMPILED_BINDING_SHA256 = "b3a2bbf0a4c171065f495d721be11404ee290c9a8c56065a9cd169e8db26677b"
PILOT_LIBRARY_SHA256 = "8a91475e5be8e124ae0a27a7555a4dc68d5714684a41ab66f6ffa536780a9932"
RECORD_SCHEMA = "renderer_local_qualification_v1"
SOURCE_LINK = (
    "The build record names the source by path, without its hash, and does not prove which "
    "source produced the library. The pilot manifest links the source and the library by "
    "observation: it recorded both hashes together after the build."
)
ATTESTATION = (
    "This is the same physical machine that built the qualified library and ran the full "
    "development comparison. Its system board has not been replaced and the working copy was "
    "not migrated from another machine."
)

QUALIFICATION = {
    "source": {"file": "rendering/triangle_depth.cpp", "sha256": CANDIDATE_SOURCE_SHA256},
    "binding": {"file": "rendering/compiled.py", "sha256": COMPILED_BINDING_SHA256},
    "library_sha256": PILOT_LIBRARY_SHA256,
    "build_record_sha256": "052a67084b82f34d6a5fc3f52b1df1e1942d490c6281fd891317fc5e0847efa7",
    "build": {
        "compiler": "clang++",
        "compiler_version": [
            "Apple clang version 21.0.0 (clang-2100.4.1.1)",
            "Target: arm64-apple-darwin27.2.0",
            "Thread model: posix",
        ],
        "flags": [*COMPILE_FLAGS, "-dynamiclib"],
        "architecture": "arm64",
    },
    "host": {
        "system": "Darwin",
        "machine": "arm64",
        "translated": False,
        "chip": "Apple M4",
        "platform": "macOS-27.2.1-arm64-arm-64bit",
        "python": "3.12.12",
    },
    "evidence": {
        "pilot_manifest_sha256": "72b49662d20f04ae0d0247bb96eeab42c44e0acab7f2b3edcbbb66ae083cba5e",
        "pilot_binding_sha256": "0b6f858ad142b45067a192639594bc5559a252514aeb090068fde15d74c49ccd",
        "development_manifest_sha256": (
            "a541722080cbf14c9a5ea1e795a87abba0097c1ccc940e67bcc50b1071d719f9"
        ),
        "development_validation_sha256": (
            "913972133177c451dd060fcc04e8198009520df4e9c35ed9a6ed4b410a1209df"
        ),
        "development_comparisons": 27580,
        "source_link": SOURCE_LINK,
    },
    "replacement": (
        "another build, including a rebuild from the same source, needs a new build record that "
        "contains the source hash and its own synthetic and full development qualification"
    ),
    "other_hosts": "each needs a separate qualification; an architecture name is not sufficient",
}


class QualificationError(ValueError):
    """Raised when a build, host or local record is not exactly the qualified one."""


def packaged_hashes(files: tuple[str, ...]) -> dict[str, str]:
    package = resources.files("pose_verification")
    return {
        name: hashlib.sha256(package.joinpath(name).read_bytes()).hexdigest() for name in files
    }


def observe_host() -> dict[str, object]:
    """Read the properties that decide the host scope. Undetermined values stay ``None``.

    Only model-level properties are read, never a serial number or hardware identifier.
    """

    translated = _sysctl("sysctl.proc_translated")
    chip = _sysctl("machdep.cpu.brand_string")
    build = _sysctl("kern.osversion")
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "translated": None if translated is None else int.from_bytes(translated, "little") != 0,
        "chip": None if chip is None else chip.rstrip(b"\0").decode(),
        "platform": platform.platform(),
        "os_build": None if build is None else build.rstrip(b"\0").decode(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def host_problems(
    qualification: Mapping[str, object], observed: Mapping[str, object] | None = None
) -> list[str]:
    """Compare the current host with the original environment. Unknown is a problem."""

    observed = observe_host() if observed is None else observed
    problems = []
    for name, expected in qualification["host"].items():
        if observed.get(name) is None:
            problems.append(f"host {name} could not be determined")
        elif observed[name] != expected:
            problems.append(f"host {name} differs from the qualified environment")
    return problems


def build_problems(
    qualification: Mapping[str, object],
    *,
    library: Path | None,
    build_record: Path | None,
) -> list[str]:
    """Compare files with a qualification. The library is hashed and never loaded."""

    source, binding = qualification["source"], qualification["binding"]
    installed = packaged_hashes((source["file"], binding["file"], "rendering/depth.py"))
    problems = []
    if installed[source["file"]] != source["sha256"]:
        problems.append("rasterizer source differs from the qualified source")
    if installed[binding["file"]] != binding["sha256"]:
        problems.append("binding differs from the qualified binding")
    if installed["rendering/depth.py"] != DEPTH_SHA256:
        problems.append("reference renderer differs from the locked source")
    if library is None or not Path(library).is_file():
        problems.append("compiled library is missing")
    elif sha256_file(Path(library)) != qualification["library_sha256"]:
        problems.append("compiled library differs from the qualified library")
    problems.extend(_build_record_problems(qualification, build_record))
    return problems


def verify_build_history(
    *,
    library: Path,
    build_record: Path,
    pilot_manifest: Path,
    development_manifest: Path,
    development_validation: Path,
    observed_host: Mapping[str, object] | None = None,
    attested_by: str | None = None,
) -> dict[str, object]:
    """Cross-check the existing evidence and return a separate retrospective record.

    The original files are only read. Without ``attested_by`` the record leaves the
    identity of the original machine unattested, which blocks any real activation.
    """

    observed = observe_host() if observed_host is None else dict(observed_host)
    problems = [
        *build_problems(QUALIFICATION, library=library, build_record=build_record),
        *host_problems(QUALIFICATION, observed),
    ]
    expected = QUALIFICATION["evidence"]
    pilot = _evidence(pilot_manifest, expected["pilot_manifest_sha256"], "pilot", problems)
    run = _evidence(
        development_manifest, expected["development_manifest_sha256"], "development", problems
    )
    validation = _evidence(
        development_validation, expected["development_validation_sha256"], "validation", problems
    )
    sources, candidate = pilot.get("sources", {}), run.get("candidate", {})
    source, binding = QUALIFICATION["source"]["sha256"], QUALIFICATION["binding"]["sha256"]
    for label, found, wanted in (
        ("pilot library", pilot.get("candidate_library_sha256"), PILOT_LIBRARY_SHA256),
        ("pilot source", sources.get("triangle_depth.cpp"), source),
        ("pilot reference", sources.get("depth.py"), DEPTH_SHA256),
        ("pilot binding", sources.get("compiled.py"), expected["pilot_binding_sha256"]),
        ("development library", candidate.get("library_sha256"), PILOT_LIBRARY_SHA256),
        ("development source", candidate.get("source_sha256"), source),
        ("development binding", candidate.get("binding_sha256"), binding),
        (
            "development platform",
            run.get("environment", {}).get("platform"),
            QUALIFICATION["host"]["platform"],
        ),
        (
            "development comparison count",
            validation.get("n_compared_candidate"),
            expected["development_comparisons"],
        ),
        ("development mismatch count", validation.get("n_candidate_mismatch"), 0),
    ):
        if found != wanted:
            problems.append(f"{label} differs from the qualified evidence")
    if problems:
        raise QualificationError("; ".join(problems))
    attestation = None if not attested_by else {"statement": ATTESTATION, "by": attested_by}
    return {**expected_record(observed), "operator_attestation": attestation}


def require_qualified_build(
    *,
    library: Path | None,
    build_record: Path | None,
    local_record: Path | None,
    observed_host: Mapping[str, object] | None = None,
    require_attestation: bool = False,
) -> dict[str, object]:
    """Stop unless the build, host and local record match, then return the renderer identity.

    Any run on real data must set ``require_attestation``.
    """

    observed = observe_host() if observed_host is None else dict(observed_host)
    problems = [
        *build_problems(QUALIFICATION, library=library, build_record=build_record),
        *host_problems(QUALIFICATION, observed),
    ]
    record = _read_object(local_record)
    if record is None:
        problems.append("local qualification record is missing or unreadable")
    elif {k: v for k, v in record.items() if k != "operator_attestation"} != expected_record(observed):
        problems.append("local qualification record does not describe this build and environment")
    elif require_attestation:
        problems.extend(activation_problems(record))
    if problems:
        raise QualificationError("; ".join(problems))
    return {
        "implementation": "pose_verification.rendering.compiled.render_depth_compiled",
        "library_sha256": QUALIFICATION["library_sha256"],
        "source_sha256": QUALIFICATION["source"]["sha256"],
        "binding_sha256": QUALIFICATION["binding"]["sha256"],
        "reference_sha256": DEPTH_SHA256,
        "build_record_sha256": QUALIFICATION["build_record_sha256"],
        "qualification_sha256": fingerprint(QUALIFICATION),
        "local_record_sha256": sha256_file(Path(local_record)),
    }


def activation_problems(record: Mapping[str, object]) -> list[str]:
    """List what a local record still lacks before a run on real data could rely on it."""

    attestation = record.get("operator_attestation")
    if (
        not isinstance(attestation, Mapping)
        or attestation.get("statement") != ATTESTATION
        or not attestation.get("by")
    ):
        return ["the operator has not attested that this is the original development machine"]
    return []


def expected_record(observed: Mapping[str, object]) -> dict[str, object]:
    """Return the only local record that is valid for an observed host, without attestation."""

    evidence = QUALIFICATION["evidence"]
    return {
        "schema": RECORD_SCHEMA,
        "kind": "retrospective verification of existing evidence, not a build record",
        "qualification_sha256": fingerprint(QUALIFICATION),
        "roles": {
            "build_record": {
                "sha256": QUALIFICATION["build_record_sha256"],
                "shows": "compiler, version, flags, architecture and library hash",
                "does_not_show": "the hash of the source that was compiled",
            },
            "pilot_manifest": {
                "sha256": evidence["pilot_manifest_sha256"],
                "shows": "source and library hashes recorded together",
                "recorded_binding_sha256": evidence["pilot_binding_sha256"],
            },
            "development_run": {
                "manifest_sha256": evidence["development_manifest_sha256"],
                "validation_sha256": evidence["development_validation_sha256"],
                "shows": "exact equality on every valid development proposal with this library",
                "comparisons": evidence["development_comparisons"],
            },
            "current_package": {
                "source_sha256": QUALIFICATION["source"]["sha256"],
                "binding_sha256": QUALIFICATION["binding"]["sha256"],
            },
        },
        "binding_edit": (
            "The binding was edited after the pilot to remove an unused import, its comment and "
            "a placeholder line. The development run used the current binding."
        ),
        "source_link": SOURCE_LINK,
        "library_sha256": QUALIFICATION["library_sha256"],
        "host": dict(observed),
        "original_machine": (
            "The original records name the operating system, architecture and interpreter. They do "
            "not record the chip or identify the machine."
        ),
    }


def _build_record_problems(qualification: Mapping[str, object], path: Path | None) -> list[str]:
    if path is None or not Path(path).is_file():
        return ["build record is missing"]
    problems = []
    if sha256_file(Path(path)) != qualification["build_record_sha256"]:
        problems.append("build record differs from the qualified record")
    record = _read_object(path)
    if record is None:
        return [*problems, "build record is not valid JSON"]
    candidate = record.get("candidate")
    if not isinstance(candidate, dict):
        return [*problems, "build record is incomplete: candidate"]
    found = {
        **{name: candidate.get(name) for name in ("compiler", "compiler_version", "flags")},
        "architecture": record.get("architecture"),
        "library_sha256": record.get("candidate_library_sha256"),
    }
    expected = {
        **copy.deepcopy(qualification["build"]),
        "library_sha256": qualification["library_sha256"],
    }
    for name, value in expected.items():
        if found[name] is None:
            problems.append(f"build record is incomplete: {name}")
        elif found[name] != value:
            problems.append(f"build record differs on {name}")
    return problems


def _evidence(path: Path, expected: str, label: str, problems: list[str]) -> dict:
    payload = _read_object(path)
    if payload is None:
        problems.append(f"{label} evidence is missing or unreadable")
        return {}
    if sha256_file(Path(path)) != expected:
        problems.append(f"{label} evidence differs from the original file")
    return payload


def _read_object(path: Path | None) -> dict | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8")) if path is not None else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _sysctl(name: str) -> bytes | None:
    """Read one kernel property without starting a process. Any failure is ``None``."""

    query = getattr(ctypes.CDLL(None), "sysctlbyname", None)
    if query is None:
        return None
    size = ctypes.c_size_t(0)
    if query(name.encode(), None, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        return None
    buffer = ctypes.create_string_buffer(size.value)
    if query(name.encode(), buffer, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        return None
    return buffer.raw[: size.value]
