"""Atomic completion markers for resumable per-view reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

from pose_verification.datasets.archives import sha256_file

SHARD_SCHEMA = "development_shard_v1"
REQUIRED_OUTPUTS = (
    "candidates.csv",
    "references.csv",
    "decisions.json",
    "manifest.json",
    "evidence.npz",
    "evidence.json",
)


def write_completion_marker(
    shard_dir: Path,
    *,
    view_key: str,
    ppf_policy: str,
    diagnostics: str,
    inputs: dict[str, str],
    camera_policy: str = "strict",
) -> dict[str, object]:
    outputs = {}
    for name in REQUIRED_OUTPUTS:
        path = shard_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"cannot complete shard {view_key}: missing {name}")
        outputs[name] = sha256_file(path)
    payload = {
        "schema": SHARD_SCHEMA,
        "view_key": view_key,
        "ppf_policy": ppf_policy,
        "camera_policy": camera_policy,
        "diagnostics": diagnostics,
        "inputs": inputs,
        "outputs": outputs,
    }
    tmp = shard_dir / "COMPLETE.part"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(shard_dir / "COMPLETE.json")
    return payload


def shard_is_complete(
    shard_dir: Path,
    *,
    view_key: str,
    ppf_policy: str,
    diagnostics: str,
    inputs: dict[str, str],
    camera_policy: str = "strict",
) -> bool:
    marker = shard_dir / "COMPLETE.json"
    if not marker.is_file():
        return False
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("schema") != SHARD_SCHEMA:
        return False
    if payload.get("view_key") != view_key:
        return False
    if payload.get("ppf_policy") != ppf_policy or payload.get("diagnostics") != diagnostics:
        return False
    # Historical shards omitted camera_policy and used the strict predicate.
    recorded_camera_policy = payload.get("camera_policy", "strict")
    if recorded_camera_policy != camera_policy:
        return False
    if payload.get("inputs") != inputs:
        return False
    outputs = payload.get("outputs", {})
    for name in REQUIRED_OUTPUTS:
        path = shard_dir / name
        if not path.is_file() or outputs.get(name) != sha256_file(path):
            return False
    return True


def write_exclusion_marker(
    shard_dir: Path,
    *,
    view_key: str,
    reason: str,
    details: dict[str, object],
    inputs: dict[str, str],
) -> dict[str, object]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "development_exclusion_v1",
        "view_key": view_key,
        "reason": reason,
        "details": details,
        "inputs": inputs,
    }
    tmp = shard_dir / "EXCLUDED.part"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(shard_dir / "EXCLUDED.json")
    return payload


def shard_is_excluded(
    shard_dir: Path,
    *,
    view_key: str,
    inputs: dict[str, str],
) -> bool:
    marker = shard_dir / "EXCLUDED.json"
    if not marker.is_file():
        return False
    payload = json.loads(marker.read_text(encoding="utf-8"))
    return (
        payload.get("schema") == "development_exclusion_v1"
        and payload.get("view_key") == view_key
        and payload.get("inputs") == inputs
    )


def input_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in paths.items()}
