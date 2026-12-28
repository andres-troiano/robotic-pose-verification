"""Assemble a development cohort from verified reconstruction shards."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import (
    ViewSpec,
    parse_view_key,
    shard_dir,
    view_paths,
)
from pose_verification.datasets.robi_scene import load_camera_pose_only
from pose_verification.evaluation.development import read_csv, write_csv
from pose_verification.evaluation.eligibility import (
    candidate_is_fitting_eligible,
    fitting_eligible_keys,
)
from pose_verification.evaluation.evidence_cache import (
    counts_from_maps,
    read_view_cache,
    restore_native_maps,
)
from pose_verification.evaluation.shards import input_hashes, shard_is_complete
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    CAMERA_POLICY_STRICT,
    PPF_POLICY_ORIENTED,
    camera_policy_name,
    camera_policy_record,
    check_camera_transform,
    require_compatible_camera_policy,
)

COHORT_SCHEMA = "development_cohort_v1"
DEVELOPMENT_CATEGORIES = ("tube_fitting", "zigzag")
CENSUS = {
    "listed_views": 1392,
    "admitted_views": 1387,
    "tube_fitting_admitted": 694,
    "zigzag_admitted": 693,
    "excluded_views": 5,
    "empty_lists": 2,
    "source_proposals": 27582,
    "invalid_placeholders": 2,
    "fitting_keys": 27580,
}
REUSE_CENSUS = {
    "shared_reused_views": 1368,
    "newly_scored_candidates": 329,
}


def assemble_development_cohort(
    *,
    root: Path,
    inventory: Sequence[ViewSpec],
    source_dirs: Sequence[Path],
    output_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    """Resolve listed views, verify maps and write a cohort directory.

    Combined CSV tables are written for convenience. Map availability is proved
    from the source shards, not from those tables alone. Historical strict
    completion markers are reused only when the camera also passes the strict
    check, and they are not rewritten as Gram markers.
    """

    camera_policy = camera_policy_name(camera_policy)
    if not source_dirs:
        raise ValueError("at least one reconstruction source directory is required")
    output_dir.mkdir(parents=True, exist_ok=True)

    admitted: list[ViewSpec] = []
    excluded: list[dict[str, object]] = []
    sources: dict[str, dict[str, object]] = {}
    candidate_rows: list[dict[str, str]] = []
    reference_rows: list[dict[str, str]] = []
    view_rows: list[dict[str, str]] = []
    seen_candidates: set[str] = set()
    cache_status: dict[str, str] = {}
    map_counts: dict[str, dict[str, int]] = {}
    reused_shared = 0
    mismatches: list[dict[str, object]] = []

    for view in inventory:
        if view.category not in DEVELOPMENT_CATEGORIES:
            raise ValueError(f"cohort assembly is limited to development categories: {view.view_key}")
        paths = view_paths(root, view)
        hashes = input_hashes(
            {
                "cad": paths.cad,
                "depth": paths.depth,
                "depth_meta": paths.depth_meta,
                "camera": paths.camera,
                "annotations": paths.annotations,
                "predictions": paths.predictions,
                "view_list": paths.view_list,
            }
        )
        camera_pose = load_camera_pose_only(paths.depth_meta)
        check = check_camera_transform(camera_pose, camera_policy)
        if not check.valid:
            excluded.append(
                {
                    "view_key": view.view_key,
                    "reason": "invalid_camera",
                    "reasons": list(check.reasons),
                    "determinant": check.determinant,
                    "unit_determinant_flag": check.unit_determinant_flag,
                }
            )
            continue
        resolved = _resolve_verified_shard(
            view=view,
            hashes=hashes,
            source_dirs=source_dirs,
            camera_policy=camera_policy,
            camera_pose=camera_pose,
        )
        if resolved["reused_historical_strict"]:
            reused_shared += 1
        shard = Path(str(resolved["shard"]))
        candidates = read_csv(shard / "candidates.csv")
        references = read_csv(shard / "references.csv")
        decisions = json.loads((shard / "decisions.json").read_text(encoding="utf-8"))
        manifest = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
        recorded_manifest_policy = manifest.get("camera_policy")
        if recorded_manifest_policy is not None:
            shard_manifest_policy = camera_policy_name(recorded_manifest_policy)
            if (
                shard_manifest_policy != camera_policy
                and not resolved["reused_historical_strict"]
            ):
                raise ValueError(
                    f"shard {view.view_key} records camera policy "
                    f"{shard_manifest_policy!r}, expected {camera_policy!r}"
                )
        cached = {
            item.candidate_key: item
            for item in read_view_cache(shard / "evidence.npz")
        }
        candidate_keys = [row["candidate_key"] for row in candidates]
        if len(candidate_keys) != len(set(candidate_keys)):
            raise ValueError(f"duplicate candidate keys in {view.view_key}")
        if set(cached) != set(candidate_keys):
            raise ValueError(f"cache keys differ from the ledger for {view.view_key}")
        reference_keys = [row["candidate_key"] for row in references]
        if set(reference_keys) != set(candidate_keys):
            raise ValueError(f"reference keys differ from the ledger for {view.view_key}")
        for row in candidates:
            key = row["candidate_key"]
            if key in seen_candidates:
                raise ValueError(f"duplicate candidate {key}")
            seen_candidates.add(key)
            item = cached[key]
            cache_status[key] = item.status
            restored = restore_native_maps(item)
            counts = counts_from_maps(restored)
            map_counts[key] = counts
            if row["valid_transform"] != "True":
                if item.status != "invalid_transform" or item.crop is not None:
                    mismatches.append(
                        {"candidate_key": key, "reason": "invalid placeholder mismatch"}
                    )
                elif any(counts.values()):
                    mismatches.append(
                        {
                            "candidate_key": key,
                            "reason": "invalid placeholder counts are not zero",
                        }
                    )
            else:
                expected = {
                    "silhouette_pixels": int(row["silhouette_pixels"]),
                    "agreement": int(row["agreement"]),
                    "nearer": int(row["nearer"]),
                    "farther": int(row["farther"]),
                    "missing": int(row["missing"]),
                }
                if counts != expected:
                    mismatches.append(
                        {
                            "candidate_key": key,
                            "reason": "count mismatch",
                            "cache": counts,
                            "ledger": expected,
                        }
                    )
            candidate_rows.append(row)
        reference_rows.extend(references)
        view_rows.append(_view_row(view, manifest, decisions))
        admitted.append(view)
        sources[view.view_key] = resolved

    if mismatches:
        raise ValueError(
            "cohort map verification failed: "
            + json.dumps(mismatches[:10], sort_keys=True)
        )

    fitting_keys = fitting_eligible_keys(candidate_rows, cache_status)
    if len(fitting_keys) != len(set(fitting_keys)):
        raise ValueError("fitting-eligible keys are not unique")
    for key in fitting_keys:
        if key not in map_counts:
            raise ValueError(f"fitting key {key} is missing a native map")

    write_csv(output_dir / "candidates.csv", candidate_rows)
    write_csv(output_dir / "references.csv", reference_rows)
    write_csv(output_dir / "views.csv", view_rows)
    (output_dir / "view_sources.json").write_text(
        json.dumps(sources, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "fitting_eligible_index.json").write_text(
        json.dumps({"n_keys": len(fitting_keys), "keys": fitting_keys}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "exclusions.json").write_text(
        json.dumps({"n_excluded": len(excluded), "views": excluded}, indent=2) + "\n",
        encoding="utf-8",
    )

    admitted_keys = [view.view_key for view in admitted]
    excluded_keys = [str(item["view_key"]) for item in excluded]
    empty_views = [row["view_key"] for row in view_rows if row.get("empty") == "True"]
    invalid_keys = [
        row["candidate_key"]
        for row in candidate_rows
        if row.get("valid_transform") != "True"
    ]
    fingerprint = cohort_fingerprint(
        camera_policy=camera_policy,
        admitted_keys=admitted_keys,
        excluded_keys=excluded_keys,
        fitting_keys=fitting_keys,
        source_hashes={
            key: str(record["outputs_sha256"]) for key, record in sources.items()
        },
    )
    census = {
        "listed_views": len(inventory),
        "admitted_views": len(admitted),
        "tube_fitting_admitted": sum(view.category == "tube_fitting" for view in admitted),
        "zigzag_admitted": sum(view.category == "zigzag" for view in admitted),
        "excluded_views": len(excluded),
        "empty_lists": len(empty_views),
        "source_proposals": len(candidate_rows),
        "invalid_placeholders": len(invalid_keys),
        "fitting_keys": len(fitting_keys),
        "shared_reused_views": reused_shared,
        "newly_scored_candidates": sum(
            1
            for row in candidate_rows
            if not sources[row["view_key"]]["reused_historical_strict"]
        ),
    }
    verification = {
        "census": census,
        "empty_views": empty_views,
        "invalid_keys": invalid_keys,
        "fitting_key_set_equals_index": fitting_keys
        == fitting_eligible_keys(candidate_rows, cache_status),
        "n_unique_candidate_keys": len(seen_candidates),
        "map_count_mismatches": 0,
    }
    if len(inventory) == CENSUS["listed_views"] and camera_policy == CAMERA_POLICY_GRAM:
        discrepancies = [
            {"field": field, "run": census[field], "expected": expected}
            for field, expected in CENSUS.items()
            if census[field] != expected
        ]
        if reused_shared:
            discrepancies.extend(
                {"field": field, "run": census[field], "expected": expected}
                for field, expected in REUSE_CENSUS.items()
                if census[field] != expected
            )
        verification["expected_census"] = {**CENSUS, **(REUSE_CENSUS if reused_shared else {})}
        verification["discrepancies"] = discrepancies
        if discrepancies:
            (output_dir / "verification.json").write_text(
                json.dumps(verification, indent=2) + "\n",
                encoding="utf-8",
            )
            raise ValueError(
                "development census does not match the reviewed Gram cohort: "
                + json.dumps(discrepancies)
            )

    manifest = {
        "schema": COHORT_SCHEMA,
        "camera_policy": camera_policy_record(camera_policy),
        "ppf_policy": PPF_POLICY_ORIENTED,
        "annotation_policy": CAMERA_POLICY_STRICT,
        "source_dirs": [str(path) for path in source_dirs],
        "n_listed_views": len(inventory),
        "n_admitted_views": len(admitted),
        "n_excluded_views": len(excluded),
        "n_candidates": len(candidate_rows),
        "n_fitting_keys": len(fitting_keys),
        "admitted_view_keys": admitted_keys,
        "excluded_view_keys": excluded_keys,
        "empty_view_keys": empty_views,
        "fingerprint": fingerprint,
        "census": census,
    }
    (output_dir / "cohort_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_cohort_manifest(cohort_dir: Path, *, camera_policy: str) -> dict[str, object]:
    path = cohort_dir / "cohort_manifest.json"
    if not path.is_file():
        raise ValueError(f"cohort manifest is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != COHORT_SCHEMA:
        raise ValueError(f"unexpected cohort schema in {path}")
    require_compatible_camera_policy(payload.get("camera_policy"), camera_policy)
    return payload


def load_model_tables(
    cohort_dir: Path,
    *,
    camera_policy: str,
) -> tuple[dict[str, object], list[dict[str, str]], list[dict[str, str]]]:
    """Load cohort candidates and views under the named camera policy.

    Labels stay in the separate references table and are not returned here.
    """

    manifest = load_cohort_manifest(cohort_dir, camera_policy=camera_policy)
    candidates = read_csv(cohort_dir / "candidates.csv")
    views = read_csv(cohort_dir / "views.csv")
    sources = json.loads((cohort_dir / "view_sources.json").read_text(encoding="utf-8"))
    fitting = json.loads(
        (cohort_dir / "fitting_eligible_index.json").read_text(encoding="utf-8")
    )
    _verify_maps_for_keys(candidates, sources, fitting["keys"])
    return manifest, candidates, views


def load_cohort_references(cohort_dir: Path) -> list[dict[str, str]]:
    return read_csv(cohort_dir / "references.csv")


def load_cache_status(
    cohort_dir: Path,
    candidates: Sequence[dict[str, str]],
) -> dict[str, str]:
    sources = json.loads((cohort_dir / "view_sources.json").read_text(encoding="utf-8"))
    status: dict[str, str] = {}
    by_view: dict[str, list[str]] = {}
    for row in candidates:
        by_view.setdefault(row["view_key"], []).append(row["candidate_key"])
    for view_key, keys in by_view.items():
        shard = Path(str(sources[view_key]["shard"]))
        cached = {item.candidate_key: item.status for item in read_view_cache(shard / "evidence.npz")}
        if set(cached) != set(keys):
            raise ValueError(f"cache keys differ from the ledger for {view_key}")
        status.update(cached)
    return status


def cohort_fingerprint(
    *,
    camera_policy: str,
    admitted_keys: Sequence[str],
    excluded_keys: Sequence[str],
    fitting_keys: Sequence[str],
    source_hashes: dict[str, str],
) -> str:
    payload = {
        "camera_policy": camera_policy,
        "admitted_view_keys": list(admitted_keys),
        "excluded_view_keys": list(excluded_keys),
        "fitting_keys": list(fitting_keys),
        "source_hashes": source_hashes,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_verified_shard(
    *,
    view: ViewSpec,
    hashes: dict[str, str],
    source_dirs: Sequence[Path],
    camera_policy: str,
    camera_pose,
) -> dict[str, object]:
    matches: list[dict[str, object]] = []
    for source in source_dirs:
        shard = shard_dir(source, view)
        marker = shard / "COMPLETE.json"
        if not marker.is_file():
            continue
        payload = json.loads(marker.read_text(encoding="utf-8"))
        recorded = camera_policy_name(payload.get("camera_policy"), default=CAMERA_POLICY_STRICT)
        if not shard_is_complete(
            shard,
            view_key=view.view_key,
            ppf_policy=PPF_POLICY_ORIENTED,
            diagnostics="lean",
            inputs=hashes,
            camera_policy=recorded,
        ):
            continue
        reused = recorded != camera_policy
        if reused:
            if not (
                camera_policy == CAMERA_POLICY_GRAM
                and recorded == CAMERA_POLICY_STRICT
                and check_camera_transform(camera_pose, CAMERA_POLICY_STRICT).valid
                and check_camera_transform(camera_pose, CAMERA_POLICY_GRAM).valid
            ):
                continue
        matches.append(
            {
                "source_dir": str(source),
                "shard": str(shard),
                "recorded_camera_policy": recorded,
                "requested_camera_policy": camera_policy,
                "reused_historical_strict": reused,
                "outputs_sha256": sha256_file(marker),
                "inputs": hashes,
            }
        )
    preferred = [
        item for item in matches if item["recorded_camera_policy"] == camera_policy
    ]
    chosen = preferred[0] if preferred else (matches[0] if matches else None)
    if chosen is None:
        raise ValueError(
            f"no verified shard with native maps for {view.view_key} under "
            f"camera policy {camera_policy}"
        )
    return chosen


def _verify_maps_for_keys(
    candidates: Sequence[dict[str, str]],
    sources: dict[str, dict[str, object]],
    fitting_keys: Sequence[str],
) -> None:
    by_view: dict[str, list[dict[str, str]]] = {}
    for row in candidates:
        by_view.setdefault(row["view_key"], []).append(row)
    cache_status: dict[str, str] = {}
    for view_key, rows in by_view.items():
        if view_key not in sources:
            raise ValueError(f"cohort is missing a map source for {view_key}")
        shard = Path(str(sources[view_key]["shard"]))
        cached = {item.candidate_key: item for item in read_view_cache(shard / "evidence.npz")}
        if set(cached) != {row["candidate_key"] for row in rows}:
            raise ValueError(f"cache keys differ from the ledger for {view_key}")
        for row in rows:
            item = cached[row["candidate_key"]]
            cache_status[row["candidate_key"]] = item.status
            if row["valid_transform"] == "True":
                counts = counts_from_maps(restore_native_maps(item))
                expected = {
                    "silhouette_pixels": int(row["silhouette_pixels"]),
                    "agreement": int(row["agreement"]),
                    "nearer": int(row["nearer"]),
                    "farther": int(row["farther"]),
                    "missing": int(row["missing"]),
                }
                if counts != expected:
                    raise ValueError(
                        f"cached counts for {row['candidate_key']} differ from the ledger"
                    )
    recomputed = fitting_eligible_keys(candidates, cache_status)
    if list(fitting_keys) != recomputed:
        raise ValueError("fitting-eligible keys do not match the verified maps")
    for key in fitting_keys:
        row = next(item for item in candidates if item["candidate_key"] == key)
        if not candidate_is_fitting_eligible(row, cache_status.get(key)):
            raise ValueError(f"fitting key {key} is not eligible after map verification")


def _view_row(view: ViewSpec, manifest: dict, decisions: dict) -> dict[str, str]:
    row = {
        "view_key": view.view_key,
        "category": view.category,
        "scene": str(view.scene),
        "view": str(view.view),
        "n_candidates": str(manifest["n_predictions"]),
        "n_valid_predictions": str(manifest["n_valid_predictions"]),
        "empty": str(decisions["always_forward"]["empty"]),
        "always_forward_winner": decisions["always_forward"]["winner_key"] or "",
        "always_forward_score": (
            ""
            if decisions["always_forward"]["winner_score"] is None
            else str(decisions["always_forward"]["winner_score"])
        ),
        "always_forward_forwarded": str(decisions["always_forward"]["forwarded"]),
        "support_ge_0.70_forwarded": str(decisions["support_ge_0.70"]["forwarded"]),
        "agreement_given_valid_winner": decisions["agreement_given_valid"]["winner_key"]
        or "",
        "agreement_given_valid_score": (
            ""
            if decisions["agreement_given_valid"]["winner_score"] is None
            else str(decisions["agreement_given_valid"]["winner_score"])
        ),
        "agreement_given_valid_forwarded": str(
            decisions["agreement_given_valid"]["forwarded"]
        ),
        "first_valid_rank_10pct": str(decisions.get("first_valid_rank_10pct") or ""),
        "acceptable_10pct": str(manifest["acceptable_10pct"]),
    }
    for tolerance, policies in decisions["outcomes"].items():
        for policy, outcome in policies.items():
            row[f"{policy}_outcome_{tolerance}"] = str(outcome)
    return row


def parse_inventory_keys(keys: Sequence[str]) -> list[ViewSpec]:
    return [parse_view_key(key) for key in keys]
