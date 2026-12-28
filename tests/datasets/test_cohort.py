import csv
import json
from pathlib import Path

import numpy as np
import pytest

from pose_verification.datasets.cohort import assemble_development_cohort, load_model_tables
from pose_verification.datasets.robi_inventory import ViewSpec, shard_dir, view_paths
from pose_verification.evaluation.evidence_cache import encode_candidate_map, write_view_cache
from pose_verification.evaluation.shards import input_hashes, write_completion_marker
from pose_verification.geometry.transforms import CAMERA_POLICY_GRAM, CAMERA_POLICY_STRICT


def test_cohort_refuses_missing_maps_and_count_mismatches(tmp_path: Path) -> None:
    root, inventory, source = _synthetic_source(tmp_path, camera_policy=CAMERA_POLICY_GRAM)
    output = tmp_path / "cohort"
    assemble_development_cohort(
        root=root,
        inventory=inventory,
        source_dirs=[source],
        output_dir=output,
        camera_policy=CAMERA_POLICY_GRAM,
    )
    manifest, candidates, views = load_model_tables(output, camera_policy=CAMERA_POLICY_GRAM)
    assert manifest["camera_policy"]["name"] == CAMERA_POLICY_GRAM
    assert len(views) == 1
    assert candidates[0]["candidate_key"].endswith("|0")

    broken = tmp_path / "broken"
    assemble_kwargs = dict(
        root=root,
        inventory=inventory,
        source_dirs=[source],
        output_dir=broken,
        camera_policy=CAMERA_POLICY_GRAM,
    )
    shard = shard_dir(source, inventory[0])
    (shard / "evidence.npz").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        assemble_development_cohort(**assemble_kwargs)


def test_shared_camera_can_reuse_a_verified_strict_shard(tmp_path: Path) -> None:
    root, inventory, source = _synthetic_source(
        tmp_path,
        camera_policy=CAMERA_POLICY_STRICT,
        recorded_policy=CAMERA_POLICY_STRICT,
    )
    manifest = assemble_development_cohort(
        root=root,
        inventory=inventory,
        source_dirs=[source],
        output_dir=tmp_path / "cohort",
        camera_policy=CAMERA_POLICY_GRAM,
    )
    sources = json.loads((tmp_path / "cohort" / "view_sources.json").read_text(encoding="utf-8"))
    assert manifest["camera_policy"]["name"] == CAMERA_POLICY_GRAM
    assert sources[inventory[0].view_key]["reused_historical_strict"] is True
    assert sources[inventory[0].view_key]["recorded_camera_policy"] == CAMERA_POLICY_STRICT


def test_gram_only_view_cannot_reuse_a_strict_shard(tmp_path: Path) -> None:
    root, inventory, source = _synthetic_source(
        tmp_path,
        camera_policy=CAMERA_POLICY_STRICT,
        gram_only_camera=True,
        recorded_policy=CAMERA_POLICY_STRICT,
    )
    with pytest.raises(ValueError, match="no verified shard"):
        assemble_development_cohort(
            root=root,
            inventory=inventory,
            source_dirs=[source],
            output_dir=tmp_path / "cohort",
            camera_policy=CAMERA_POLICY_GRAM,
        )


def test_count_mismatch_is_rejected(tmp_path: Path) -> None:
    root, inventory, source = _synthetic_source(tmp_path, camera_policy=CAMERA_POLICY_GRAM)
    shard = shard_dir(source, inventory[0])
    rows = list(csv.DictReader((shard / "candidates.csv").open(encoding="utf-8")))
    rows[0]["agreement"] = "0"
    with (shard / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    marker = json.loads((shard / "COMPLETE.json").read_text(encoding="utf-8"))
    marker["outputs"]["candidates.csv"] = __import__(
        "pose_verification.datasets.archives", fromlist=["sha256_file"]
    ).sha256_file(shard / "candidates.csv")
    (shard / "COMPLETE.json").write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="count mismatch"):
        assemble_development_cohort(
            root=root,
            inventory=inventory,
            source_dirs=[source],
            output_dir=tmp_path / "cohort",
            camera_policy=CAMERA_POLICY_GRAM,
        )


def _synthetic_source(
    tmp_path: Path,
    *,
    camera_policy: str,
    gram_only_camera: bool = False,
    recorded_policy: str | None = None,
) -> tuple[Path, list[ViewSpec], Path]:
    recorded_policy = camera_policy if recorded_policy is None else recorded_policy
    root = tmp_path / "robi"
    view = ViewSpec("tube_fitting", 1, "Ensenso", "PPF", 10)
    paths = view_paths(root, view)
    for path in (
        paths.cad,
        paths.depth,
        paths.camera,
        paths.annotations,
        paths.predictions,
        paths.view_list,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")
    camera = np.eye(4)
    if gram_only_camera:
        camera[:3, :3] *= 1.000004
    paths.depth_meta.parent.mkdir(parents=True, exist_ok=True)
    paths.depth_meta.write_text(
        json.dumps({"cam_pose": camera.reshape(-1).tolist()}) + "\n",
        encoding="utf-8",
    )
    source = tmp_path / "run"
    shard = shard_dir(source, view)
    shard.mkdir(parents=True)
    candidate_key = f"{view.view_key}|0"
    candidate = {
        "view_key": view.view_key,
        "category": view.category,
        "scene": "1",
        "candidate_index0": "0",
        "candidate_key": candidate_key,
        "valid_transform": "True",
        "eligible": "True",
        "off_image": "False",
        "silhouette_pixels": "2",
        "agreement": "1",
        "nearer": "0",
        "farther": "0",
        "missing": "1",
        "support": "0.5",
        "valid_returns": "1",
    }
    _write_csv(shard / "candidates.csv", [candidate])
    _write_csv(
        shard / "references.csv",
        [{"candidate_key": candidate_key, "view_key": view.view_key, "label_10pct": "True"}],
    )
    (shard / "decisions.json").write_text(
        json.dumps(
            {
                "always_forward": {
                    "empty": False,
                    "winner_key": candidate_key,
                    "winner_score": 0.5,
                    "forwarded": True,
                },
                "support_ge_0.70": {"forwarded": False},
                "agreement_given_valid": {
                    "winner_key": candidate_key,
                    "winner_score": 1.0,
                    "forwarded": True,
                },
                "first_valid_rank_10pct": 1,
                "outcomes": {
                    "10pct": {
                        "always_forward": "correct_handoff",
                        "support_ge_0.70": "avoidable_abstention",
                        "agreement_given_valid": "correct_handoff",
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (shard / "manifest.json").write_text(
        json.dumps(
            {
                "n_predictions": 1,
                "n_valid_predictions": 1,
                "acceptable_10pct": 1,
                "camera_policy": {"name": recorded_policy},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evidence = {
        "silhouette": np.array([[True, True], [False, False]]),
        "agreement": np.array([[True, False], [False, False]]),
        "nearer": np.array([[False, False], [False, False]]),
        "farther": np.array([[False, False], [False, False]]),
        "missing": np.array([[False, True], [False, False]]),
    }
    write_view_cache(
        shard / "evidence.npz",
        [
            encode_candidate_map(
                candidate_key=candidate_key,
                evidence=evidence,
                native_shape=(2, 2),
                valid_transform=True,
            )
        ],
        native_shape=(2, 2),
    )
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
    write_completion_marker(
        shard,
        view_key=view.view_key,
        ppf_policy="oriented",
        diagnostics="lean",
        inputs=hashes,
        camera_policy=recorded_policy,
    )
    return root, [view], source


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
