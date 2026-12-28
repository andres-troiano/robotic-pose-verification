"""Resumable lean reconstruction of every listed development view."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time

from pose_verification.cli.reconstruct_view import reconstruct_observation
from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import (
    development_view_inventory,
    listed_development_inventory,
    shard_dir,
    smoke_additional_views,
    view_paths,
)
from pose_verification.datasets.robi_scene import (
    load_camera_pose_only,
    load_pose_table,
    view_list_labels,
)
from pose_verification.evaluation.shards import (
    input_hashes,
    shard_is_complete,
    shard_is_excluded,
    write_completion_marker,
    write_exclusion_marker,
)
from pose_verification.geometry.camera import load_camera_yaml
from pose_verification.geometry.mesh import load_stl_mm
from pose_verification.geometry.transforms import (
    CAMERA_POLICIES,
    CAMERA_POLICY_STRICT,
    PPF_POLICY_ORIENTED,
    camera_policy_record,
    check_camera_transform,
)

M14_REFERENCE = Path("artifacts/geometry/performance/development_views")
EXPECTED_INVENTORY = {
    "tube_fitting": {"views": 696, "proposals": 18938, "empty_lists": 0},
    "zigzag": {"views": 696, "proposals": 8739, "empty_lists": 2},
    "total_views": 1392,
    "total_proposals": 27677,
    "total_empty_lists": 2,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct all listed development views without the pilot CSV."
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--reference-dir", type=Path, default=M14_REFERENCE)
    parser.add_argument(
        "--camera-policy",
        choices=CAMERA_POLICIES,
        default=CAMERA_POLICY_STRICT,
    )
    parser.add_argument(
        "--view-key",
        action="append",
        default=None,
        help="Score only the named listed views. Repeat to select several keys.",
    )
    args = parser.parse_args(argv)

    output_dir = args.output_dir
    existing = (
        [path.name for path in output_dir.iterdir() if path.name != "pre_score_inventory.json"]
        if output_dir.exists()
        else []
    )
    if existing and not args.resume:
        print(
            f"refusing to overwrite existing run outputs: {output_dir}; pass --resume",
            file=sys.stderr,
        )
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    started = time.perf_counter()

    inventory = listed_development_inventory(args.root)
    _log(log_path, f"listed views: {len(inventory)}")
    (output_dir / "inventory.json").write_text(
        json.dumps([view.view_key for view in inventory], indent=2) + "\n",
        encoding="utf-8",
    )
    audit = _audit_inventory(args.root, inventory)
    (output_dir / "input_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    if audit["missing"] or audit["corrupt"] or audit["duplicate_keys"] or audit["empty_files"]:
        _log(log_path, "input audit failed")
        print(json.dumps({k: audit[k] for k in ("missing", "corrupt", "empty_files", "duplicate_keys")}, indent=2), file=sys.stderr)
        return 1
    reconciliation = _reconcile_expected_inventory(args.root, inventory, audit)
    (output_dir / "inventory_reconciliation.json").write_text(
        json.dumps(reconciliation, indent=2) + "\n",
        encoding="utf-8",
    )
    _log(log_path, json.dumps(reconciliation))
    if reconciliation["inconsistent"]:
        print("listed inventory does not match the development reconciliation checks", file=sys.stderr)
        return 1
    run_manifest = {
        "schema": "development_run_v1",
        "ppf_policy": PPF_POLICY_ORIENTED,
        "camera_policy": camera_policy_record(args.camera_policy),
        "diagnostics": "lean",
        "tie_break_seed": 17,
        "n_views": len(inventory),
        "input_audit_sha256": sha256_file(output_dir / "input_audit.json"),
        "inventory_sha256": sha256_file(output_dir / "inventory.json"),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    additional = smoke_additional_views(inventory)
    smoke_keys = [view.view_key for view in development_view_inventory()] + [
        view.view_key for view in additional
    ]
    smoke_path = output_dir / "smoke_views.json"
    if smoke_path.is_file() and args.resume:
        stored = json.loads(smoke_path.read_text(encoding="utf-8"))
        if stored["additional"] != [view.view_key for view in additional]:
            print("stored smoke selection does not match the deterministic rule", file=sys.stderr)
            return 1
    else:
        smoke_path.write_text(
            json.dumps(
                {
                    "pilot_view_10": [view.view_key for view in development_view_inventory()],
                    "additional": [view.view_key for view in additional],
                    "rule": "cycle low, middle, high in the ordered non-10 list by scene",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _log(log_path, "persisted smoke selection before scoring")

    meshes = {
        "Tube_fitting.stl": load_stl_mm(args.root / "cad" / "Tube_fitting.stl"),
        "Zigzag.stl": load_stl_mm(args.root / "cad" / "Zigzag.stl"),
    }
    intrinsics = load_camera_yaml(args.root / "toolkit" / "cam" / "Ensenso_DEPTH.yml")
    annotation_cache: dict[tuple[str, int], list] = {}
    view_list_cache: dict[tuple[str, int], set[str]] = {}

    smoke_set = set(smoke_keys)
    ordered = [view for view in inventory if view.view_key in smoke_set] + [
        view for view in inventory if view.view_key not in smoke_set
    ]
    if args.smoke_only:
        ordered = [view for view in ordered if view.view_key in smoke_set]
    selected_keys = None if not args.view_key else set(args.view_key)
    if selected_keys is not None:
        unknown = sorted(selected_keys - {view.view_key for view in inventory})
        if unknown:
            print(f"unknown view keys: {unknown}", file=sys.stderr)
            return 1
        ordered = [view for view in inventory if view.view_key in selected_keys]

    completed = 0
    skipped = 0
    excluded = 0
    exclusions: list[dict[str, object]] = []
    for view in ordered:
        shard = shard_dir(output_dir, view)
        paths = view_paths(args.root, view)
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
        if args.resume and shard_is_complete(
            shard,
            view_key=view.view_key,
            ppf_policy=PPF_POLICY_ORIENTED,
            diagnostics="lean",
            inputs=hashes,
            camera_policy=args.camera_policy,
        ):
            skipped += 1
            completed += 1
        elif args.resume and shard_is_excluded(
            shard, view_key=view.view_key, inputs=hashes
        ):
            skipped += 1
            excluded += 1
            exclusions.append(json.loads((shard / "EXCLUDED.json").read_text(encoding="utf-8")))
        else:
            if shard.exists():
                shutil.rmtree(shard)
            camera_check = check_camera_transform(
                load_camera_pose_only(paths.depth_meta), args.camera_policy
            )
            if not camera_check.valid:
                marker = write_exclusion_marker(
                    shard,
                    view_key=view.view_key,
                    reason="invalid_camera",
                    details=camera_check.__dict__,
                    inputs=hashes,
                )
                exclusions.append(marker)
                excluded += 1
                _log(
                    log_path,
                    f"excluded {view.view_key} invalid camera {camera_check.reasons}",
                )
                continue
            scene_key = (view.category, view.scene)
            if scene_key not in annotation_cache:
                annotation_cache[scene_key] = load_pose_table(paths.annotations)
                view_list_cache[scene_key] = view_list_labels(paths.view_list)
            reconstruct_observation(
                cad_path=paths.cad,
                depth_path=paths.depth,
                depth_meta_path=paths.depth_meta,
                camera_path=paths.camera,
                annotation_path=paths.annotations,
                prediction_path=paths.predictions,
                view_list_path=paths.view_list,
                output_dir=shard,
                category=view.category,
                scene=view.scene,
                sensor=view.sensor,
                generator=view.generator,
                view=view.view,
                diagnostics="lean",
                ppf_policy=PPF_POLICY_ORIENTED,
                mesh=meshes[view.spec.cad_name],
                intrinsics=intrinsics,
                annotations_world=annotation_cache[scene_key],
                view_listed=f"view_{view.view}" in view_list_cache[scene_key],
                cache_evidence=True,
                camera_policy=args.camera_policy,
            )
            write_completion_marker(
                shard,
                view_key=view.view_key,
                ppf_policy=PPF_POLICY_ORIENTED,
                diagnostics="lean",
                inputs=hashes,
                camera_policy=args.camera_policy,
            )
            completed += 1
            _log(log_path, f"completed {view.view_key} ({completed}/{len(ordered)})")
        if selected_keys is not None:
            continue
        smoke_complete = all(
            (shard_dir(output_dir, smoke_view) / "COMPLETE.json").is_file()
            or (shard_dir(output_dir, smoke_view) / "EXCLUDED.json").is_file()
            for smoke_view in inventory
            if smoke_view.view_key in smoke_set
        )
        if smoke_complete and not (output_dir / "pilot_view_comparison.json").is_file():
            comparison = _compare_pilot_views(output_dir, args.reference_dir)
            (output_dir / "pilot_view_comparison.json").write_text(
                json.dumps(comparison, indent=2) + "\n",
                encoding="utf-8",
            )
            if comparison["mismatches"] or comparison.get("expected_mismatches"):
                _log(log_path, "pilot view comparison failed; stopping before remaining views")
                print(json.dumps(comparison, indent=2), file=sys.stderr)
                return 1
            _log(log_path, "smoke checks passed; continuing remaining views")
        elif (
            not args.smoke_only
            and smoke_complete
            and view.view_key not in smoke_set
        ):
            stored = json.loads(
                (output_dir / "pilot_view_comparison.json").read_text(encoding="utf-8")
            )
            if stored.get("n_mismatches") or stored.get("expected_mismatches"):
                print("stored smoke comparison is not clean; refusing remaining views", file=sys.stderr)
                return 1

    if selected_keys is None and (
        args.smoke_only or not (output_dir / "pilot_view_comparison.json").is_file()
    ):
        comparison = _compare_pilot_views(output_dir, args.reference_dir)
        (output_dir / "pilot_view_comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n",
            encoding="utf-8",
        )
        if comparison["mismatches"] or comparison.get("expected_mismatches"):
            print(json.dumps(comparison, indent=2), file=sys.stderr)
            return 1

    if selected_keys is not None:
        scored_inventory = [view for view in inventory if view.view_key in selected_keys]
    elif not args.smoke_only:
        scored_inventory = inventory
    else:
        scored_inventory = [
            view for view in inventory if view.view_key in smoke_set
        ]
    scored_inventory = [
        view
        for view in scored_inventory
        if (shard_dir(output_dir, view) / "COMPLETE.json").is_file()
    ]
    _combine_ledgers(output_dir, scored_inventory)
    exclusion_payload = {
        "n_excluded": len(exclusions),
        "views": exclusions,
    }
    (output_dir / "exclusions.json").write_text(
        json.dumps(exclusion_payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    runtime = {
        "views_requested": len(ordered),
        "views_completed": completed,
        "views_skipped": skipped,
        "views_excluded": excluded,
        "runtime_s": time.perf_counter() - started,
        "smoke_only": args.smoke_only,
    }
    (output_dir / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    _log(log_path, f"wrote combined ledgers in {runtime['runtime_s']:.1f}s")
    print(f"wrote {output_dir}")
    return 0


def _compare_pilot_views(output_dir: Path, reference_dir: Path) -> dict[str, object]:
    mismatches: list[dict[str, object]] = []
    if not (reference_dir / "candidates.csv").is_file():
        return {"mismatches": [{"reason": f"missing reference {reference_dir}"}]}
    ref_candidates = {
        row["candidate_key"]: row
        for row in csv.DictReader((reference_dir / "candidates.csv").open(encoding="utf-8"))
    }
    ref_references = {
        row["candidate_key"]: row
        for row in csv.DictReader((reference_dir / "references.csv").open(encoding="utf-8"))
    }
    ref_views = {
        row["view_key"]: row
        for row in csv.DictReader((reference_dir / "views.csv").open(encoding="utf-8"))
    }
    fields = [
        "valid_transform",
        "eligible",
        "silhouette_pixels",
        "agreement",
        "nearer",
        "farther",
        "missing",
        "support",
        "unit_determinant_flag",
    ]
    n_rows = 0
    flags = 0
    for view in development_view_inventory():
        shard = shard_dir(output_dir, view)
        if not (shard / "COMPLETE.json").is_file():
            mismatches.append({"view_key": view.view_key, "reason": "incomplete pilot shard"})
            continue
        candidates = list(csv.DictReader((shard / "candidates.csv").open(encoding="utf-8")))
        references = {
            row["candidate_key"]: row
            for row in csv.DictReader((shard / "references.csv").open(encoding="utf-8"))
        }
        decisions = json.loads((shard / "decisions.json").read_text(encoding="utf-8"))
        n_rows += len(candidates)
        for row in candidates:
            if row.get("unit_determinant_flag") == "True":
                flags += 1
            reference = ref_candidates.get(row["candidate_key"])
            if reference is None:
                mismatches.append({"candidate_key": row["candidate_key"], "reason": "missing reference row"})
                continue
            for field in fields:
                if str(row.get(field, "")) != str(reference.get(field, "")):
                    mismatches.append(
                        {
                            "candidate_key": row["candidate_key"],
                            "field": field,
                            "run": row.get(field),
                            "reference": reference.get(field),
                        }
                    )
            ref_label = ref_references[row["candidate_key"]]
            run_label = references[row["candidate_key"]]
            for field in ("label_2mm", "label_5pct", "label_10pct", "label_15pct", "max_displacement_sym_mm"):
                if str(run_label.get(field, "")) != str(ref_label.get(field, "")):
                    mismatches.append(
                        {
                            "candidate_key": row["candidate_key"],
                            "field": field,
                            "run": run_label.get(field),
                            "reference": ref_label.get(field),
                        }
                    )
        ref_view = ref_views[view.view_key]
        if decisions["always_forward"]["winner_key"] != ref_view["always_forward_winner"]:
            mismatches.append({"view_key": view.view_key, "field": "always_forward_winner"})
        if str(decisions["support_ge_0.70"]["forwarded"]) != str(ref_view["support_ge_0.70_forwarded"]):
            mismatches.append({"view_key": view.view_key, "field": "support_ge_0.70_forwarded"})
        if decisions["agreement_given_valid"]["winner_key"] != ref_view["agreement_given_valid_winner"]:
            mismatches.append({"view_key": view.view_key, "field": "agreement_given_valid_winner"})
    expected_mismatches = []
    if n_rows != 420:
        expected_mismatches.append({"field": "n_run_rows", "run": n_rows, "expected": 420})
    if flags != 1:
        expected_mismatches.append({"field": "determinant_flags", "run": flags, "expected": 1})
    acceptable = 0
    as_correct = 0
    av_correct = 0
    cutoff_correct = 0
    cutoff_incorrect = 0
    cutoff_avoidable = 0
    for view in development_view_inventory():
        shard = shard_dir(output_dir, view)
        if not (shard / "manifest.json").is_file():
            continue
        manifest = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
        acceptable += int(manifest["acceptable_10pct"])
        decisions = json.loads((shard / "decisions.json").read_text(encoding="utf-8"))
        outcomes = decisions["outcomes"]["10pct"]
        if outcomes["always_forward"] == "correct_handoff":
            as_correct += 1
        if outcomes["agreement_given_valid"] == "correct_handoff":
            av_correct += 1
        if outcomes["support_ge_0.70"] == "correct_handoff":
            cutoff_correct += 1
        if outcomes["support_ge_0.70"] in {
            "incorrect_handoff_valid_alternative",
            "incorrect_handoff_no_valid_option",
        }:
            cutoff_incorrect += 1
        if outcomes["support_ge_0.70"] == "avoidable_abstention":
            cutoff_avoidable += 1
    expected = {
        "acceptable_10pct": (acceptable, 72),
        "always_forward_correct": (as_correct, 15),
        "agreement_given_valid_correct": (av_correct, 17),
        "support_ge_0.70_correct": (cutoff_correct, 11),
        "support_ge_0.70_incorrect": (cutoff_incorrect, 1),
        "support_ge_0.70_avoidable": (cutoff_avoidable, 6),
    }
    for field, (run_value, expected_value) in expected.items():
        if run_value != expected_value:
            expected_mismatches.append(
                {"field": field, "run": run_value, "expected": expected_value}
            )
    return {
        "n_reference_rows": len(ref_candidates),
        "n_run_rows": n_rows,
        "determinant_flags": flags,
        "acceptable_10pct": acceptable,
        "always_forward_correct": as_correct,
        "agreement_given_valid_correct": av_correct,
        "support_ge_0.70_correct": cutoff_correct,
        "support_ge_0.70_incorrect": cutoff_incorrect,
        "support_ge_0.70_avoidable": cutoff_avoidable,
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
        "expected_mismatches": expected_mismatches,
    }


def _reconcile_expected_inventory(root: Path, inventory, audit) -> dict[str, object]:
    by_category = {}
    inconsistent = []
    total_proposals = 0
    for category in ("tube_fitting", "zigzag"):
        views = [view for view in inventory if view.category == category]
        empty = [
            key
            for key in audit["empty_prediction_lists"]
            if key.startswith(f"{category}|")
        ]
        proposals = 0
        for view in views:
            payload = json.loads(
                view_paths(root, view).predictions.read_text(encoding="utf-8")
            )
            proposals += len(payload)
        total_proposals += proposals
        expected = EXPECTED_INVENTORY[category]
        record = {
            "views": len(views),
            "empty_lists": len(empty),
            "proposals": proposals,
        }
        by_category[category] = record
        for field, expected_value in expected.items():
            if record[field] != expected_value:
                inconsistent.append(
                    {
                        "category": category,
                        "field": field,
                        "run": record[field],
                        "expected": expected_value,
                    }
                )
    if len(inventory) != EXPECTED_INVENTORY["total_views"]:
        inconsistent.append(
            {
                "field": "total_views",
                "run": len(inventory),
                "expected": EXPECTED_INVENTORY["total_views"],
            }
        )
    if total_proposals != EXPECTED_INVENTORY["total_proposals"]:
        inconsistent.append(
            {
                "field": "total_proposals",
                "run": total_proposals,
                "expected": EXPECTED_INVENTORY["total_proposals"],
            }
        )
    if len(audit["empty_prediction_lists"]) != EXPECTED_INVENTORY["total_empty_lists"]:
        inconsistent.append(
            {
                "field": "total_empty_lists",
                "run": len(audit["empty_prediction_lists"]),
                "expected": EXPECTED_INVENTORY["total_empty_lists"],
            }
        )
    return {
        "by_category": by_category,
        "listed_views": len(inventory),
        "proposals": total_proposals,
        "empty_prediction_lists": audit["empty_prediction_lists"],
        "expected": EXPECTED_INVENTORY,
        "inconsistent": inconsistent,
    }


def _combine_ledgers(output_dir: Path, inventory) -> None:
    candidate_rows: list[dict] = []
    reference_rows: list[dict] = []
    view_rows: list[dict] = []
    seen_candidates: set[str] = set()
    seen_views: set[str] = set()
    for view in inventory:
        shard = shard_dir(output_dir, view)
        if not (shard / "COMPLETE.json").is_file():
            raise RuntimeError(f"cannot combine incomplete shard {view.view_key}")
        candidates = _read_csv(shard / "candidates.csv")
        references = _read_csv(shard / "references.csv")
        decisions = json.loads((shard / "decisions.json").read_text(encoding="utf-8"))
        manifest = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
        if view.view_key in seen_views:
            raise RuntimeError(f"duplicate view {view.view_key}")
        seen_views.add(view.view_key)
        for row in candidates:
            if row["candidate_key"] in seen_candidates:
                raise RuntimeError(f"duplicate candidate {row['candidate_key']}")
            seen_candidates.add(row["candidate_key"])
            candidate_rows.append(row)
        reference_rows.extend(references)
        view_row = {
            "view_key": view.view_key,
            "category": view.category,
            "scene": view.scene,
            "view": view.view,
            "n_candidates": manifest["n_predictions"],
            "n_valid_predictions": manifest["n_valid_predictions"],
            "empty": decisions["always_forward"]["empty"],
            "always_forward_winner": decisions["always_forward"]["winner_key"] or "",
            "always_forward_score": decisions["always_forward"]["winner_score"]
            if decisions["always_forward"]["winner_score"] is not None
            else "",
            "always_forward_forwarded": decisions["always_forward"]["forwarded"],
            "support_ge_0.70_forwarded": decisions["support_ge_0.70"]["forwarded"],
            "agreement_given_valid_winner": decisions["agreement_given_valid"]["winner_key"] or "",
            "agreement_given_valid_score": decisions["agreement_given_valid"]["winner_score"]
            if decisions["agreement_given_valid"]["winner_score"] is not None
            else "",
            "agreement_given_valid_forwarded": decisions["agreement_given_valid"]["forwarded"],
            "first_valid_rank_10pct": decisions.get("first_valid_rank_10pct") or "",
            "acceptable_10pct": manifest["acceptable_10pct"],
        }
        for tolerance, policies in decisions["outcomes"].items():
            for policy, outcome in policies.items():
                view_row[f"{policy}_outcome_{tolerance}"] = outcome
        view_rows.append(view_row)
    _write_csv(output_dir / "candidates.csv", candidate_rows)
    _write_csv(output_dir / "references.csv", reference_rows)
    _write_csv(output_dir / "views.csv", view_rows)


def _audit_inventory(root: Path, inventory) -> dict[str, object]:
    missing: list[str] = []
    corrupt: list[str] = []
    empty: list[str] = []
    keys = [view.view_key for view in inventory]
    duplicate_keys = sorted({key for key in keys if keys.count(key) > 1})
    records = []
    for view in inventory:
        paths = view_paths(root, view)
        required = {
            "cad": paths.cad,
            "depth": paths.depth,
            "depth_meta": paths.depth_meta,
            "camera": paths.camera,
            "annotations": paths.annotations,
            "predictions": paths.predictions,
            "view_list": paths.view_list,
        }
        status = {"view_key": view.view_key, "files": {}}
        for name, path in required.items():
            if not path.is_file():
                missing.append(f"{view.view_key}:{name}:{path}")
                status["files"][name] = "missing"
                continue
            if path.stat().st_size == 0:
                empty.append(f"{view.view_key}:{name}:{path}")
                status["files"][name] = "empty"
                continue
            try:
                if path.suffix == ".json":
                    text = path.read_text(encoding="utf-8")
                    if name == "depth_meta":
                        json.loads(text.splitlines()[0])
                    else:
                        json.loads(text)
                elif path.suffix == ".png":
                    if path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("not a PNG")
                status["files"][name] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            except Exception as exc:  # noqa: BLE001
                corrupt.append(f"{view.view_key}:{name}:{exc}")
                status["files"][name] = f"corrupt:{exc}"
        records.append(status)
    empty_predictions = []
    for view in inventory:
        path = view_paths(root, view).predictions
        if path.is_file() and path.stat().st_size > 0:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload == {}:
                empty_predictions.append(view.view_key)
    return {
        "n_views": len(inventory),
        "missing": missing,
        "corrupt": corrupt,
        "empty_files": empty,
        "duplicate_keys": duplicate_keys,
        "empty_prediction_lists": empty_predictions,
        "views": records,
    }


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
    print(message, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
