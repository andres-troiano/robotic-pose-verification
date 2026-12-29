"""Label-free input bundles of verified native evidence maps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import shutil

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, CategoryPlan, ScopeError
from pose_verification.datasets.cohort import cohort_fingerprint, load_cohort_manifest
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.eligibility import candidate_is_fitting_eligible
from pose_verification.evaluation.evidence_cache import (
    CACHE_SCHEMA as EVIDENCE_SCHEMA,
    CODE_CONVENTION,
    STATUS_INVALID,
    STATUS_SCORED,
    CachedCandidateMap,
    counts_from_maps,
    read_view_cache,
    restore_native_maps,
    write_view_cache,
)
from pose_verification.evaluation.shards import SHARD_SCHEMA
from pose_verification.geometry.transforms import PPF_POLICY_ORIENTED, camera_policy_name
from pose_verification.models.spatial_cache import _maps_sha256
from pose_verification.models.spatial_maps import PREPROCESSING_CONTRACT, preprocessing_fingerprint
from pose_verification.preprocessing.storage import (
    IntegrityError,
    fingerprint,
    read_json,
    relative_path,
    write_json_once,
)

BUNDLE_SCHEMA = "evidence_bundle_v1"
BUNDLE_FILE = "bundle.json"
EVIDENCE_FILES = ("evidence.npz", "evidence.json")
COUNT_FIELDS = ("silhouette_pixels", "agreement", "nearer", "farther", "missing")


def _planned_view(view_key: str, plan: CategoryPlan):
    try:
        return plan.parse_view_key(view_key)
    except ValueError as exc:
        raise IntegrityError(f"preprocessing is limited to {plan.scope} views: {view_key}") from exc


def _require_scope(payload: Mapping[str, object], plan: CategoryPlan) -> None:
    try:
        plan.require_record(payload)
    except ScopeError as exc:
        raise IntegrityError(str(exc)) from exc


def _shard_path(source_root: Path, record: Mapping[str, object]) -> Path:
    shard = Path(str(record["shard"]))
    return shard if shard.is_absolute() else Path(source_root) / shard


def _verified_marker(shard: Path, view_key: str, record: Mapping[str, object]) -> dict:
    marker_path = shard / "COMPLETE.json"
    if not marker_path.is_file() or sha256_file(marker_path) != record["outputs_sha256"]:
        raise IntegrityError(f"source completion marker changed for {view_key}")
    marker = read_json(marker_path)
    if (
        marker.get("schema") != SHARD_SCHEMA
        or marker.get("view_key") != view_key
        or marker.get("ppf_policy") != PPF_POLICY_ORIENTED
        or marker.get("inputs") != record.get("inputs")
    ):
        raise IntegrityError(f"source completion marker does not match {view_key}")
    return marker


def _check_source_file(shard: Path, marker: Mapping, name: str) -> None:
    path = shard / name
    if not path.is_file() or sha256_file(path) != marker["outputs"].get(name):
        raise IntegrityError(f"source {name} does not match its completion marker for {marker['view_key']}")


def load_workload(cohort_dir: Path, *, source_root: Path, camera_policy: str,
                  scope_plan: CategoryPlan = DEVELOPMENT_PLAN) -> dict:
    """Inventory the admitted views of one scope using keys and evidence metadata only."""

    cohort_dir = Path(cohort_dir)
    manifest = load_cohort_manifest(cohort_dir, camera_policy=camera_policy)
    _require_scope(manifest, scope_plan)
    policy = camera_policy_name(manifest["camera_policy"])
    admitted = list(manifest["admitted_view_keys"])
    for view_key in admitted:
        _planned_view(view_key, scope_plan)
    sources = read_json(cohort_dir / "view_sources.json")
    fitting = list(read_json(cohort_dir / "fitting_eligible_index.json")["keys"])
    expected = cohort_fingerprint(
        camera_policy=policy,
        admitted_keys=admitted,
        excluded_keys=list(manifest["excluded_view_keys"]),
        fitting_keys=fitting,
        source_hashes={key: str(record["outputs_sha256"]) for key, record in sources.items()},
    )
    if expected != manifest["fingerprint"]:
        raise IntegrityError("cohort fingerprint does not match its recorded inputs")
    if set(sources) != set(admitted) or len(set(admitted)) != len(admitted):
        raise IntegrityError("cohort sources do not match the admitted views")

    rows_by_view: dict[str, list[dict[str, str]]] = {key: [] for key in admitted}
    for row in read_csv(cohort_dir / "candidates.csv"):
        if row["view_key"] not in rows_by_view:
            raise IntegrityError(f"candidate outside the admitted views: {row['candidate_key']}")
        rows_by_view[row["view_key"]].append(row)

    views = []
    eligible_all: list[str] = []
    for view_key in admitted:
        spec = _planned_view(view_key, scope_plan)
        shard = _shard_path(source_root, sources[view_key])
        marker = _verified_marker(shard, view_key, sources[view_key])
        _check_source_file(shard, marker, "evidence.json")
        index = read_json(shard / "evidence.json")
        if index.get("schema") != EVIDENCE_SCHEMA or index.get("code_convention") != CODE_CONVENTION:
            raise IntegrityError(f"unexpected evidence index for {view_key}")
        status = {item["candidate_key"]: item["status"] for item in index["candidates"]}
        rows = rows_by_view[view_key]
        if len(status) != len(index["candidates"]) or set(status) != {r["candidate_key"] for r in rows}:
            raise IntegrityError(f"evidence keys differ from the ledger for {view_key}")
        eligible, placeholders = [], []
        for row in rows:
            key = row["candidate_key"]
            if not key.startswith(view_key + "|"):
                raise IntegrityError(f"candidate key {key} does not belong to {view_key}")
            if (row["valid_transform"] != "True") != (status[key] == STATUS_INVALID):
                raise IntegrityError(f"transform status mismatch for {key}")
            if candidate_is_fitting_eligible(row, status[key]):
                eligible.append(key)
            else:
                placeholders.append({"candidate_key": key, "status": status[key]})
        eligible_all.extend(eligible)
        views.append(
            {
                "view_key": view_key,
                "category": spec.category,
                "scene": spec.scene,
                "n_proposals": len(rows),
                "n_eligible": len(eligible),
                "placeholders": placeholders,
                "eligible_keys": eligible,
            }
        )
    if eligible_all != fitting:
        raise IntegrityError("eligible keys do not match the cohort fitting index")
    return {
        "cohort_fingerprint": manifest["fingerprint"],
        "camera_policy": policy,
        "views": views,
    }


def select_views(workload: Mapping, *, views_per_scene: int | None) -> list[str]:
    """Select whole views spanning proposal counts in every scene, plus edge views.

    ``None`` selects every admitted view. The result keeps cohort order.
    """

    views = workload["views"]
    if views_per_scene is None:
        return [view["view_key"] for view in views]
    if views_per_scene < 1:
        raise ValueError("views_per_scene must be positive")
    chosen = {v["view_key"] for v in views if v["n_proposals"] == 0 or v["placeholders"]}
    scenes: dict[tuple[str, int], list[Mapping]] = {}
    for view in views:
        if view["view_key"] not in chosen:
            scenes.setdefault((view["category"], view["scene"]), []).append(view)
    for members in scenes.values():
        ranked = sorted(members, key=lambda v: (v["n_eligible"], v["view_key"]))
        count = min(views_per_scene, len(ranked))
        if count == 1:
            positions = [len(ranked) // 2]
        else:
            positions = [round(i * (len(ranked) - 1) / (count - 1)) for i in range(count)]
        chosen.update(ranked[i]["view_key"] for i in positions)
    return [v["view_key"] for v in views if v["view_key"] in chosen]


def _evidence_record(bundle_dir: Path, position: int, view_key: str, maps: list[CachedCandidateMap],
                     candidates: list[dict]) -> dict:
    folder = f"views/{position:05d}"
    target = bundle_dir / folder / "evidence.npz"
    native = (maps[0].native_height, maps[0].native_width)
    write_view_cache(target, maps, native_shape=native)
    return {
        "view_key": view_key,
        "evidence": f"{folder}/evidence.npz",
        "files": {name: sha256_file(bundle_dir / folder / name) for name in EVIDENCE_FILES},
        "native_shape": list(native),
        "candidates": candidates,
    }


def write_bundle(bundle_dir: Path, *, cohort_id: str, camera_policy: str, ledger: Sequence[Mapping],
                 evidence: Mapping[str, list[CachedCandidateMap]], selection: Mapping,
                 scope_plan: CategoryPlan = DEVELOPMENT_PLAN) -> dict:
    """Write a bundle from already verified eligible maps keyed by view."""

    bundle_dir = Path(bundle_dir)
    if bundle_dir.exists():
        raise IntegrityError(f"refusing to overwrite bundle {bundle_dir}")
    staging = bundle_dir.with_name(bundle_dir.name + ".staging")
    if staging.exists():
        raise IntegrityError(f"unfinished bundle staging exists: {staging}")
    staging.mkdir(parents=True)
    try:
        views = []
        for entry in ledger:
            _planned_view(entry["view_key"], scope_plan)
            if not entry["selected"]:
                continue
            maps = list(evidence.get(entry["view_key"], []))
            if len(maps) != entry["n_eligible"]:
                raise IntegrityError(f"evidence count mismatch for {entry['view_key']}")
            if not maps:
                continue
            candidates = []
            for item in maps:
                if item.status != STATUS_SCORED or item.crop is None:
                    raise IntegrityError(f"bundle accepts only scored evidence: {item.candidate_key}")
                candidates.append(
                    {
                        "candidate_key": item.candidate_key,
                        "origin": [item.origin_row, item.origin_col],
                        "crop_shape": list(item.crop.shape),
                        "native_sha256": _maps_sha256(restore_native_maps(item)),
                    }
                )
            views.append(_evidence_record(staging, len(views), entry["view_key"], maps, candidates))
        body = {
            "schema": BUNDLE_SCHEMA,
            **scope_plan.record,
            "cohort_fingerprint": cohort_id,
            "camera_policy": camera_policy,
            "preprocessing": PREPROCESSING_CONTRACT,
            "preprocessing_fingerprint": preprocessing_fingerprint(),
            "evidence_schema": EVIDENCE_SCHEMA,
            "code_convention": CODE_CONVENTION,
            "selection": dict(selection),
            "ledger": [dict(entry) for entry in ledger],
            "views": views,
            "keys": [c["candidate_key"] for v in views for c in v["candidates"]],
        }
        bundle = {**body, "fingerprint": fingerprint(body)}
        write_json_once(staging / BUNDLE_FILE, bundle)
        staging.rename(bundle_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return bundle


def build_bundle(cohort_dir: Path, bundle_dir: Path, *, source_root: Path, camera_policy: str,
                 views_per_scene: int | None, scope_plan: CategoryPlan = DEVELOPMENT_PLAN) -> dict:
    """Verify selected evidence and write a minimal private bundle."""

    cohort_dir = Path(cohort_dir)
    workload = load_workload(cohort_dir, source_root=source_root, camera_policy=camera_policy,
                             scope_plan=scope_plan)
    selected = set(select_views(workload, views_per_scene=views_per_scene))
    sources = read_json(cohort_dir / "view_sources.json")
    rows = {
        row["candidate_key"]: row
        for row in read_csv(cohort_dir / "candidates.csv")
        if row["view_key"] in selected
    }
    ledger, evidence = [], {}
    for view in workload["views"]:
        view_key = view["view_key"]
        entry = {k: v for k, v in view.items() if k != "eligible_keys"}
        entry["selected"] = view_key in selected
        ledger.append(entry)
        if not entry["selected"]:
            continue
        shard = _shard_path(source_root, sources[view_key])
        marker = _verified_marker(shard, view_key, sources[view_key])
        _check_source_file(shard, marker, "evidence.npz")
        cached = {item.candidate_key: item for item in read_view_cache(shard / "evidence.npz")}
        maps = []
        for key in view["eligible_keys"]:
            item = cached[key]
            counts = counts_from_maps(restore_native_maps(item))
            if any(counts[name] != int(rows[key][name]) for name in COUNT_FIELDS):
                raise IntegrityError(f"cached counts for {key} differ from the ledger")
            maps.append(item)
        evidence[view_key] = maps
    selection = {
        "rule": "all admitted views" if views_per_scene is None else (
            "evenly spaced proposal-count ranks per category and scene, plus empty and placeholder views"
        ),
        "views_per_scene": views_per_scene,
    }
    return write_bundle(
        bundle_dir,
        cohort_id=workload["cohort_fingerprint"],
        camera_policy=workload["camera_policy"],
        ledger=ledger,
        evidence=evidence,
        selection=selection,
        scope_plan=scope_plan,
    )


def bundle_files(bundle: Mapping) -> list[str]:
    """Return the allowlist of files that make up a bundle."""

    files = [BUNDLE_FILE]
    for view in bundle["views"]:
        folder = Path(view["evidence"]).parent
        files.extend(str(folder / name) for name in EVIDENCE_FILES)
    return files


def load_bundle(bundle_dir: Path, *, verify_files: bool = True,
                scope_plan: CategoryPlan = DEVELOPMENT_PLAN) -> dict:
    """Read a bundle of the expected scope. The bundle cannot choose its own scope."""

    bundle_dir = Path(bundle_dir)
    bundle = read_json(bundle_dir / BUNDLE_FILE)
    if bundle.get("schema") != BUNDLE_SCHEMA:
        raise IntegrityError("unexpected evidence bundle schema")
    body = {k: v for k, v in bundle.items() if k != "fingerprint"}
    if fingerprint(body) != bundle.get("fingerprint"):
        raise IntegrityError("evidence bundle fingerprint mismatch")
    if bundle["preprocessing_fingerprint"] != preprocessing_fingerprint():
        raise IntegrityError("evidence bundle preprocessing fingerprint is stale")
    if bundle["code_convention"] != CODE_CONVENTION or bundle["evidence_schema"] != EVIDENCE_SCHEMA:
        raise IntegrityError("evidence bundle uses another evidence encoding")
    _require_scope(bundle, scope_plan)
    selected = {}
    for entry in bundle["ledger"]:
        _planned_view(entry["view_key"], scope_plan)
        if entry["selected"]:
            selected[entry["view_key"]] = entry
    keys = [c["candidate_key"] for v in bundle["views"] for c in v["candidates"]]
    if keys != bundle["keys"] or len(set(keys)) != len(keys):
        raise IntegrityError("evidence bundle keys are inconsistent")
    with_evidence = {v["view_key"]: len(v["candidates"]) for v in bundle["views"]}
    if with_evidence != {k: e["n_eligible"] for k, e in selected.items() if e["n_eligible"]}:
        raise IntegrityError("evidence bundle views do not match the ledger")
    if verify_files:
        present = set()
        for path in bundle_dir.rglob("*"):
            if path.is_symlink():
                raise IntegrityError(f"symlink in evidence bundle: {path.name}")
            if path.is_file():
                present.add(path.relative_to(bundle_dir).as_posix())
        if present != set(bundle_files(bundle)):
            raise IntegrityError("evidence bundle files differ from the allowlist")
        for view in bundle["views"]:
            verify_view_files(bundle_dir, view)
    return bundle


def verify_view_files(bundle_dir: Path, view: Mapping) -> Path:
    path = relative_path(bundle_dir, view["evidence"])
    for name in EVIDENCE_FILES:
        target = path.with_name(name)
        if not target.is_file() or sha256_file(target) != view["files"][name]:
            raise IntegrityError(f"evidence file mismatch for {view['view_key']}: {name}")
    return path


def selected_views(bundle: Mapping) -> list[dict]:
    return [entry for entry in bundle["ledger"] if entry["selected"]]
