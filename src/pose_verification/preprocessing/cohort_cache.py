"""Turn one feature cohort into a signed cache, reusing completed steps on resume."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
from pathlib import Path
import time

from pose_verification.datasets.category_plan import CategoryPlan
from pose_verification.preprocessing.bundle import build_bundle, load_bundle, selected_views
from pose_verification.preprocessing.coordinator import execute_plan
from pose_verification.preprocessing.plan import BALANCED, adaptive_task_count, build_plan
from pose_verification.preprocessing.reader import assemble_signed_cache
from pose_verification.preprocessing.storage import IntegrityError, fingerprint, write_json_once

CACHE_FOLDER = "signed_cache"
PREFERRED_TASKS = 128
MAX_KEYS_PER_TASK = 512


def pool_cohort(
    *,
    output_dir: Path,
    cohort_dir: Path,
    source_root: Path,
    camera_policy: str,
    scope_plan: CategoryPlan,
    dispatcher: Callable[[Path, Path], object],
) -> dict[str, object]:
    """Bundle, pool and store one cohort below ``output_dir``.

    The child run resumes only if it was started, whatever the parent command says. The
    coordinator refuses a directory without its stored plan, so nothing partial is
    overwritten.
    """

    output_dir = Path(output_dir)
    bundle_dir, run_dir = output_dir / "bundle", output_dir / "preprocess_run"
    cache_dir, plan_path = output_dir / CACHE_FOLDER, output_dir / "preprocess_plan.json"
    times: dict[str, float | None] = {}
    started = time.perf_counter()
    if (bundle_dir / "bundle.json").is_file():
        times["bundle_s"] = None
    else:
        build_bundle(
            cohort_dir,
            bundle_dir,
            source_root=source_root,
            camera_policy=camera_policy,
            views_per_scene=None,
            scope_plan=scope_plan,
        )
        times["bundle_s"] = time.perf_counter() - started
    bundle = load_bundle(bundle_dir, scope_plan=scope_plan)
    cohort = json.loads((Path(cohort_dir) / "cohort_manifest.json").read_text(encoding="utf-8"))
    if bundle["cohort_fingerprint"] != cohort["fingerprint"]:
        raise IntegrityError("stored evidence bundle belongs to another cohort")
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        n_tasks = adaptive_task_count(
            selected_views(bundle),
            strategy=BALANCED,
            preferred_tasks=PREFERRED_TASKS,
            max_keys_per_task=MAX_KEYS_PER_TASK,
        )
        plan = build_plan(
            bundle,
            strategy=BALANCED,
            n_tasks=n_tasks,
            max_keys_per_task=MAX_KEYS_PER_TASK,
        )
        write_json_once(plan_path, plan)

    if cache_dir.exists() and not run_dir.exists():
        raise IntegrityError("signed cache exists without the preprocessing run that produced it")
    started = time.perf_counter()
    pooling = execute_plan(
        bundle_dir,
        run_dir,
        plan,
        dispatcher(bundle_dir, run_dir),
        resume=run_dir.exists(),
        scope_plan=scope_plan,
    )
    times["pooling_s"] = time.perf_counter() - started
    started = time.perf_counter()
    if (cache_dir / "index.json").is_file():
        times["cache_writing_s"] = None
        _require_cache_content(cache_dir, pooling)
    else:
        assemble_signed_cache(run_dir, cache_dir)
        times["cache_writing_s"] = time.perf_counter() - started
    return {"pooling": pooling, "n_tasks": len(plan["tasks"]), "times": times}


def _require_cache_content(cache_dir: Path, pooling: Mapping[str, object]) -> None:
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    content = [[key, index["identities"][key]["tensor_sha256"]] for key in index["keys"]]
    if fingerprint(content) != pooling["content_fingerprint"]:
        raise IntegrityError("signed cache differs from the validated preprocessing run")
