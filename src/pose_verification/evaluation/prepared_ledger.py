"""Check a stored feature cohort row by row and turn it into a label-free cohort.

The proposal ledger must equal the rows of its shards, and every count, flag and key must
follow from the others. No label, outcome or ranking is read or computed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pose_verification.datasets.category_plan import CategoryPlan
from pose_verification.datasets.cohort import cohort_fingerprint
from pose_verification.datasets.robi_inventory import ViewSpec, shard_dir
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.eligibility import fitting_eligible_keys
from pose_verification.evaluation.evidence_cache import (
    STATUS_INVALID,
    STATUS_OFF_IMAGE,
    STATUS_SCORED,
)
from pose_verification.evaluation.feature_store import FULL_COVERAGE, require_cohort_sources
from pose_verification.geometry.transforms import CAMERA_POLICY_GRAM
from pose_verification.models.features import fraction_features
from pose_verification.preprocessing.storage import IntegrityError, read_json
from pose_verification.protocol.folds import Candidate, Cohort, View

LEDGER_FIELDS = (
    "view_key",
    "category",
    "scene",
    "candidate_index0",
    "candidate_key",
    "valid_transform",
    "transform_reasons",
    "unit_determinant_flag",
    "score_defined",
    "off_image",
    "zero_valid_returns",
    "silhouette_pixels",
    "agreement",
    "nearer",
    "farther",
    "missing",
    "valid_returns",
    "coverage",
    "agreement_given_valid",
    "farther_given_valid",
    "support",
    "eligible",
    "fitting_eligible",
    "skipped_nonpositive_triangles",
    "cache_status",
)
COUNT_FIELDS = ("silhouette_pixels", "agreement", "nearer", "farther", "missing", "valid_returns")


@dataclass(frozen=True)
class PreparedLedger:
    """Checked rows of one run, in inventory order. Excluded views have no rows."""

    views: tuple[ViewSpec, ...]
    excluded: tuple[str, ...]
    rows: tuple[Mapping[str, str], ...]
    eligible_keys: tuple[str, ...]
    fingerprint: str

    def census(self, category: str) -> dict[str, int]:
        """Count admitted material only. An excluded view has no counted proposal."""

        views = [view for view in self.views if view.category == category]
        rows = [row for row in self.rows if row["category"] == category]
        excluded = [key for key in self.excluded if key.startswith(f"{category}|")]
        return {
            "scenes": len({view.scene for view in views}),
            "listed_views": len(views) + len(excluded),
            "excluded_views": len(excluded),
            "proposals": len(rows),
            "empty_lists": len(views) - len({row["view_key"] for row in rows}),
            "invalid": sum(row["valid_transform"] != "True" for row in rows),
            "off_image": sum(row["off_image"] == "True" for row in rows),
            "eligible": sum(row["fitting_eligible"] == "True" for row in rows),
        }


def read_prepared_ledger(
    run_dir: Path,
    inventory: Sequence[ViewSpec],
    renderer: Mapping[str, str],
    plan: CategoryPlan,
) -> PreparedLedger:
    """Read one complete run and require its cohort to be exactly what its shards hold."""

    cohort_dir, shards = Path(run_dir) / "cohort", Path(run_dir) / "shards"
    require_cohort_sources(cohort_dir, shards, inventory, renderer, plan=plan)
    manifest = read_json(cohort_dir / "cohort_manifest.json")
    if manifest.get("coverage") != FULL_COVERAGE or manifest.get("labels_present") is not False:
        raise IntegrityError("prepared cohort is bounded or is not free of labels")
    sources = read_json(cohort_dir / "view_sources.json")
    admitted = tuple(view for view in inventory if view.view_key in sources)
    excluded = tuple(view.view_key for view in inventory if view.view_key not in sources)
    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for view in admitted:
        shard = shard_dir(shards, view)
        if Path(str(sources[view.view_key]["shard"])).resolve() != shard.resolve():
            raise IntegrityError(f"prepared cohort names another shard for {view.view_key}")
        found = read_csv(shard / "candidates.csv")
        for index, row in enumerate(found):
            check_ledger_row(row, view, index)
        counts[view.view_key] = len(found)
        rows.extend(found)
    if read_csv(cohort_dir / "candidates.csv") != rows:
        raise IntegrityError("prepared ledger differs from its shards")
    if read_csv(cohort_dir / "views.csv") != [
        {
            "view_key": view.view_key,
            "category": view.category,
            "scene": str(view.scene),
            "view": str(view.view),
            "n_candidates": str(counts[view.view_key]),
            "empty": str(counts[view.view_key] == 0),
        }
        for view in admitted
    ]:
        raise IntegrityError("prepared view table differs from its shards")
    eligible = fitting_eligible_keys(rows, {row["candidate_key"]: row["cache_status"] for row in rows})
    expected = {
        "admitted_view_keys": [view.view_key for view in admitted],
        "excluded_view_keys": list(excluded),
        "empty_view_keys": [key for key, count in counts.items() if count == 0],
        "n_listed_views": len(inventory),
        "n_admitted_views": len(admitted),
        "n_excluded_views": len(excluded),
        "n_candidates": len(rows),
        "n_fitting_keys": len(eligible),
        "fingerprint": cohort_fingerprint(
            camera_policy=CAMERA_POLICY_GRAM,
            admitted_keys=[view.view_key for view in admitted],
            excluded_keys=excluded,
            fitting_keys=eligible,
            source_hashes={key: str(item["outputs_sha256"]) for key, item in sources.items()},
        ),
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise IntegrityError(f"prepared cohort manifest differs on {name}")
    if read_json(cohort_dir / "fitting_eligible_index.json").get("keys") != eligible:
        raise IntegrityError("prepared cohort lists other eligible proposals")
    return PreparedLedger(
        admitted, excluded, tuple(rows), tuple(eligible), str(expected["fingerprint"])
    )


def check_ledger_row(row: Mapping[str, str], view: ViewSpec, index: int) -> None:
    """Require one proposal row to be complete, in order and free of contradictions."""

    if tuple(row) != LEDGER_FIELDS:
        raise IntegrityError(f"prepared ledger has unexpected fields: {view.view_key}")
    key = f"{view.view_key}|{index}"
    identity = (view.view_key, view.category, str(view.scene), str(index), key)
    if tuple(row[name] for name in LEDGER_FIELDS[:5]) != identity:
        raise IntegrityError(f"prepared ledger is out of order at {key}")
    if row["valid_transform"] == "False":
        consistent = _flags(row) == (False,) * 5 and row["cache_status"] == STATUS_INVALID
        if not consistent or any(row[name] for name in (*COUNT_FIELDS, "support")):
            raise IntegrityError(f"invalid proposal carries evidence: {key}")
        return
    try:
        area, agreement, nearer, farther, missing, returns = (int(row[name]) for name in COUNT_FIELDS)
    except ValueError as exc:
        raise IntegrityError(f"evidence counts are missing for {key}") from exc
    parts = (agreement, nearer, farther, missing)
    if min(parts) < 0 or sum(parts) != area or returns != area - missing:
        raise IntegrityError(f"evidence counts do not partition {key}")
    on_image = area > 0
    if (
        row["valid_transform"] != "True"
        or _flags(row) != (True, not on_image, on_image and returns == 0, on_image, on_image)
        or row["cache_status"] != (STATUS_SCORED if on_image else STATUS_OFF_IMAGE)
    ):
        raise IntegrityError(f"evidence flags contradict the counts of {key}")


def label_free_cohort(ledgers: Sequence[PreparedLedger]) -> Cohort:
    """Join checked ledgers in the order given. Views without a proposal are kept."""

    views = tuple(
        View(view.view_key, view.category, view.scene) for ledger in ledgers for view in ledger.views
    )
    candidates = tuple(
        Candidate(
            candidate_key=row["candidate_key"],
            view_key=row["view_key"],
            valid_transform=row["valid_transform"] == "True",
            off_image=row["off_image"] == "True",
            features=fraction_features(row) if row["fitting_eligible"] == "True" else None,
        )
        for ledger in ledgers
        for row in ledger.rows
    )
    return Cohort(views, candidates)


def _flags(row: Mapping[str, str]) -> tuple[bool, ...]:
    names = ("score_defined", "off_image", "zero_valid_returns", "eligible", "fitting_eligible")
    if any(row[name] not in ("True", "False") for name in names):
        raise IntegrityError(f"undefined flag for {row['candidate_key']}")
    return tuple(row[name] == "True" for name in names)
