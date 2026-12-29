"""Sealed fold predictions and resumable run outputs.

A run has one fixed list of units: fold inputs, baselines, one signed and unsigned pair per
seed, and the sealed fold. Evaluation needs the seal of the whole run, which is derived
again from the unit files each time it is checked. Nothing here reads a label.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import shutil

from pose_verification.datasets.archives import sha256_file
from pose_verification.decisions.handoff import rank_views, serialize_decisions, threshold_winners
from pose_verification.models.features import agreement_given_valid
from pose_verification.models.spatial_cnn import mean_seed_probabilities
from pose_verification.protocol.folds import Cohort, Fold, folds_from_specification
from pose_verification.protocol.specification import (
    DECISION_METHODS,
    EXPLORATORY_METHOD,
    OFF_IMAGE_SCORE,
    PROBABILITY_METHODS,
    SPATIAL_METHODS,
    TRANSFER_TARGETS,
    canonical_json,
    fingerprint,
    validate_specification,
)

BASELINE_METHODS = ("constant", "geometric_support", "fraction_logistic")
FOLD_OUTPUTS = ("predictions.json", "decisions.json")
INPUT_OUTPUTS = ("fold_inputs.json",)
BASELINE_OUTPUTS = ("predictions.json",)
SEED_OUTPUTS = ("signed.pt", "unsigned.pt", "predictions.json")
MARKER_FILE = "COMPLETE.json"
RUN_MANIFEST_FILE = "run_manifest.json"
LAUNCH_FILE = "launch.json"
SEAL_FILE = "SEALED.json"
SEAL_SCHEMA = "transfer_prediction_seal"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(canonical_json(payload) + b"\n")
    tmp.replace(path)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_probabilities(name: str, values: Mapping[str, float], expected: set[str]) -> None:
    if set(values) != expected:
        raise ValueError(f"{name} predictions do not match the eligible target candidates")
    for key, value in values.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} probability for {key} is outside [0, 1]")


def build_fold_predictions(
    specification: Mapping[str, object],
    fold: Fold,
    target: Cohort,
    baselines: Mapping[str, Mapping[str, float]],
    seed_predictions: Mapping[str, Mapping[int, Mapping[str, float]]],
) -> dict[str, object]:
    """Assemble label-free predictions, winners and executable decisions for one fold."""

    settings = validate_specification(specification)
    if {view.category for view in target.views} != {fold.target}:
        raise ValueError(f"target cohort must contain only {fold.target}")
    seeds = settings["models"]["spatial"]["fitting"]["seeds"]
    decisions_spec = settings["evaluation"]["decisions"]
    eligible = target.eligible_candidates()
    eligible_keys = {c.candidate_key for c in eligible}
    off_image = [c.candidate_key for c in target.valid_candidates() if c.off_image]

    if set(baselines) != set(BASELINE_METHODS):
        raise ValueError("baseline predictions must cover constant, geometric_support and fraction_logistic")
    if set(seed_predictions) != set(SPATIAL_METHODS):
        raise ValueError("spatial predictions must cover signed and unsigned")
    probabilities: dict[str, dict[str, float]] = {}
    for method in BASELINE_METHODS:
        check_probabilities(method, baselines[method], eligible_keys)
        probabilities[method] = {k: float(v) for k, v in baselines[method].items()}
    per_seed: dict[str, dict[str, dict[str, float]]] = {}
    for method in SPATIAL_METHODS:
        if sorted(seed_predictions[method]) != sorted(seeds):
            raise ValueError(f"{method} predictions must contain exactly the locked seeds")
        per_seed[method] = {}
        for seed in seeds:
            values = seed_predictions[method][seed]
            check_probabilities(f"{method} seed {seed}", values, eligible_keys)
            per_seed[method][str(seed)] = {k: float(v) for k, v in values.items()}
        probabilities[method] = mean_seed_probabilities([per_seed[method][str(s)] for s in seeds])

    ranking: dict[str, dict[str, float | None]] = {
        method: dict(probabilities[method]) for method in DECISION_METHODS
    }
    ranking["geometric_support"] = {c.candidate_key: float(c.features.support) for c in eligible}
    ranking[EXPLORATORY_METHOD] = {c.candidate_key: agreement_given_valid(c.features) for c in eligible}

    for table in [*probabilities.values(), *(per_seed[m][s] for m in per_seed for s in per_seed[m])]:
        for key in off_image:
            table[key] = OFF_IMAGE_SCORE
    for method in DECISION_METHODS:
        for key in off_image:
            ranking[method][key] = OFF_IMAGE_SCORE

    predictions = {
        "fold": fold.target,
        "training": list(fold.training),
        "views": [[v.view_key, v.category, v.scene] for v in target.views],
        "candidates": [
            [c.candidate_key, c.view_key, c.valid_transform, c.off_image] for c in target.candidates
        ],
        "evidence": {
            c.candidate_key: {
                "support": c.features.support,
                "missing_fraction": c.features.missing_fraction,
                "nearer_fraction": c.features.nearer_fraction,
                "farther_fraction": c.features.farther_fraction,
            }
            for c in eligible
        },
        "probabilities": {m: probabilities[m] for m in PROBABILITY_METHODS},
        "ranking": ranking,
        "seed_probabilities": per_seed,
    }
    return {"predictions": predictions, "decisions": fold_decisions(settings, predictions)}


def fold_decisions(
    specification: Mapping[str, object], predictions: Mapping[str, object]
) -> dict[str, list[dict[str, object]]]:
    """Derive every winner and executable decision from one stored prediction record."""

    decisions_spec = specification["evaluation"]["decisions"]
    seeds = specification["models"]["spatial"]["fitting"]["seeds"]
    probabilities, ranking = predictions["probabilities"], predictions["ranking"]
    per_seed = predictions["seed_probabilities"]
    ledger = [(key, view, valid and not off) for key, view, valid, off in predictions["candidates"]]
    view_keys = [row[0] for row in predictions["views"]]
    tie_seed = decisions_spec["tie_break"]["seed"]
    threshold = decisions_spec["probability_threshold"]
    decisions: dict[str, list[dict[str, object]]] = {}
    for method in DECISION_METHODS:
        winners = rank_views(ledger, view_keys, ranking[method], seed=tie_seed)
        decisions[f"{method}/always_forward"] = serialize_decisions(winners)
        decisions[f"{method}/probability_threshold"] = serialize_decisions(
            threshold_winners(winners, probabilities[method], threshold)
        )
    decisions[f"{EXPLORATORY_METHOD}/always_forward"] = serialize_decisions(
        rank_views(ledger, view_keys, ranking[EXPLORATORY_METHOD], seed=tie_seed)
    )
    for method in SPATIAL_METHODS:
        for seed in seeds:
            values = per_seed[method][str(seed)]
            winners = rank_views(ledger, view_keys, values, seed=tie_seed)
            decisions[f"{method}/seed_{seed}/always_forward"] = serialize_decisions(winners)

    return decisions


def open_run(
    run_dir: Path,
    specification: Mapping[str, object],
    *,
    input_fingerprint: str,
) -> dict[str, object]:
    """Create or reopen a run bound to one specification and input fingerprint."""

    settings = validate_specification(specification)
    manifest = {
        "specification_fingerprint": fingerprint(settings),
        "input_fingerprint": input_fingerprint,
        "folds": list(TRANSFER_TARGETS),
    }
    path = Path(run_dir) / RUN_MANIFEST_FILE
    if path.is_file():
        if _read_json(path) != manifest:
            raise ValueError("run manifest does not match this specification and input")
        return manifest
    if Path(run_dir).exists() and any(Path(run_dir).iterdir()):
        raise ValueError("refusing to reuse a run directory without a manifest")
    _write_json(path, manifest)
    return manifest


def _unit_identity(manifest: Mapping[str, object], unit: str) -> dict[str, object]:
    return {
        "specification_fingerprint": manifest["specification_fingerprint"],
        "input_fingerprint": manifest["input_fingerprint"],
        "unit": unit,
    }


def completed_unit(unit_dir: Path, manifest: Mapping[str, object], unit: str) -> dict[str, object] | None:
    """Return a verified completion marker, or clear an incomplete unit."""

    unit_dir = Path(unit_dir)
    marker_path = unit_dir / MARKER_FILE
    if not marker_path.is_file():
        if unit_dir.exists():
            shutil.rmtree(unit_dir)
        return None
    marker = _read_json(marker_path)
    if marker.get("identity") != _unit_identity(manifest, unit):
        raise ValueError(f"stale completion marker for {unit}")
    outputs = marker.get("outputs") or {}
    if not outputs:
        raise ValueError(f"completion marker for {unit} lists no outputs")
    for name, digest in outputs.items():
        path = unit_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"output {name} of {unit} does not match its completion marker")
    return marker


def complete_unit(
    unit_dir: Path, manifest: Mapping[str, object], unit: str, outputs: Sequence[str]
) -> dict[str, object]:
    unit_dir = Path(unit_dir)
    if (unit_dir / MARKER_FILE).exists():
        raise ValueError(f"{unit} is already complete")
    marker = {
        "identity": _unit_identity(manifest, unit),
        "outputs": {name: sha256_file(unit_dir / name) for name in outputs},
    }
    _write_json(unit_dir / MARKER_FILE, marker)
    return marker


def fold_dir(run_dir: Path, target: str) -> Path:
    return Path(run_dir) / "folds" / target / "sealed"


def seed_dir(run_dir: Path, target: str, seed: int) -> Path:
    return Path(run_dir) / "folds" / target / "seeds" / f"seed_{seed}"


def inputs_dir(run_dir: Path, target: str) -> Path:
    return Path(run_dir) / "folds" / target / "inputs"


def baselines_dir(run_dir: Path, target: str) -> Path:
    return Path(run_dir) / "folds" / target / "baselines"


def seal_fold(run_dir: Path, manifest: Mapping[str, object], bundle: Mapping[str, object]) -> dict[str, object]:
    target = bundle["predictions"]["fold"]
    if target not in manifest["folds"]:
        raise ValueError(f"unknown fold {target}")
    directory = fold_dir(run_dir, target)
    if completed_unit(directory, manifest, f"fold/{target}") is not None:
        raise ValueError(f"fold {target} is already sealed")
    _write_json(directory / "predictions.json", bundle["predictions"])
    _write_json(directory / "decisions.json", bundle["decisions"])
    return complete_unit(directory, manifest, f"fold/{target}", FOLD_OUTPUTS)


def integrity_report(run_dir: Path, manifest: Mapping[str, object]) -> dict[str, object]:
    """Technical checks that reveal no outcomes."""

    report = {}
    for target in manifest["folds"]:
        directory = fold_dir(run_dir, target)
        if not (directory / MARKER_FILE).is_file():
            report[target] = {"sealed": False}
            continue
        completed_unit(directory, manifest, f"fold/{target}")
        predictions = _read_json(directory / "predictions.json")
        decisions = _read_json(directory / "decisions.json")
        valid = {key for key, _view, ok, _off in predictions["candidates"] if ok}
        for method in PROBABILITY_METHODS:
            check_probabilities(method, predictions["probabilities"][method], valid)
        views = [row[0] for row in predictions["views"]]
        for name, rows in decisions.items():
            if [row["view_key"] for row in rows] != views:
                raise ValueError(f"{target} {name} decisions do not cover the view inventory")
        report[target] = {"sealed": True, "views": len(views), "valid_candidates": len(valid)}
    return report


def planned_units(
    run_dir: Path, specification: Mapping[str, object]
) -> list[tuple[str, Path, tuple[str, ...]]]:
    """List the name, folder and files of every unit, in the only order a run may take."""

    seeds = specification["models"]["spatial"]["fitting"]["seeds"]
    units = []
    for fold in folds_from_specification(specification):
        name = fold.target
        units += [
            (f"inputs/{name}", inputs_dir(run_dir, name), INPUT_OUTPUTS),
            (f"baselines/{name}", baselines_dir(run_dir, name), BASELINE_OUTPUTS),
            *((f"seed/{name}/{seed}", seed_dir(run_dir, name, seed), SEED_OUTPUTS) for seed in seeds),
            (f"fold/{name}", fold_dir(run_dir, name), FOLD_OUTPUTS),
        ]
    return units


def required_unit(
    directory: Path, manifest: Mapping[str, object], unit: str, outputs: Sequence[str]
) -> dict[str, object]:
    """Verify a finished unit without clearing anything. A missing or extra file is an error."""

    directory = Path(directory)
    if not (directory / MARKER_FILE).is_file():
        raise ValueError(f"{unit} is not complete")
    marker = completed_unit(directory, manifest, unit)
    found = {path.name for path in directory.iterdir()}
    if set(marker["outputs"]) != set(outputs) or found != {*outputs, MARKER_FILE}:
        raise ValueError(f"{unit} does not hold exactly its declared outputs")
    return marker


def seal_run(run_dir: Path, specification: Mapping[str, object]) -> dict[str, object]:
    """Seal a run once, after every unit of all five folds was verified."""

    path = Path(run_dir) / SEAL_FILE
    if path.exists():
        return require_run_seal(run_dir, specification)
    seal = _derive_seal(run_dir, specification)
    _write_json(path, seal)
    return seal


def require_run_seal(run_dir: Path, specification: Mapping[str, object]) -> dict[str, object]:
    """Accept a seal only if the current files still support every part of it."""

    path = Path(run_dir) / SEAL_FILE
    if not path.is_file():
        raise ValueError("the run has no seal over all five folds")
    seal = _read_json(path)
    if seal != _derive_seal(run_dir, specification):
        raise ValueError("the run seal is stale or does not match the run outputs")
    return seal


def _derive_seal(run_dir: Path, specification: Mapping[str, object]) -> dict[str, object]:
    settings = validate_specification(specification)
    manifest = _run_manifest(run_dir, settings)
    launch = Path(run_dir) / LAUNCH_FILE
    if not launch.is_file() or fingerprint(_read_json(launch)) != manifest["input_fingerprint"]:
        raise ValueError("the launch record is missing or differs from the run manifest")
    folds, labels, initial = {}, {}, {}
    for fold in folds_from_specification(settings):
        folds[fold.target] = _sealed_fold_record(run_dir, manifest, settings, fold, labels, initial)
    integrity_report(run_dir, manifest)
    return {
        "schema": SEAL_SCHEMA,
        "specification_fingerprint": manifest["specification_fingerprint"],
        "input_fingerprint": manifest["input_fingerprint"],
        "folds": folds,
        "label_partitions": labels,
        "n_paired_fits": sum(len(item["seeds"]) for item in folds.values()),
        "outcomes_computed": False,
    }


def _sealed_fold_record(
    run_dir: Path,
    manifest: Mapping[str, object],
    settings: Mapping[str, object],
    fold: Fold,
    labels: dict[str, object],
    initial: dict[str, str],
) -> dict[str, object]:
    """Trace one sealed fold back to its own units. ``labels`` and ``initial`` span folds."""

    target = fold.target
    seeds = settings["models"]["spatial"]["fitting"]["seeds"]
    units = {
        unit: required_unit(folder, manifest, unit, files)
        for unit, folder, files in planned_units(run_dir, settings)
        if unit.split("/")[1] == target
    }
    inputs = _read_json(inputs_dir(run_dir, target) / INPUT_OUTPUTS[0])
    digest = fingerprint(inputs)
    if (inputs.get("fold"), inputs.get("training")) != (target, list(fold.training)):
        raise ValueError(f"fold inputs do not belong to {target}")
    if set(inputs["label_partitions"]) != set(fold.training):
        raise ValueError(f"fold {target} did not use exactly its training labels")
    for category, value in inputs["label_partitions"].items():
        if labels.setdefault(category, value) != value:
            raise ValueError(f"folds used different labels of {category}")

    outputs = {"baselines": _read_json(baselines_dir(run_dir, target) / "predictions.json")}
    for seed in seeds:
        outputs[str(seed)] = record = _read_json(seed_dir(run_dir, target, seed) / "predictions.json")
        if record.get("seed") != seed:
            raise ValueError(f"seed {seed} output of {target} names another seed")
        # One seed gives one initial state, whatever the fold and the input signs.
        if initial.setdefault(str(seed), record["init_sha256"]) != record["init_sha256"]:
            raise ValueError(f"seed {seed} did not start from one initial state")
    for name, record in outputs.items():
        if record.get("fold") != target or record.get("fold_inputs_sha256") != digest:
            raise ValueError(f"{name} output of {target} belongs to other fold inputs")

    folder = fold_dir(run_dir, target)
    predictions = _read_json(folder / "predictions.json")
    _require_unit_values(predictions, outputs, fold, seeds)
    if _read_json(folder / "decisions.json") != fold_decisions(settings, predictions):
        raise ValueError(f"sealed decisions of {target} do not follow from its predictions")
    return {
        "fold_inputs_sha256": digest,
        "units": {name: fingerprint(marker) for name, marker in units.items()},
        "seeds": list(seeds),
        "n_views": len(predictions["views"]),
        "n_candidates": len(predictions["candidates"]),
    }


def _require_unit_values(
    predictions: Mapping[str, object],
    outputs: Mapping[str, Mapping[str, object]],
    fold: Fold,
    seeds: Sequence[int],
) -> None:
    """Require the sealed probabilities to be the unit outputs plus the off-image rule."""

    target = fold.target
    if (predictions["fold"], predictions["training"]) != (target, list(fold.training)):
        raise ValueError(f"sealed predictions for {target} name another fold")
    if {row[1] for row in predictions["views"]} != {target}:
        raise ValueError(f"sealed predictions for {target} hold views of another category")
    off_image = {key: OFF_IMAGE_SCORE for key, _view, valid, off in predictions["candidates"] if valid and off}
    sealed, per_seed = predictions["probabilities"], predictions["seed_probabilities"]
    pairs = [(sealed[name], outputs["baselines"]["predictions"][name]) for name in BASELINE_METHODS]
    for method in SPATIAL_METHODS:
        if set(per_seed[method]) != {str(seed) for seed in seeds}:
            raise ValueError(f"sealed {method} predictions of {target} lack a seed")
        members = [outputs[str(seed)]["predictions"][method] for seed in seeds]
        pairs += [(per_seed[method][str(seed)], item) for seed, item in zip(seeds, members, strict=True)]
        pairs.append((sealed[method], mean_seed_probabilities(members)))
    # Raw support ranks the geometric method. Its probability only decides the threshold.
    ranking = predictions["ranking"]
    support = {key: item["support"] for key, item in predictions["evidence"].items()}
    pairs += [
        (ranking[method], support if method == "geometric_support" else sealed[method])
        for method in DECISION_METHODS
    ]
    if any(stored != {**source, **off_image} for stored, source in pairs):
        raise ValueError(f"sealed predictions of {target} differ from its unit outputs")


def load_sealed_folds(run_dir: Path, specification: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Load every fold only after the whole run is sealed under this specification."""

    settings = validate_specification(specification)
    manifest = _run_manifest(run_dir, settings)
    missing = [t for t in TRANSFER_TARGETS if not (fold_dir(run_dir, t) / MARKER_FILE).is_file()]
    if missing:
        raise ValueError("evaluation is blocked until every fold is sealed: " + ", ".join(missing))
    require_run_seal(run_dir, settings)
    return {
        target: {
            "predictions": _read_json(fold_dir(run_dir, target) / "predictions.json"),
            "decisions": _read_json(fold_dir(run_dir, target) / "decisions.json"),
        }
        for target in manifest["folds"]
    }


def _run_manifest(run_dir: Path, settings: Mapping[str, object]) -> dict[str, object]:
    path = Path(run_dir) / RUN_MANIFEST_FILE
    if not path.is_file():
        raise ValueError("run manifest is missing")
    manifest = _read_json(path)
    if manifest.get("specification_fingerprint") != fingerprint(settings):
        raise ValueError("stale run manifest: specification fingerprint mismatch")
    if manifest.get("folds") != list(TRANSFER_TARGETS):
        raise ValueError("run manifest does not list the five transfer folds")
    return manifest
