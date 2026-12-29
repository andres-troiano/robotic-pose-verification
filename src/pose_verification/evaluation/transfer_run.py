"""Run the five transfer folds from verified evidence to sealed predictions.

Every start and every resume derives the gates again and asks for launch permission before
a label is opened or stored work is reused. Each fold then sees only the labels of its six
training categories and keeps nothing for the next one. The run ends at the seal: no
target label, outcome or method comparison is read, computed or logged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path

import torch

from pose_verification.datasets.category_plan import TRANSFER, ScopeError, category_plan
from pose_verification.evaluation.label_store import load_fitting_labels, require_label_partition
from pose_verification.evaluation.preparation_gates import PreparedTransfer, derive_prepared_transfer
from pose_verification.evaluation.renderer_dispatch import RendererSelection
from pose_verification.evaluation.run_guard import IdentityError, environment_record
from pose_verification.models.fold_fitting import fit_fold_baselines, fit_fold_spatial_pair
from pose_verification.models.spatial_cnn import (
    CompactSpatialCNN,
    epoch_permutations,
    initialize_model,
    permutation_sha256,
    state_dict_sha256,
)
from pose_verification.preprocessing.storage import (
    IntegrityError,
    canonical_json,
    fingerprint,
    read_json,
    write_bytes_once,
    write_json_once,
)
from pose_verification.protocol.folds import (
    Cohort,
    Fold,
    TrainingSet,
    folds_from_specification,
    split_fold,
    training_set,
)
from pose_verification.protocol.freeze import installed_versions
from pose_verification.protocol.launch import require_transfer_launch
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.protocol.sealing import (
    BASELINE_METHODS,
    LAUNCH_FILE,
    MARKER_FILE,
    RUN_MANIFEST_FILE,
    SEAL_FILE,
    baselines_dir,
    build_fold_predictions,
    check_probabilities,
    complete_unit,
    fold_dir,
    inputs_dir,
    open_run,
    planned_units,
    required_unit,
    seal_fold,
    seal_run,
    seed_dir,
)
from pose_verification.protocol.specification import SPATIAL_METHODS
from pose_verification.thread_limits import THREAD_ENV

STATUS_FILE = "run_status.json"
PROGRESS_FILE = "progress.log"
INCOMPLETE_FOLDER = "incomplete"


class PairLimitReached(Exception):
    """Stops an invocation at a unit boundary. It is not a failure."""


def run_transfer(
    *,
    scope: str,
    root: Path,
    features_dir: Path,
    development_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence,
    gates: Mapping[str, Mapping[str, object]],
    resume: bool = False,
    max_new_pairs: int | None = None,
) -> dict[str, object]:
    """Fit, score and seal all folds, one unit at a time, or stop after some new pairs.

    ``gates`` are the stored records. They must equal the ones derived here.
    """

    if scope != TRANSFER:
        raise ScopeError(f"the outer run has transfer scope only, not {scope}")
    if max_new_pairs is not None and max_new_pairs < 1:
        raise ValueError("the limit of new pairs must be positive")
    if any(os.environ.get(name) != value for name, value in THREAD_ENV.items()):
        raise IdentityError("the outer run needs one-thread numerical limits")
    output_dir = Path(output_dir)
    for source in (root, features_dir, development_dir, labels_dir):
        if output_dir.resolve().is_relative_to(Path(source).resolve()):
            raise IdentityError("the output directory must be outside the input directories")
    if resume and not (output_dir / RUN_MANIFEST_FILE).is_file():
        raise IdentityError("cannot resume without a stored run manifest")
    if not resume and output_dir.exists():
        raise IdentityError(f"refusing to reuse existing run directory {output_dir}")

    prepared = derive_prepared_transfer(
        scope=scope,
        root=root,
        features_dir=features_dir,
        development_dir=development_dir,
        specification=specification,
        identities=identities,
        selection=selection,
        evidence=evidence,
    )
    require_transfer_launch(
        specification=specification,
        lock_sha256=identities["lock_sha256"],
        compatibility=evidence.compatibility,
        expected_compatibility=evidence.expected_compatibility,
        input_check=evidence.inputs.input_check,
        additional_scenes=evidence.inputs.additional_scenes,
        gates=gates,
        expected_gates=prepared.gates,
        parity=prepared.parity,
        unlisted_sources=identities["unlisted_sources"],
    )
    launch = launch_record(prepared, specification, labels_dir)
    if not resume:
        output_dir.mkdir(mode=0o700, parents=True)
    with _only_writer(output_dir):
        run = _Run(output_dir, specification, launch, max_new_pairs)
        return run.execute(prepared, Path(labels_dir))


def launch_record(
    prepared: PreparedTransfer, specification: Mapping[str, object], labels_dir: Path
) -> dict[str, object]:
    """Name everything that a result depends on. The run identity is the hash of this record."""

    gate = prepared.gates["isolated_reconstruction"]
    seeds = specification["models"]["spatial"]["fitting"]["seeds"]
    return {
        "schema": "transfer_launch",
        **{
            name: gate[name]
            for name in (
                "scope",
                "evidence_kind",
                "specification_fingerprint",
                "lock_sha256",
                "renderer_identity",
                "inputs",
                "compatibility_sha256",
                "geometry_record_sha256",
                "preparation_sha256",
                "parity_sha256",
                "development",
                "reserved",
            )
        },
        "gates": {name: fingerprint(record) for name, record in prepared.gates.items()},
        "label_store": str(Path(labels_dir).resolve()),
        "label_provenance": dict(prepared.label_provenance),
        "environment": {**environment_record(), "installed": installed_versions()},
        "paired_jobs": [
            [fold.target, seed] for fold in folds_from_specification(specification) for seed in seeds
        ],
        "fits_per_pair": list(SPATIAL_METHODS),
        "authorizes_evaluation": False,
    }


class FoldLabels:
    """The labels that one fold may open. Any other category is refused before file access."""

    def __init__(
        self, store: Path, fold: Fold, cohort: Cohort, provenance: Mapping[str, object]
    ) -> None:
        self._store, self._fold, self._provenance = Path(store), fold, provenance
        self._plan = category_plan(TRANSFER)
        self._cohort = cohort.subset(fold.training)
        self.partitions: dict[str, str] = {}

    def __call__(self, category: str) -> dict[str, bool]:
        if category not in self._fold.training:
            raise ScopeError(f"fold {self._fold.target} may not open labels of {category}")
        members = self._cohort.subset((category,))
        self.partitions[category] = require_label_partition(
            self._store,
            category,
            keys=[item.candidate_key for item in members.candidates],
            provenance=self._provenance,
            plan=self._plan,
        )
        return load_fitting_labels(
            self._store,
            allowed_categories=(category,),
            keys=[item.candidate_key for item in members.eligible_candidates()],
            plan=self._plan,
        )


class _Run:
    """One invocation. It holds paths and progress, never labels or fitted models."""

    def __init__(
        self,
        directory: Path,
        specification: Mapping[str, object],
        launch: Mapping[str, object],
        max_new_pairs: int | None,
    ) -> None:
        self.directory, self.specification = directory, specification
        path = directory / LAUNCH_FILE
        if path.is_file():
            stored = read_json(path)
            changed = [name for name in launch if stored.get(name) != launch[name]]
            if changed or set(stored) != set(launch):
                raise IdentityError(f"run belongs to other evidence: {', '.join(changed) or 'fields'}")
        self.manifest = open_run(directory, specification, input_fingerprint=fingerprint(launch))
        if not path.is_file():
            write_json_once(path, launch)
        self.remaining_pairs = max_new_pairs

    def execute(self, prepared: PreparedTransfer, labels_dir: Path) -> dict[str, object]:
        try:
            self._require_ordered_progress()
            self._status("running")
            for fold in folds_from_specification(self.specification):
                self._run_fold(fold, prepared, labels_dir)
            seal_run(self.directory, self.specification)
            return self._status("complete")
        except PairLimitReached:
            return self._status("partial", "the limit of new pairs was reached")
        except KeyboardInterrupt:
            self._status("interrupted", "the invocation was interrupted")
            raise
        except BaseException as exc:
            self._status("failed", f"{type(exc).__name__}: {exc}")
            raise

    def _run_fold(self, fold: Fold, prepared: PreparedTransfer, labels_dir: Path) -> None:
        labels = FoldLabels(labels_dir, fold, prepared.cohort, prepared.label_provenance)
        training = training_set(prepared.cohort, fold, labels)
        _fitting, target = split_fold(prepared.cohort, fold)
        inputs = _fold_inputs(fold, training, target, labels.partitions)
        digest = fingerprint(inputs)
        # From here on only fitting labels and label-free target evidence are in reach.
        name = fold.target
        path = inputs_dir(self.directory, name)
        self._unit(f"inputs/{name}", lambda: write_json_once(path / "fold_inputs.json", inputs))
        if read_json(path / "fold_inputs.json") != inputs:
            raise IntegrityError(f"fold inputs of {name} changed since the run began")
        target_keys = {item.candidate_key for item in target.eligible_candidates()}

        path = baselines_dir(self.directory, name) / "predictions.json"
        self._unit(
            f"baselines/{name}",
            lambda: write_json_once(
                path, _fit_baselines(self.specification, fold, training, target, digest)
            ),
        )
        baselines = _checked_baselines(read_json(path), fold, digest, target_keys)

        seeds = self.specification["models"]["spatial"]["fitting"]["seeds"]
        pairs = {}
        for seed in seeds:
            folder = seed_dir(self.directory, name, seed)
            self._unit(
                f"seed/{name}/{seed}",
                lambda folder=folder, seed=seed: _fit_pair(
                    folder, self.specification, fold, seed, training, target_keys, prepared, digest
                ),
                pair=True,
            )
            pairs[seed] = _checked_pair(folder, fold, seed, training, digest, target_keys)
        bundle = build_fold_predictions(
            self.specification,
            fold,
            target,
            baselines,
            {method: {seed: pairs[seed][method] for seed in seeds} for method in SPATIAL_METHODS},
        )
        self._seal_fold(fold, bundle)

    def _unit(self, unit: str, create: Callable[[], object], *, pair: bool = False) -> None:
        """Reuse a verified unit or create it. An unfinished folder is set aside, not reused."""

        folder, files = self._units[unit]
        if (folder / MARKER_FILE).is_file():
            required_unit(folder, self.manifest, unit, files)
            return
        if pair and self.remaining_pairs is not None:
            if self.remaining_pairs == 0:
                raise PairLimitReached
            self.remaining_pairs -= 1
        self._set_aside(folder, unit)
        folder.mkdir(parents=True)
        create()
        complete_unit(folder, self.manifest, unit, files)
        required_unit(folder, self.manifest, unit, files)
        self._completed(unit)

    def _seal_fold(self, fold: Fold, bundle: Mapping[str, object]) -> None:
        unit = f"fold/{fold.target}"
        folder, files = self._units[unit]
        if not (folder / MARKER_FILE).is_file():
            self._set_aside(folder, unit)
            seal_fold(self.directory, self.manifest, bundle)
            self._completed(unit)
        required_unit(folder, self.manifest, unit, files)
        for part in ("predictions", "decisions"):
            stored = read_json(fold_dir(self.directory, fold.target) / f"{part}.json")
            if stored != json.loads(canonical_json(bundle[part])):
                raise IntegrityError(f"sealed {part} of {fold.target} differ from its units")

    @property
    def _units(self) -> dict[str, tuple[Path, tuple[str, ...]]]:
        return {
            unit: (folder, files)
            for unit, folder, files in planned_units(self.directory, self.specification)
        }

    def _finished(self) -> list[bool]:
        return [(folder / MARKER_FILE).is_file() for folder, _files in self._units.values()]

    def _require_ordered_progress(self) -> None:
        """Units finish in one order, so a gap means that stored work was lost."""

        finished = self._finished()
        count = sum(finished)
        if not all(finished[:count]) or (
            (self.directory / SEAL_FILE).exists() and count != len(finished)
        ):
            lost = list(self._units)[finished.index(False)]
            raise IntegrityError(f"a completed unit is missing: {lost}")

    def _set_aside(self, folder: Path, unit: str) -> None:
        if not folder.exists():
            return
        kept = self.directory / INCOMPLETE_FOLDER
        kept.mkdir(exist_ok=True)
        name = unit.replace("/", "_")
        number = len(list(kept.glob(f"{name}-*"))) + 1
        folder.rename(kept / f"{name}-{number:04d}")
        self._log(f"set aside unfinished {unit}")

    def _completed(self, unit: str) -> None:
        self._log(f"completed {unit}")
        self._status("running")

    def _log(self, message: str) -> None:
        """Log unit names only. A value or comparison never reaches a log."""

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with (self.directory / PROGRESS_FILE).open("a", encoding="utf-8") as handle:
            handle.write(f"{now} {message}\n")
        print(message, flush=True)

    def _status(self, status: str, reason: str | None = None) -> dict[str, object]:
        finished = self._finished()
        payload = {
            "status": status,
            "stop_reason": reason,
            "completed_units": sum(finished),
            "planned_units": len(finished),
            "next_unit": None if all(finished) else list(self._units)[finished.index(False)],
            "sealed": status == "complete",
            "outcomes_computed": False,
        }
        path = self.directory / STATUS_FILE
        staged = path.with_name(path.name + ".part")
        staged.write_bytes(canonical_json(payload) + b"\n")
        staged.replace(path)
        return payload


@contextmanager
def _only_writer(directory: Path) -> Iterator[None]:
    """Hold the run directory. The system releases it when the process ends for any reason."""

    handle = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise IdentityError("another process is using this run directory") from exc
        yield
    finally:
        os.close(handle)


def _fold_inputs(
    fold: Fold, training: TrainingSet, target: Cohort, partitions: Mapping[str, str]
) -> dict[str, object]:
    """Identify the inputs of one fold by hash. Label counts and rates are left out."""

    return {
        "fold": fold.target,
        "training": list(fold.training),
        "label_partitions": dict(partitions),
        "n_fitting_keys": len(training.labels),
        "fitting_keys_sha256": fingerprint(list(training.labels)),
        "labels_sha256": fingerprint(training.labels),
        "weights_sha256": fingerprint([training.weights, training.mean_one_weights]),
        "target_views_sha256": fingerprint(target.view_keys),
        "target_candidates_sha256": fingerprint(
            [[c.candidate_key, c.valid_transform, c.off_image] for c in target.candidates]
        ),
    }


def _fit_baselines(
    specification: Mapping[str, object],
    fold: Fold,
    training: TrainingSet,
    target: Cohort,
    digest: str,
) -> dict[str, object]:
    features = [item.features for item in target.eligible_candidates()]
    record = {
        "fold": fold.target,
        "fold_inputs_sha256": digest,
        "predictions": fit_fold_baselines(specification, training, features),
    }
    _checked_baselines(record, fold, digest, {item.candidate_key for item in features})
    return record


def _checked_baselines(
    record: Mapping[str, object], fold: Fold, digest: str, keys: set[str]
) -> dict[str, dict[str, float]]:
    if (record.get("fold"), record.get("fold_inputs_sha256")) != (fold.target, digest):
        raise IntegrityError(f"baseline output does not belong to fold {fold.target}")
    predictions = record["predictions"]
    if set(predictions) != set(BASELINE_METHODS):
        raise IntegrityError(f"baseline output of {fold.target} lacks a method")
    for method, values in predictions.items():
        check_probabilities(method, values, keys)
    return predictions


def _fit_pair(
    folder: Path,
    specification: Mapping[str, object],
    fold: Fold,
    seed: int,
    training: TrainingSet,
    target_keys: set[str],
    prepared: PreparedTransfer,
    digest: str,
) -> None:
    """Fit one matched pair from scratch and store both states with their predictions."""

    result = fit_fold_spatial_pair(
        specification,
        training,
        seed,
        prepared.tensors.subset(list(training.labels)),
        prepared.tensors.subset(sorted(target_keys)),
    )
    states = {}
    for method in SPATIAL_METHODS:
        model = result["fits"][method].model
        states[method] = state_dict_sha256(model)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        write_bytes_once(folder / f"{method}.pt", buffer.getvalue())
    write_json_once(
        folder / "predictions.json",
        {
            "fold": fold.target,
            "seed": seed,
            "fold_inputs_sha256": digest,
            "init_sha256": result["init_sha256"],
            "epoch_order_sha256": result["epoch_order_sha256"],
            "final_state_sha256": states,
            "predictions": result["predictions"],
        },
    )
    _checked_pair(folder, fold, seed, training, digest, target_keys)


def _checked_pair(
    folder: Path,
    fold: Fold,
    seed: int,
    training: TrainingSet,
    digest: str,
    keys: set[str],
) -> dict[str, dict[str, float]]:
    """Check one stored pair against its fold, seed, frozen order and checkpoints."""

    label = f"seed {seed} of {fold.target}"
    record = read_json(folder / "predictions.json")
    if (record.get("fold"), record.get("seed"), record.get("fold_inputs_sha256")) != (
        fold.target,
        seed,
        digest,
    ):
        raise IntegrityError(f"{label} holds the output of another unit")
    orders = [permutation_sha256(order) for order in epoch_permutations(list(training.labels), seed=seed)]
    if (
        record["init_sha256"] != state_dict_sha256(initialize_model(seed))
        or record["epoch_order_sha256"] != orders
    ):
        raise IntegrityError(f"{label} did not use the frozen initial state and order")
    if set(record["predictions"]) != set(SPATIAL_METHODS):
        raise IntegrityError(f"{label} lacks a method")
    for method in SPATIAL_METHODS:
        model = CompactSpatialCNN()
        model.load_state_dict(torch.load(folder / f"{method}.pt", weights_only=True))
        if state_dict_sha256(model) != record["final_state_sha256"][method]:
            raise IntegrityError(f"{label} has another {method} checkpoint")
        check_probabilities(f"{label} {method}", record["predictions"][method], keys)
    return record["predictions"]
