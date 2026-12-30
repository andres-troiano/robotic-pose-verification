"""One generated transfer case with every prepared output. Only trust anchors are stand-ins.

The gates, launch rule, driver, folds, models and seal are the production code. The
anchors below describe real files, so generated ones pass only while a test replaces them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pose_verification.datasets.category_plan import TRANSFER
from pose_verification.datasets.input_receipt import InputAnchors
from pose_verification.evaluation import preparation_gates, transfer_run
from pose_verification.evaluation.preparation_gates import PreparedTransfer, derive_prepared_transfer
from pose_verification.evaluation.renderer_dispatch import (
    RendererSelection,
    activate_transfer_renderer,
    select_compiled_renderer,
)
from pose_verification.evaluation.reserved_features import (
    prepare_reserved_features,
    write_reserved_labels,
)
from pose_verification.models.spatial_cnn import (
    epoch_permutations,
    initialize_model,
    permutation_sha256,
    predict_probabilities,
    state_dict_sha256,
)
from pose_verification.protocol import launch, preparation
from pose_verification.protocol.original_run_timing import measurement_limit
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.rendering import qualification
from pose_verification.thread_limits import THREAD_ENV

from feature_fixtures import install_stand_in_build, install_stand_in_renderer
from seven_category_fixtures import LIBRARY, identities
from verified_input_fixtures import (
    ANCHORS,
    SPECIFICATION,
    TRANSFER_PLAN,
    certified_parts,
    development_run,
    disguise_as_extracted,
    expected_counts,
    extract_after_the_manifest,
    review_generated_run,
    stored_receipt,
    trust_generated_parts,
    write_inputs,
)

WORKSPACE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TransferCase:
    folder: Path
    common: dict[str, object] = field(repr=False)

    @property
    def features(self) -> Path:
        return self.folder / "features"

    @property
    def development(self) -> Path:
        return self.folder / "development"

    @property
    def labels(self) -> Path:
        return self.folder / "labels"

    def derive(self, **changes) -> PreparedTransfer:
        return derive_prepared_transfer(**{**self.common, "features_dir": self.features, **changes})

    def run(self, output: Path, gates: dict, **changes) -> dict[str, object]:
        options = {
            **self.common,
            "features_dir": self.features,
            "labels_dir": self.labels,
            "output_dir": output,
            "gates": copy.deepcopy(gates),
        }
        return transfer_run.run_transfer(**{**options, **changes})


def replace_run_anchors(patch: pytest.MonkeyPatch) -> None:
    """Replace the recorded sizes of the real data. ``trust_generated_parts`` does the rest."""

    counts = expected_counts()
    patch.setattr(preparation_gates, "specification_counts", lambda _specification: counts)
    files = [0]

    def generated_files(_specification) -> int:
        return files[0]

    patch.setattr(launch, "planned_input_files", generated_files)
    generated_files.files = files
    for name, value in THREAD_ENV.items():
        patch.setenv(name, value)


def build_transfer_case(
    folder: Path, patch: pytest.MonkeyPatch, *, native: bool = False, extracted_late: bool = False
) -> TransferCase:
    """Write inputs, a development run, reserved features and labels on the transfer branch.

    With ``extracted_late`` the reserved files are newer than the generated run manifest,
    and the production time rule judges them in every step.
    """

    build = _native_build(folder, patch) if native else _stand_in_build(folder, patch)
    trust_generated_parts(patch)
    replace_run_anchors(patch)
    root = write_inputs(folder / "root")
    disguise_as_extracted(root)
    parts = certified_parts()
    # The launch rule compares the archives that were read with the original ones.
    compatibility = parts.compatibility
    compatibility["origin"]["input_archives"] = dict(ANCHORS.archives)
    development_run(folder, select_compiled_renderer(scope="synthetic", **build))
    manifest = folder / "development/run_manifest.json"
    edit_json(manifest, scope="development", evidence_kind="measured", qualifies_real_run=True)
    anchors = _limit_late_files(root, patch, compatibility) if extracted_late else ANCHORS
    receipt = stored_receipt(root, folder / "receipt", TRANSFER_PLAN, compatibility, anchors)
    launch.planned_input_files.files[0] = receipt.input_check["n_files"]
    selection: RendererSelection = activate_transfer_renderer(identities=identities(), **build)
    common = {
        "scope": TRANSFER,
        "root": root,
        "development_dir": folder / "development",
        "specification": SPECIFICATION,
        "identities": identities(),
        "selection": selection,
        "evidence": PreparationEvidence(
            compatibility=compatibility,
            expected_compatibility=copy.deepcopy(compatibility),
            inputs=receipt,
            geometry=parts.geometry,
        ),
    }
    result = prepare_reserved_features(
        **common,
        output_dir=folder / "features",
        workspace=WORKSPACE,
        expected_counts=expected_counts(),
    )
    assert result["status"] == "complete"
    write_reserved_labels(**common, features_dir=folder / "features", output_dir=folder / "labels")
    return TransferCase(folder, common)


def _limit_late_files(root: Path, patch: pytest.MonkeyPatch, compatibility: dict) -> InputAnchors:
    """Review the generated run and let preparation derive its limit again on every call."""

    latest = extract_after_the_manifest(root)
    anchors = review_generated_run(patch, compatibility, latest + 1)

    def derived(_specification, stored, _geometry) -> InputAnchors:
        return replace(ANCHORS, measurement=measurement_limit(stored["origin"]))

    patch.setattr(preparation, "recorded_anchors", derived)
    patch.setattr(preparation, "input_problems", launch.input_problems)
    return anchors


def stand_in_pair(_specification, training, seed, training_tensors, target_tensors) -> dict:
    """Return an untrained pair that depends on the labels. It proves orchestration only."""

    assert set(training_tensors) == set(training.labels)
    model = initialize_model(seed)
    state = state_dict_sha256(model)
    digest = hashlib.sha256(json.dumps(sorted(training.labels.items())).encode()).digest()
    model.head.bias.data.fill_(digest[0] / 256.0)
    keys = sorted(target_tensors)
    return {
        "seed": seed,
        "init_sha256": state,
        "epoch_order_sha256": [
            permutation_sha256(order) for order in epoch_permutations(list(training.labels), seed=seed)
        ],
        "predictions": {
            method: predict_probabilities(model, target_tensors, keys, method=method)
            for method in ("signed", "unsigned")
        },
        "fits": {method: SimpleNamespace(model=model) for method in ("signed", "unsigned")},
    }


def edit_json(path: Path, **changes) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**payload, **changes}), encoding="utf-8")


def _stand_in_build(folder: Path, patch: pytest.MonkeyPatch) -> dict[str, Path]:
    (folder / "build").mkdir()
    build = install_stand_in_build(folder / "build", patch, attested_by="generated test")
    install_stand_in_renderer(patch)
    return build


def _native_build(folder: Path, patch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Use the genuine library on this host. Only the operator statement is written by the test."""

    record = qualification.expected_record(qualification.observe_host())
    statement = {"statement": qualification.ATTESTATION, "by": "generated test"}
    local = folder / "local.json"
    local.write_text(json.dumps({**record, "operator_attestation": statement}), encoding="utf-8")
    return {
        "library": Path(LIBRARY),
        "build_record": Path(LIBRARY).with_name("compile.json"),
        "local_record": local,
    }
