"""The outer driver on generated files, from gates to sealed predictions.

``genuine`` runs the frozen models for all 15 pairs. The other tests examine order, access
and refusals, and use ``stand_in_pair``, which trains nothing and says so in its name.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from pose_verification.datasets.category_plan import ScopeError
from pose_verification.evaluation import preparation_gates, transfer_run
from pose_verification.evaluation.run_guard import IdentityError
from pose_verification.models.features import agreement_given_valid
from pose_verification.models.spatial_cnn import N_EPOCHS
from pose_verification.protocol import input_verification, launch, preparation, sealing
from pose_verification.protocol.launch import OUTSTANDING_GATES
from pose_verification.protocol.sealing import (
    complete_unit,
    load_sealed_folds,
    planned_units,
    seal_run,
)
from pose_verification.protocol.specification import (
    DECISION_METHODS,
    EXPLORATORY_METHOD,
    PROBABILITY_METHODS,
    TRANSFER_TARGETS,
)

from feature_fixtures import recorded_opens
from seven_category_fixtures import identities
from transfer_run_fixtures import TransferCase, build_transfer_case, edit_json, stand_in_pair
from verified_input_fixtures import SPECIFICATION

SEEDS = (17, 29, 43)
REAL_ANCHORS = {
    (preparation, "QUALIFICATION"): preparation.QUALIFICATION,
    (preparation, "recorded_anchors"): preparation.recorded_anchors,
    (input_verification, "packaged_issuance"): input_verification.packaged_issuance,
    (launch, "planned_input_files"): launch.planned_input_files,
    (preparation_gates, "specification_counts"): preparation_gates.specification_counts,
}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contents(run: Path) -> dict[str, bytes]:
    """Every scientific output. Status and log differ between invocations by design."""

    skipped = {"run_status.json", "progress.log"}
    return {
        str(path.relative_to(run)): path.read_bytes()
        for path in sorted(run.rglob("*"))
        if path.is_file() and path.name not in skipped and "incomplete" not in path.parts
    }


@pytest.fixture(scope="module")
def case(tmp_path_factory) -> TransferCase:
    with pytest.MonkeyPatch.context() as patch:
        yield build_transfer_case(tmp_path_factory.mktemp("outer").resolve(), patch)


@pytest.fixture(scope="module")
def gates(case) -> dict:
    return case.derive().gates


@pytest.fixture
def stand_in(monkeypatch) -> list[tuple[str, int]]:
    jobs = []

    def fit(specification, training, seed, *tensors):
        jobs.append((training.fold.target, seed))
        return stand_in_pair(specification, training, seed, *tensors)

    monkeypatch.setattr(transfer_run, "fit_fold_spatial_pair", fit)
    return jobs


@pytest.fixture(scope="module")
def finished(case, gates, tmp_path_factory) -> Path:
    """One uninterrupted run with the untrained stand-in. Tests copy it before any change."""

    run = tmp_path_factory.mktemp("finished") / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(transfer_run, "fit_fold_spatial_pair", stand_in_pair)
        assert case.run(run, gates)["status"] == "complete"
    return run


@pytest.fixture(scope="module")
def genuine(case, gates, tmp_path_factory) -> Path:
    """All five folds with the frozen models, stopped twice and resumed."""

    run = tmp_path_factory.mktemp("genuine") / "run"
    assert case.run(run, gates, max_new_pairs=2)["status"] == "partial"
    fit, calls = transfer_run.fit_fold_spatial_pair, []

    def stopped(*arguments):
        calls.append(None)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return fit(*arguments)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(transfer_run, "fit_fold_spatial_pair", stopped)
        with pytest.raises(KeyboardInterrupt):
            case.run(run, gates, resume=True)
    assert _json(run / "run_status.json")["status"] == "interrupted"
    assert case.run(run, gates, resume=True)["status"] == "complete"
    return run


def test_frozen_models_complete_and_seal_five_folds(case, genuine) -> None:
    status, seal = _json(genuine / "run_status.json"), _json(genuine / "SEALED.json")
    assert status["completed_units"] == status["planned_units"] == 30 and status["sealed"]
    assert list(seal["folds"]) == sorted(TRANSFER_TARGETS) and seal["n_paired_fits"] == 15
    assert seal["outcomes_computed"] is False
    record = _json(genuine / "launch.json")
    assert record["paired_jobs"] == [[target, seed] for target in TRANSFER_TARGETS for seed in SEEDS]
    assert record["authorizes_evaluation"] is False
    for target in TRANSFER_TARGETS:
        for seed in SEEDS:
            pair = _json(genuine / f"folds/{target}/seeds/seed_{seed}/predictions.json")
            assert len(pair["epoch_order_sha256"]) == N_EPOCHS == 12
            states = pair["final_state_sha256"]
            assert len({pair["init_sha256"], states["signed"], states["unsigned"]}) == 3
    assert (genuine.stat().st_mode & 0o777) == 0o700
    assert len(load_sealed_folds(genuine, SPECIFICATION)) == 5


def test_genuine_pair_is_the_same_without_an_interruption(case, gates, genuine, tmp_path) -> None:
    run = tmp_path / "run"
    assert case.run(run, gates, max_new_pairs=1)["status"] == "partial"
    clean, resumed = _contents(run), _contents(genuine)
    assert "folds/chrome_screw/seeds/seed_17/signed.pt" in clean
    assert all(resumed[name] == payload for name, payload in clean.items())


def test_sealed_decisions_follow_the_frozen_rules(case, genuine) -> None:
    bundles = load_sealed_folds(genuine, SPECIFICATION)
    cohort = case.derive().cohort
    ties = 0
    for target, bundle in bundles.items():
        predictions, decisions = bundle["predictions"], bundle["decisions"]
        members = cohort.subset((target,))
        assert [row[0] for row in predictions["views"]] == members.view_keys
        assert [row[0] for row in predictions["candidates"]] == [
            item.candidate_key for item in members.candidates
        ]
        ranking, probability = predictions["ranking"], predictions["probabilities"]
        for item in members.eligible_candidates():
            key = item.candidate_key
            # Raw support ranks G. Its isotonic probability only decides the threshold.
            assert ranking["geometric_support"][key] == item.features.support
            assert ranking["agreement_given_valid"][key] == agreement_given_valid(item.features)
            for method in ("signed", "unsigned"):
                seeds = predictions["seed_probabilities"][method]
                assert probability[method][key] == sum(seeds[str(s)][key] for s in SEEDS) / 3
        for item in members.candidates:
            assert (item.candidate_key in probability["signed"]) == item.valid_transform
            if item.off_image:
                assert {values[item.candidate_key] for values in probability.values()} == {0.0}
        for name, rows in decisions.items():
            assert [row["view_key"] for row in rows] == members.view_keys
            for row in rows:
                if row["empty"] or row["all_ineligible"]:
                    assert row["winner_key"] is None and row["forwarded"] is False
                elif name == "geometric_support/probability_threshold":
                    chosen = probability["geometric_support"][row["winner_key"]]
                    assert row["winner_score"] == chosen and row["forwarded"] == (chosen >= 0.9)
        ties += sum(row["tie_broken"] for row in decisions["signed/always_forward"])
    # The generator repeats one pose, so exact ties are really exercised.
    assert ties > 0
    assert any(row["empty"] for row in bundles["din_connector"]["decisions"]["signed/always_forward"])


def test_seal_keeps_every_input_of_a_later_evaluation(case, genuine) -> None:
    """The constant comparator and all decision inputs come back without a fit or a label."""

    with recorded_opens() as opened:
        bundles = load_sealed_folds(genuine, SPECIFICATION)
    assert not [path for path in opened if str(case.folder) in path]
    prepared = case.derive()
    for fold in transfer_run.folds_from_specification(SPECIFICATION):
        predictions = bundles[fold.target]["predictions"]
        assert tuple(predictions["probabilities"]) == tuple(sorted(PROBABILITY_METHODS))
        assert set(predictions["ranking"]) == {*DECISION_METHODS, EXPLORATORY_METHOD}
        assert sealing.fold_decisions(SPECIFICATION, predictions) == bundles[fold.target]["decisions"]
        labels = transfer_run.FoldLabels(case.labels, fold, prepared.cohort, prepared.label_provenance)
        training = transfer_run.training_set(prepared.cohort, fold, labels)
        weights = training.weights
        prevalence = sum(weights[key] for key, value in training.labels.items() if value)
        eligible = {item.candidate_key for item in prepared.cohort.subset((fold.target,)).eligible_candidates()}
        constant = {predictions["probabilities"]["constant"][key] for key in eligible}
        assert len(constant) == 1
        assert constant.pop() == pytest.approx(prevalence / sum(weights.values()), abs=1e-12)


def test_records_and_logs_hold_no_label_or_comparison(genuine) -> None:
    log = (genuine / "progress.log").read_text(encoding="utf-8").splitlines()
    names = {unit for unit, _folder, _files in planned_units(genuine, SPECIFICATION)}
    assert {line.split(" ", 1)[1].rsplit(" ", 1)[1] for line in log} == names
    words = ("brier", "risk", "prevalence", "accuracy", "loss", "correct", "outcome_")
    for path in genuine.rglob("*.json"):
        text = path.read_text(encoding="utf-8").lower()
        assert not [word for word in words if f'"{word}' in text], path
    for path in genuine.rglob("fold_inputs.json"):
        assert not any(isinstance(value, float) for value in _json(path).values())


@pytest.mark.parametrize("target", TRANSFER_TARGETS)
def test_interrupted_and_clean_runs_are_equal(case, gates, finished, stand_in, tmp_path, monkeypatch, target) -> None:
    """Stop inside a pair, before two markers and before the run seal, then resume."""

    run = tmp_path / "run"
    checkpoint = (target, "seeds", "seed_17", "unsigned.pt")
    steps = (
        (transfer_run, "write_bytes_once", lambda path, _payload: path.parts[-4:] == checkpoint),
        (transfer_run, "complete_unit", lambda *arguments: arguments[2] == f"seed/{target}/43"),
        # Both fold files are written here, but not their marker.
        (sealing, "complete_unit", lambda *arguments: arguments[2] == f"fold/{target}"),
        (transfer_run, "seal_run", lambda *_arguments: True),
    )
    for module, name, reached in steps:
        original = getattr(module, name)

        def stopped(*arguments, _original=original, _reached=reached):
            if _reached(*arguments):
                raise KeyboardInterrupt
            return _original(*arguments)

        with monkeypatch.context() as patch:
            patch.setattr(module, name, stopped)
            with pytest.raises(KeyboardInterrupt):
                case.run(run, gates, resume=run.exists())
        assert _json(run / "run_status.json")["status"] == "interrupted"
        assert not (run / "SEALED.json").exists()
        with pytest.raises(ValueError):
            load_sealed_folds(run, SPECIFICATION)
    kept = {path.name for path in (run / "incomplete").iterdir()}
    assert kept == {
        f"seed_{target}_17-0001", f"seed_{target}_43-0001", f"fold_{target}-0001"
    }
    assert case.run(run, gates, resume=True)["status"] == "complete"
    assert _contents(run) == _contents(finished)


def test_partial_run_is_never_presented_as_complete(case, gates, stand_in, tmp_path) -> None:
    run = tmp_path / "run"
    status = case.run(run, gates, max_new_pairs=14)
    assert status["status"] == "partial" and status["sealed"] is False
    assert status["next_unit"] == "seed/gear/43" and len(stand_in) == 14
    with pytest.raises(ValueError, match="every fold is sealed: gear"):
        load_sealed_folds(run, SPECIFICATION)
    with pytest.raises(ValueError, match="is not complete"):
        seal_run(run, SPECIFICATION)
    assert case.run(run, gates, resume=True)["status"] == "complete"
    assert stand_in == [(target, seed) for target in TRANSFER_TARGETS for seed in SEEDS]
    before = _contents(run)
    assert case.run(run, gates, resume=True)["status"] == "complete"
    assert len(stand_in) == 15 and _contents(run) == before


def test_each_fold_runs_without_its_target_labels(case, gates, finished, stand_in, tmp_path, monkeypatch) -> None:
    """The target folder is absent while its fold runs, and nothing even tries to open it."""

    labels = Path(shutil.copytree(case.labels, tmp_path / "labels"))
    run_fold, seen = transfer_run._Run._run_fold, []

    def isolated(self, fold, prepared, labels_dir):
        (labels / fold.target).rename(tmp_path / "hidden")
        try:
            with recorded_opens() as opened:
                run_fold(self, fold, prepared, labels_dir)
        finally:
            (tmp_path / "hidden").rename(labels / fold.target)
        used = {Path(path).relative_to(labels).parts[0] for path in opened if str(labels) in path}
        assert used == set(fold.training)
        assert not [path for path in opened if path.endswith("diagnostic.csv")]
        seen.append(fold.target)

    monkeypatch.setattr(transfer_run._Run, "_run_fold", isolated)
    assert case.run(tmp_path / "run", gates, labels_dir=labels)["status"] == "complete"
    assert tuple(seen) == TRANSFER_TARGETS
    skipped = {"launch.json", "run_manifest.json", "SEALED.json"}
    fold_files = [
        {name: value for name, value in _contents(run).items() if Path(name).name not in skipped}
        for run in (tmp_path / "run", finished)
    ]
    outputs = [
        {name: value for name, value in files.items() if not name.endswith("COMPLETE.json")}
        for files in fold_files
    ]
    assert outputs[0] == outputs[1]


def _flip_labels(labels: Path, category: str) -> None:
    path = labels / category / "operational.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["label_10pct"] = str(row["label_10pct"] != "True")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    files = _json(path.with_name("index.json"))["files"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    edit_json(path.with_name("index.json"), files={**files, path.name: digest})


def test_target_labels_change_only_the_folds_that_train_on_them(case, gates, finished, stand_in, tmp_path) -> None:
    labels = Path(shutil.copytree(case.labels, tmp_path / "labels"))
    _flip_labels(labels, "eye_bolt")
    run = tmp_path / "run"
    assert case.run(run, gates, labels_dir=labels)["status"] == "complete"
    for target in TRANSFER_TARGETS:
        same = [
            (run / f"folds/{target}/{name}").read_bytes()
            == (finished / f"folds/{target}/{name}").read_bytes()
            for name in ("inputs/fold_inputs.json", "sealed/predictions.json", "sealed/decisions.json")
        ]
        # Other folds legitimately learn from these labels.
        assert same[:2] == [target == "eye_bolt"] * 2
        assert target != "eye_bolt" or same[2]


def test_fold_labels_refuse_the_target_before_any_file(case) -> None:
    prepared = case.derive()
    fold = transfer_run.folds_from_specification(SPECIFICATION)[0]
    labels = transfer_run.FoldLabels(case.labels, fold, prepared.cohort, prepared.label_provenance)
    with recorded_opens() as opened, pytest.raises(ScopeError, match="may not open labels"):
        labels(fold.target)
    assert not opened


def test_seal_opens_only_the_run(case, finished, tmp_path) -> None:
    run = Path(shutil.copytree(finished, tmp_path / "run"))
    (run / "SEALED.json").unlink()
    with recorded_opens() as opened:
        seal_run(run, SPECIFICATION)
    assert not [path for path in opened if str(case.folder) in path]
    assert (run / "SEALED.json").read_bytes() == (finished / "SEALED.json").read_bytes()


def _without(name):
    return lambda gates: gates.pop(name)


@pytest.mark.parametrize(
    "change, message",
    [
        *((_without(name), f"outstanding gate: {name}") for name in OUTSTANDING_GATES),
        (lambda g: g.update(bounded_memory_cache={"status": "passed"}), "another version"),
        (lambda g: g["bounded_memory_cache"].update(lock_sha256="0"), "another version"),
        (lambda g: g["bounded_memory_cache"].update(scope="synthetic_transfer"), "stand in"),
        (lambda g: g["isolated_reconstruction"].update(parity_sha256="0"), "not supported"),
    ],
)
def test_missing_or_edited_gates_block_every_label_and_fit(case, gates, stand_in, tmp_path, change, message) -> None:
    changed = copy.deepcopy(gates)
    change(changed)
    with recorded_opens() as opened, pytest.raises(ValueError, match=message):
        case.run(tmp_path / "run", changed)
    assert not stand_in and not (tmp_path / "run").exists()
    assert not [path for path in opened if str(case.labels) in path]


def test_equal_unsupported_gates_do_not_start_the_driver(case, gates, finished, stand_in, tmp_path) -> None:
    """The launch rule compares two records. The driver never takes the second from a caller."""

    forged = copy.deepcopy(gates)
    for record in forged.values():
        record["reserved"] = {"run_dir": "invented"}
    evidence, prepared = case.common["evidence"], case.derive()
    launch.require_transfer_launch(
        specification=SPECIFICATION,
        lock_sha256=identities()["lock_sha256"],
        compatibility=evidence.compatibility,
        expected_compatibility=evidence.expected_compatibility,
        input_check=evidence.inputs.input_check,
        additional_scenes=evidence.inputs.additional_scenes,
        gates=forged,
        expected_gates=copy.deepcopy(forged),
        parity=prepared.parity,
    )
    run = Path(shutil.copytree(finished, tmp_path / "run"))
    before = _contents(run)
    for output, resume in ((tmp_path / "new", False), (run, True)):
        with recorded_opens() as opened, pytest.raises(ValueError, match="not supported by the prepared"):
            case.run(output, forged, resume=resume)
        assert not [path for path in opened if str(case.labels) in path]
        with pytest.raises(TypeError, match="expected_gates"):
            case.run(output, forged, resume=resume, expected_gates=copy.deepcopy(forged))
    assert not stand_in and not (tmp_path / "new").exists() and _contents(run) == before


def test_resume_checks_the_evidence_again_before_any_reuse(case, gates, finished, stand_in, tmp_path) -> None:
    run = Path(shutil.copytree(finished, tmp_path / "run"))
    before = _contents(run)
    evidence = case.common["evidence"]
    stale = replace(evidence.inputs, payload={**evidence.inputs.payload, "lock_sha256": "0" * 64})
    parity = case.features / "renderer_parity.json"
    kept = parity.read_bytes()
    lock = {**identities(), "lock_sha256": "0" * 64}
    other = copy.deepcopy(SPECIFICATION)
    other["models"]["spatial"]["fitting"]["epochs"] = 1
    for changes in (
        {"identities": lock},
        {"specification": other},
        {"evidence": replace(evidence, inputs=stale)},
        {"evidence": replace(evidence, expected_compatibility=None)},
        {"gates": {}},
        {"scope": "synthetic_transfer"},
        {"parity": True},
    ):
        if changes.pop("parity", None):
            payload = json.loads(kept)
            payload["comparisons"].pop()
            parity.write_text(json.dumps(payload), encoding="utf-8")
        try:
            with recorded_opens() as opened, pytest.raises(ValueError):
                case.run(run, **{"gates": gates, **changes}, resume=True)
        finally:
            parity.write_bytes(kept)
        assert not [path for path in opened if str(case.labels) in path]
    assert not stand_in and _contents(run) == before


def _forge(run: Path, unit: str, change) -> None:
    """Change a finished unit and write a matching marker, so its hash does not reveal it."""

    folder, files = next(item[1:] for item in planned_units(run, SPECIFICATION) if item[0] == unit)
    change(folder)
    (folder / "COMPLETE.json").unlink()
    complete_unit(folder, _json(run / "run_manifest.json"), unit, files)


def _unit(name: str) -> str:
    kind, target, *seed = name.split("/")
    return f"folds/{target}/" + (f"seeds/seed_{seed[0]}" if seed else {"fold": "sealed"}.get(kind, kind))


def _copy_from(source: str):
    def change(folder: Path) -> None:
        run = folder.parents[len(folder.parts) - folder.parts.index("folds") - 1]
        shutil.rmtree(folder)
        shutil.copytree(run / source, folder)

    return change


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda run: (run / _unit("seed/gear/17") / "predictions.json").unlink(), "does not match"),
        (lambda run: (run / _unit("seed/gear/17") / "signed.pt").write_bytes(b"x"), "does not match"),
        (lambda run: (run / _unit("seed/gear/17") / "COMPLETE.json").unlink(), "unit is missing"),
        (lambda run: shutil.rmtree(run / _unit("seed/eye_bolt/29")), "unit is missing"),
        (lambda run: shutil.rmtree(run / "folds/gear"), "unit is missing"),
        (lambda run: (run / _unit("seed/gear/17") / "extra").write_text("x"), "declared outputs"),
        (lambda run: _forge(run, "seed/gear/17", _copy_from(_unit("seed/eye_bolt/17"))), "another unit"),
        (lambda run: _forge(run, "seed/gear/17", _copy_from(_unit("seed/gear/29"))), "another unit"),
        (lambda run: _forge(run, "baselines/gear", _copy_from(_unit("baselines/eye_bolt"))), "belong"),
        (lambda run: _forge(run, "fold/gear", _copy_from(_unit("fold/eye_bolt"))), "differ from its"),
        (
            lambda run: _forge(
                run, "seed/gear/17",
                lambda folder: shutil.copy(
                    folder.with_name("seed_29") / "signed.pt", folder / "signed.pt"
                ),
            ),
            "another signed checkpoint",
        ),
        (lambda run: edit_json(run / "launch.json", parity_sha256="0"), "other evidence: parity"),
        (lambda run: edit_json(run / "SEALED.json", n_paired_fits=12), "seal is stale"),
    ],
)
def test_damaged_or_mixed_outputs_stop_a_resume(case, gates, finished, stand_in, tmp_path, damage, message) -> None:
    run = Path(shutil.copytree(finished, tmp_path / "run"))
    damage(run)
    before = _contents(run)
    with pytest.raises(ValueError, match=message):
        case.run(run, gates, resume=True)
    # Nothing is repaired, fitted again or overwritten.
    assert not stand_in and _contents(run) == before


def test_changed_fitting_labels_stop_a_resume(case, gates, stand_in, tmp_path) -> None:
    labels = Path(shutil.copytree(case.labels, tmp_path / "labels"))
    run = tmp_path / "run"
    case.run(run, gates, labels_dir=labels, max_new_pairs=1)
    _flip_labels(labels, "zigzag")
    with pytest.raises(ValueError, match="fold inputs of chrome_screw changed"):
        case.run(run, gates, labels_dir=labels, resume=True)
    assert len(stand_in) == 1 and _json(run / "run_status.json")["status"] == "failed"


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("category, folds_before", [("zigzag", 0), ("chrome_screw", 1)])
def test_edited_labels_with_their_old_index_stop_the_fold(
    case, gates, stand_in, tmp_path, category, folds_before, resume
) -> None:
    """The fold that needs the file stops before a fit or reuse. An earlier fold never opens it."""

    labels = Path(shutil.copytree(case.labels, tmp_path / "labels"))
    run, path = tmp_path / "run", labels / category / "operational.csv"
    if resume:
        case.run(run, gates, labels_dir=labels, max_new_pairs=4)
    fitted, kept = len(stand_in), _contents(run) if resume else {}
    index = path.with_name("index.json").read_bytes()
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("True", "False"), encoding="utf-8")
    assert path.read_text(encoding="utf-8") != text
    with pytest.raises(ValueError, match=f"label partition file changed: {category}/operational"):
        case.run(run, gates, labels_dir=labels, resume=resume)
    assert path.with_name("index.json").read_bytes() == index
    assert len(stand_in) == max(fitted, 3 * folds_before)
    after = _contents(run)
    assert all(after[name] == payload for name, payload in kept.items())
    assert not list((run / "folds").glob("eye_bolt/*")) and not (run / "SEALED.json").exists()


@pytest.mark.parametrize("category", ["tube_fitting", "zigzag", "gear"])
@pytest.mark.parametrize(
    "field", ["preparation_sha256", "geometry_record_sha256", "lock_sha256", None]
)
def test_labels_of_other_evidence_are_refused(case, gates, stand_in, tmp_path, category, field) -> None:
    """Development and reserved partitions need the same provenance. ``None`` removes it."""

    labels = Path(shutil.copytree(case.labels, tmp_path / "labels"))
    path = labels / category / "index.json"
    provenance = None if field is None else {**_json(path)["provenance"], field: "0"}
    edit_json(path, provenance=provenance)
    with pytest.raises(ValueError, match=f"labels of {category} were made from other evidence"):
        case.run(tmp_path / "run", gates, labels_dir=labels)
    assert not stand_in


def test_conflicting_starts_are_refused(case, gates, finished, stand_in, tmp_path, monkeypatch) -> None:
    run = Path(shutil.copytree(finished, tmp_path / "run"))
    for options, message in (
        ({"output_dir": run}, "refusing to reuse"),
        ({"output_dir": tmp_path / "none", "resume": True}, "without a stored run manifest"),
        ({"output_dir": case.features / "run"}, "outside the input directories"),
        ({"output_dir": tmp_path / "new", "max_new_pairs": 0}, "must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            case.run(options.pop("output_dir"), gates, **options)
    with transfer_run._only_writer(run), pytest.raises(IdentityError, match="another process"):
        case.run(run, gates, resume=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.raises(IdentityError, match="one-thread"):
        case.run(tmp_path / "new", gates)
    assert not stand_in and not (tmp_path / "new").exists() and _contents(run) == _contents(finished)


def test_failed_fit_stops_the_run_and_keeps_its_evidence(case, gates, tmp_path, monkeypatch) -> None:
    def broken(*arguments):
        result = stand_in_pair(*arguments)
        result["predictions"]["signed"].popitem()
        return result

    run = tmp_path / "run"
    monkeypatch.setattr(transfer_run, "fit_fold_spatial_pair", broken)
    with pytest.raises(ValueError, match="do not match the eligible"):
        case.run(run, gates)
    status = _json(run / "run_status.json")
    assert status["status"] == "failed" and status["next_unit"] == "seed/chrome_screw/17"
    monkeypatch.setattr(transfer_run, "fit_fold_spatial_pair", stand_in_pair)
    assert case.run(run, gates, resume=True)["status"] == "complete"
    assert [path.name for path in (run / "incomplete").iterdir()] == ["seed_chrome_screw_17-0001"]


@pytest.mark.parametrize("anchor", list(REAL_ANCHORS), ids=lambda item: item[1])
def test_finished_generated_run_cannot_reach_a_real_one(case, gates, finished, stand_in, tmp_path, monkeypatch, anchor) -> None:
    """Putting back any single real anchor is enough to refuse the same generated evidence."""

    module, name = anchor
    monkeypatch.setattr(module, name, REAL_ANCHORS[anchor])
    run = Path(shutil.copytree(finished, tmp_path / "run"))
    for options in ({"output": run, "resume": True}, {"output": tmp_path / "new"}):
        with recorded_opens() as opened, pytest.raises(ValueError):
            case.run(options.pop("output"), gates, **options)
        assert not [path for path in opened if str(case.labels) in path]
    assert not stand_in and not (tmp_path / "new").exists()
