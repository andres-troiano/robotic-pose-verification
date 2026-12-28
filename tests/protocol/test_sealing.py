import json

import pytest

from pose_verification.evaluation.transfer import evaluate_sealed_transfer
from pose_verification.protocol.folds import Candidate, Cohort, View, folds_from_specification, split_fold
from pose_verification.protocol.sealing import (
    build_fold_predictions,
    complete_unit,
    completed_unit,
    fold_dir,
    integrity_report,
    load_sealed_folds,
    open_run,
    seal_fold,
    seed_dir,
)
from pose_verification.protocol.specification import packaged_specification


def _bundles(synthetic, spec):
    cohort = synthetic.cohort()
    for fold in folds_from_specification(spec):
        _t, target = split_fold(cohort, fold)
        yield build_fold_predictions(spec, fold, target, *synthetic.scores(target))


def test_evaluation_waits_for_every_sealed_fold(tmp_path, synthetic) -> None:
    spec = packaged_specification()
    manifest = open_run(tmp_path, spec, input_fingerprint="inputs")
    bundles = list(_bundles(synthetic, spec))
    for bundle in bundles[:-1]:
        seal_fold(tmp_path, manifest, bundle)
    calls = []
    with pytest.raises(ValueError, match="every fold is sealed"):
        evaluate_sealed_transfer(tmp_path, spec, lambda t: calls.append(t))
    assert calls == []
    report = integrity_report(tmp_path, manifest)
    assert report["gear"] == {"sealed": False}
    assert set(report["chrome_screw"]) == {"sealed", "views", "valid_candidates"}
    seal_fold(tmp_path, manifest, bundles[-1])
    assert len(load_sealed_folds(tmp_path, spec)) == 5
    with pytest.raises(ValueError, match="already sealed"):
        seal_fold(tmp_path, manifest, bundles[0])


def test_stale_and_tampered_outputs_fail(tmp_path, synthetic) -> None:
    spec = packaged_specification()
    manifest = open_run(tmp_path, spec, input_fingerprint="inputs")
    assert open_run(tmp_path, spec, input_fingerprint="inputs") == manifest
    with pytest.raises(ValueError, match="does not match"):
        open_run(tmp_path, spec, input_fingerprint="other")
    for bundle in _bundles(synthetic, spec):
        seal_fold(tmp_path, manifest, bundle)
    path = fold_dir(tmp_path, "gear") / "decisions.json"
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="does not match its completion marker"):
        load_sealed_folds(tmp_path, spec)
    path.write_bytes(original)
    stale = dict(manifest, specification_fingerprint="0" * 64)
    (tmp_path / "run_manifest.json").write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="stale run manifest"):
        load_sealed_folds(tmp_path, spec)


def test_seed_units_resume_only_when_verified(tmp_path) -> None:
    spec = packaged_specification()
    manifest = open_run(tmp_path, spec, input_fingerprint="inputs")
    directory = seed_dir(tmp_path, "gear", 17)
    directory.mkdir(parents=True)
    (directory / "model.bin").write_bytes(b"partial")
    assert completed_unit(directory, manifest, "seed/gear/17") is None
    assert not directory.exists()
    directory.mkdir(parents=True)
    (directory / "model.bin").write_bytes(b"done")
    complete_unit(directory, manifest, "seed/gear/17", ["model.bin"])
    assert completed_unit(directory, manifest, "seed/gear/17") is not None
    with pytest.raises(ValueError, match="stale"):
        completed_unit(directory, dict(manifest, input_fingerprint="x"), "seed/gear/17")


def test_off_image_scores_and_seed_requirements(synthetic) -> None:
    spec = packaged_specification()
    fold = folds_from_specification(spec)[0]
    view = View(f"{fold.target}|1|Ensenso|PPF|0", fold.target, 1)
    on = f"{view.view_key}|0"
    off = f"{view.view_key}|1"
    target = Cohort(
        (view,),
        (
            Candidate(on, view.view_key, True, False, synthetic.features(on, view.view_key, 0.8)),
            Candidate(off, view.view_key, True, True),
            Candidate(f"{view.view_key}|2", view.view_key, False),
        ),
    )
    baselines, seeds = synthetic.scores(target)
    bundle = build_fold_predictions(spec, fold, target, baselines, seeds)
    for values in bundle["predictions"]["probabilities"].values():
        assert set(values) == {on, off}
        assert values[off] == 0.0
    assert bundle["decisions"]["signed/always_forward"][0]["winner_key"] == on
    seeds["signed"].pop(43)
    with pytest.raises(ValueError, match="locked seeds"):
        build_fold_predictions(spec, fold, target, baselines, seeds)
