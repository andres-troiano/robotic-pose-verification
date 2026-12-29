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
    planned_units,
    seal_fold,
    seal_run,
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
    # Five sealed folds without a seal over the whole run are still not enough.
    with pytest.raises(ValueError, match="no seal over all five folds"):
        evaluate_sealed_transfer(tmp_path, spec, lambda t: calls.append(t))
    assert calls == []
    with pytest.raises(ValueError, match="already sealed"):
        seal_fold(tmp_path, manifest, bundles[0])


def test_stale_and_tampered_outputs_fail(tmp_path, synthetic) -> None:
    spec = packaged_specification()
    manifest = open_run(tmp_path, spec, input_fingerprint="inputs")
    assert open_run(tmp_path, spec, input_fingerprint="inputs") == manifest
    with pytest.raises(ValueError, match="does not match"):
        open_run(tmp_path, spec, input_fingerprint="other")


def test_changed_outputs_break_the_run_seal(tmp_path, synthetic) -> None:
    spec = packaged_specification()
    manifest = synthetic.sealed_run(tmp_path, spec, synthetic.cohort())
    seal = seal_run(tmp_path, spec)
    assert seal_run(tmp_path, spec) == seal and seal["n_paired_fits"] == 15
    assert len(load_sealed_folds(tmp_path, spec)) == 5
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


def _rewrite(folder, manifest, unit, file, change) -> None:
    """Forge one output and its completion marker, so only the content checks remain."""

    payload = json.loads((folder / file).read_text(encoding="utf-8"))
    change(payload)
    (folder / file).write_text(json.dumps(payload), encoding="utf-8")
    outputs = list(json.loads((folder / "COMPLETE.json").read_text(encoding="utf-8"))["outputs"])
    (folder / "COMPLETE.json").unlink()
    complete_unit(folder, manifest, unit, outputs)


def _swap_winner(decisions) -> None:
    row = next(r for r in decisions["signed/always_forward"] if len(r["ranked_eligible_keys"]) > 1)
    row["winner_key"] = row["ranked_eligible_keys"][1]


def _change_first(values) -> None:
    key = next(iter(values))
    values[key] = 0.5 * values[key] + 0.01


@pytest.mark.parametrize(
    "unit, file, change, message",
    [
        ("fold/gear", "decisions.json", _swap_winner, "do not follow"),
        ("fold/gear", "predictions.json", lambda p: _change_first(p["ranking"]["signed"]), "differ from"),
        ("fold/gear", "predictions.json", lambda p: p.update(fold="eye_bolt"), "another fold"),
        ("baselines/gear", "predictions.json",
         lambda p: _change_first(p["predictions"]["constant"]), "differ from its unit outputs"),
        ("seed/gear/17", "predictions.json",
         lambda p: _change_first(p["predictions"]["signed"]), "differ from its unit outputs"),
        ("seed/gear/17", "predictions.json", lambda p: p.update(seed=29), "another seed"),
        ("seed/gear/17", "predictions.json", lambda p: p.update(init_sha256="x"), "one initial state"),
        ("seed/gear/17", "predictions.json", lambda p: p.update(fold="eye_bolt"), "other fold inputs"),
        ("inputs/gear", "fold_inputs.json",
         lambda p: p["label_partitions"].update(zigzag="x"), "different labels"),
        ("inputs/gear", "fold_inputs.json",
         lambda p: p["label_partitions"].update(gear="x"), "exactly its training labels"),
    ],
)
def test_consistent_looking_units_must_still_agree(
    tmp_path, synthetic, unit, file, change, message
) -> None:
    spec = packaged_specification()
    manifest = synthetic.sealed_run(tmp_path, spec, synthetic.cohort())
    folder = next(item[1] for item in planned_units(tmp_path, spec) if item[0] == unit)
    _rewrite(folder, manifest, unit, file, change)
    with pytest.raises(ValueError, match=message):
        seal_run(tmp_path, spec)
    assert not (tmp_path / "SEALED.json").exists()


@pytest.mark.parametrize("unit", ["inputs/gear", "baselines/gear", "seed/gear/43", "fold/gear"])
def test_four_complete_folds_cannot_be_sealed_as_five(tmp_path, synthetic, unit) -> None:
    spec = packaged_specification()
    synthetic.sealed_run(tmp_path, spec, synthetic.cohort())
    seal = seal_run(tmp_path, spec)
    folder = next(item[1] for item in planned_units(tmp_path, spec) if item[0] == unit)
    folder.rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="not complete|every fold is sealed"):
        load_sealed_folds(tmp_path, spec)
    (tmp_path / "SEALED.json").unlink()
    with pytest.raises(ValueError, match="is not complete"):
        seal_run(tmp_path, spec)
    # A seal that lists only four folds does not help either.
    seal["folds"].pop("gear")
    (tmp_path / "SEALED.json").write_text(json.dumps(seal), encoding="utf-8")
    with pytest.raises(ValueError):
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
