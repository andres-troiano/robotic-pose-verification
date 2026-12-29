"""The genuine compiled renderer on the transfer branch, from generated files to the seal.

It has its own module because the other driver tests replace the qualified build.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation import transfer_run
from pose_verification.protocol.sealing import load_sealed_folds
from pose_verification.protocol.specification import TRANSFER_TARGETS

from seven_category_fixtures import LIBRARY, NATIVE_SKIP
from transfer_run_fixtures import build_transfer_case, stand_in_pair
from verified_input_fixtures import SPECIFICATION


@pytest.mark.skipif(NATIVE_SKIP is not None, reason=str(NATIVE_SKIP))
def test_native_and_reference_runs_seal_equal_predictions(tmp_path) -> None:
    """Rendering and parity are genuine. The network pairs are untrained stand-ins."""

    runs = {}
    for name in ("reference", "native"):
        folder = tmp_path / name
        folder.mkdir()
        with pytest.MonkeyPatch.context() as patch:
            case = build_transfer_case(folder.resolve(), patch, native=name == "native")
            patch.setattr(transfer_run, "fit_fold_spatial_pair", stand_in_pair)
            runs[name] = tmp_path / f"{name}_run"
            assert case.run(runs[name], case.derive().gates)["status"] == "complete"
    parity = json.loads((tmp_path / "native/features/renderer_parity.json").read_text())
    assert parity["renderer_identity"]["library_sha256"] == sha256_file(Path(LIBRARY))
    assert parity["scope"] == "transfer" and parity["result"]["passed"] is True
    assert parity["comparisons"]
    for target in TRANSFER_TARGETS:
        for name in ("predictions.json", "decisions.json"):
            path = f"folds/{target}/sealed/{name}"
            assert (runs["native"] / path).read_bytes() == (runs["reference"] / path).read_bytes()


@pytest.mark.skipif(NATIVE_SKIP is not None, reason=str(NATIVE_SKIP))
def test_native_features_and_frozen_networks_reach_the_seal(tmp_path) -> None:
    """Renderer, parity, cache, labels and all 15 network pairs are genuine on generated inputs."""

    run = tmp_path / "run"
    with pytest.MonkeyPatch.context() as patch:
        case = build_transfer_case(tmp_path.resolve(), patch, native=True)
        gates = case.derive().gates
        assert case.run(run, gates)["status"] == "complete"
    launch = json.loads((run / "launch.json").read_text())
    assert launch["renderer_identity"]["library_sha256"] == sha256_file(Path(LIBRARY))
    assert json.loads((run / "SEALED.json").read_text())["n_paired_fits"] == 15
    assert tuple(load_sealed_folds(run, SPECIFICATION)) == TRANSFER_TARGETS
    for path in run.glob("folds/*/seeds/*/predictions.json"):
        pair = json.loads(path.read_text())
        assert len({pair["init_sha256"], *pair["final_state_sha256"].values()}) == 3
    # With the real anchors back in place the same files qualify nothing.
    with pytest.raises(ValueError):
        case.run(run, gates, resume=True)
