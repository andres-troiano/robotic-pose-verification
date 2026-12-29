from __future__ import annotations

import json
from pathlib import Path

import pytest

from pose_verification.evaluation.observer_evidence import (
    verify_observer_record,
    write_observer_record,
)
from pose_verification.preprocessing.storage import IntegrityError


PROVENANCE = {
    "library_sha256": "lib",
    "source_sha256": "src",
    "binding_sha256": "bind",
    "compare_sha256": "cmp",
    "observer_sha256": "obs",
}


def _observation(key: str) -> dict[str, object]:
    return {
        "candidate_key": key,
        "equivalent": True,
        "first_divergence": None,
        "downstream_equal": True,
        "render": {
            "shape_match": True,
            "dtype_match": True,
            "silhouette_match": True,
            "background_match": True,
            "depth_exact": True,
            "max_abs_finite_error_mm": 0.0,
            "n_depth_mismatches": 0,
            "n_silhouette_mismatches": 0,
            "skipped_match": True,
            "reference_dtype": "float64",
            "candidate_dtype": "float64",
            "reference_shape": [4, 4],
            "candidate_shape": [4, 4],
        },
    }


def test_observer_record_verifies_contents_and_provenance(tmp_path: Path) -> None:
    path = tmp_path / "view_1.json"
    write_observer_record(
        path,
        view_key="tube_fitting|1|Ensenso|PPF|1",
        observations=[_observation("tube_fitting|1|Ensenso|PPF|1|0")],
        provenance=PROVENANCE,
    )
    verified = verify_observer_record(
        path,
        view_key="tube_fitting|1|Ensenso|PPF|1",
        expected_candidate_keys=["tube_fitting|1|Ensenso|PPF|1|0"],
        provenance=PROVENANCE,
    )
    assert verified["n_compared"] == 1
    assert verified["n_mismatch"] == 0


def test_legacy_observer_list_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "view_1.json"
    path.write_text(json.dumps([_observation("k")]) + "\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="provenance"):
        verify_observer_record(
            path,
            view_key="tube_fitting|1|Ensenso|PPF|1",
            expected_candidate_keys=["k"],
            provenance=PROVENANCE,
        )


def test_incomplete_or_corrupt_observer_evidence_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "view_1.json"
    write_observer_record(
        path,
        view_key="tube_fitting|1|Ensenso|PPF|1",
        observations=[_observation("tube_fitting|1|Ensenso|PPF|1|0")],
        provenance=PROVENANCE,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["observations"][0].pop("render")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IntegrityError, match="incomplete|missing"):
        verify_observer_record(
            path,
            view_key="tube_fitting|1|Ensenso|PPF|1",
            expected_candidate_keys=["tube_fitting|1|Ensenso|PPF|1|0"],
            provenance=PROVENANCE,
        )
    write_observer_record(
        path,
        view_key="tube_fitting|1|Ensenso|PPF|1",
        observations=[_observation("tube_fitting|1|Ensenso|PPF|1|0")],
        provenance=PROVENANCE,
    )
    with pytest.raises(IntegrityError, match="provenance"):
        verify_observer_record(
            path,
            view_key="tube_fitting|1|Ensenso|PPF|1",
            expected_candidate_keys=["tube_fitting|1|Ensenso|PPF|1|0"],
            provenance={**PROVENANCE, "library_sha256": "other"},
        )
