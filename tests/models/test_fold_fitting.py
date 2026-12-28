import numpy as np
import pytest

from pose_verification.models.fold_fitting import fit_fold_spatial_pair
from pose_verification.protocol.folds import Candidate, Cohort, View, folds_from_specification, training_set
from pose_verification.protocol.specification import packaged_specification


def _tiny(synthetic):
    spec = packaged_specification()
    fold = folds_from_specification(spec)[0]
    views, candidates = [], []
    for i, category in enumerate((*fold.training, fold.target)):
        view = View(f"{category}|1|Ensenso|PPF|0", category, 1)
        key = f"{view.view_key}|0"
        views.append(view)
        candidates.append(Candidate(key, view.view_key, True, False, synthetic.features(key, view.view_key, i / 10)))
    cohort = Cohort(tuple(views), tuple(candidates))
    labels = {c.candidate_key: i % 2 == 0 for i, c in enumerate(candidates)}
    return spec, training_set(cohort, fold, lambda _c: labels), candidates[-1].candidate_key


def test_spatial_pair_uses_locked_seeds_and_shared_initialization(synthetic) -> None:
    spec, training, target_key = _tiny(synthetic)
    rng = np.random.default_rng(0)
    tensors = {k: rng.random((4, 64, 64), dtype=np.float32) for k in training.labels}
    target = {target_key: rng.random((4, 64, 64), dtype=np.float32)}
    with pytest.raises(ValueError, match="not part"):
        fit_fold_spatial_pair(spec, training, 5, tensors, target)
    result = fit_fold_spatial_pair(spec, training, 17, tensors, target)
    assert {r.init_sha256 for r in result["fits"].values()} == {result["init_sha256"]}
    assert set(result["predictions"]) == {"signed", "unsigned"}
    assert all(0.0 <= p[target_key] <= 1.0 for p in result["predictions"].values())
