import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pose_verification.models.signed_reader import (
    JoinedTensors,
    attach_signed_cache,
    join_signed_caches,
    verify_signed_cache,
)
from pose_verification.models.spatial_cnn import fit_spatial_cnn, predict_probabilities


def test_bounded_reader_matches_order_and_rejects_defects(synthetic_signed_cache) -> None:
    cohort, cache = synthetic_signed_cache
    verified = verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")
    keys = list(verified.mapping)
    assert keys == [
        "tube_fitting|1|Ensenso|PPF|1|0",
        "tube_fitting|1|Ensenso|PPF|1|1",
        "zigzag|1|Ensenso|PPF|1|0",
        "zigzag|1|Ensenso|PPF|1|1",
    ]
    train = verified.subset(keys[:2])
    target = verified.subset(keys[2:])
    assert set(train).isdisjoint(target)
    with pytest.raises(KeyError):
        train[keys[2]]
    tensor = train[keys[0]]
    with pytest.raises(ValueError):
        tensor[0, 0, 0] = 1.0
    assert verified.tensors.flags.writeable is False
    attached = attach_signed_cache(cache_dir=cache, receipt=verified.receipt)
    assert list(attached.mapping) == keys

    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    index["keys"] = keys[:-1]
    (cache / "index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")


def test_bounded_reader_rejects_duplicates_altered_stale_and_missing(
    tmp_path: Path, synthetic_signed_cache_factory
) -> None:
    cohort, cache = synthetic_signed_cache_factory(tmp_path / "dup")
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    index["keys"] = index["keys"] + [index["keys"][0]]
    index["n_keys"] = len(index["keys"])
    (cache / "index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")

    cohort, cache = synthetic_signed_cache_factory(tmp_path / "altered")
    tensors = np.array(np.load(cache / "signed_tensors.npy"), copy=True)
    tensors[0, 0, 0, 0] = 0.123
    np.save(cache / "signed_tensors.npy", tensors)
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")

    cohort, cache = synthetic_signed_cache_factory(tmp_path / "stale")
    verified = verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")
    (cache / "index.json").write_text((cache / "index.json").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        attach_signed_cache(cache_dir=cache, receipt=verified.receipt)

    cohort, cache = synthetic_signed_cache_factory(tmp_path / "missing")
    (cache / "signed_tensors.npy").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")


def test_training_consumes_lazy_mapping(synthetic_signed_cache) -> None:
    cohort, cache = synthetic_signed_cache
    verified = verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")
    keys = list(verified.mapping)[:2]
    lazy = verified.subset(keys)
    dense = {key: np.array(lazy[key], copy=True) for key in keys}
    labels = {keys[0]: True, keys[1]: False}
    weights = {key: 1.0 for key in keys}
    lazy_fit = fit_spatial_cnn(
        signed_by_key=lazy, labels=labels, weights=weights, method="signed", seed=17
    )
    dense_fit = fit_spatial_cnn(
        signed_by_key=dense, labels=labels, weights=weights, method="signed", seed=17
    )
    lazy_pred = predict_probabilities(lazy_fit.model, lazy, keys, method="signed")
    dense_pred = predict_probabilities(dense_fit.model, dense, keys, method="signed")
    assert lazy_pred == dense_pred


def test_joined_caches_keep_keys_order_and_memory_maps(
    tmp_path: Path, synthetic_signed_cache_factory
) -> None:
    parts = []
    for name in ("first", "second"):
        cohort, cache = synthetic_signed_cache_factory(tmp_path / name)
        parts.append(verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram"))
    with pytest.raises(ValueError, match="share a key"):
        join_signed_caches(parts)
    # The second cache gets other names, as a cache of other categories would have.
    renamed = [
        key.replace("tube_fitting", "gear").replace("zigzag", "eye_bolt") for key in parts[1].keys
    ]
    second = SimpleNamespace(keys=renamed, tensors=parts[1].tensors, receipt=parts[1].receipt)
    joined = join_signed_caches([parts[0], second])
    assert list(joined) == [*parts[0].keys, *renamed]
    for part, keys in ((parts[0], parts[0].keys), (second, renamed)):
        for position, key in enumerate(keys):
            assert np.array_equal(joined[key], part.tensors[position])
    # The joined index points into both files and holds no copy of either.
    rows = JoinedTensors([parts[0].tensors, second.tensors])
    assert len(rows) == 2 * len(renamed)
    assert np.shares_memory(rows[0], parts[0].tensors)
    assert np.shares_memory(rows[len(renamed)], second.tensors)
    with pytest.raises(IndexError):
        rows[len(rows)]
    with pytest.raises(ValueError):
        joined[renamed[-1]][0, 0, 0] = 1.0
    other = SimpleNamespace(keys=renamed, tensors=second.tensors, receipt={"camera_policy": "x"})
    with pytest.raises(ValueError, match="one camera policy"):
        join_signed_caches([parts[0], other])
