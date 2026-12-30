import copy
import json

import pytest

from pose_verification.models.baselines import MODEL_SETTINGS
from pose_verification.models.spatial_cnn import MODEL_CONTRACT, trainable_parameter_count
from pose_verification.models.spatial_maps import PREPROCESSING_CONTRACT
from pose_verification.protocol.specification import (
    bind_settings,
    build_specification,
    fingerprint,
    load_specification,
    packaged_corrected_specification,
    packaged_preceding_specification,
    packaged_previous_specification,
    packaged_specification,
    require_frozen,
    validate_specification,
)


def test_packaged_specification_matches_implementation() -> None:
    spec = packaged_specification()
    assert spec == build_specification()
    assert spec["models"]["baselines"] == MODEL_SETTINGS
    assert spec["models"]["spatial"]["architecture"] == MODEL_CONTRACT
    assert spec["models"]["spatial"]["preprocessing"] == PREPROCESSING_CONTRACT
    assert spec["models"]["spatial"]["trainable_parameters"] == trainable_parameter_count()


def test_fingerprint_is_independent_of_formatting(tmp_path) -> None:
    spec = packaged_specification()
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
    assert fingerprint(load_specification(path)) == fingerprint(spec)


@pytest.mark.parametrize(
    "path, value",
    [
        (("models", "spatial", "fitting", "epochs"), 13),
        (("evaluation", "operational", "coverage_target"), 0.9),
        (("uncertainty", "seed"), 1),
        (("version",), 1),
        (("version",), 2),
        (("version",), 3),
        (("version",), 4),
        (("version",), 5),
        (("status",), "draft"),
    ],
)
def test_modified_specification_is_rejected(path, value) -> None:
    spec = copy.deepcopy(packaged_specification())
    node = spec
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        validate_specification(spec)


def test_extra_and_missing_settings_are_rejected() -> None:
    spec = copy.deepcopy(packaged_specification())
    spec["output_dir"] = "somewhere"
    with pytest.raises(ValueError, match="unexpected setting output_dir"):
        validate_specification(spec)
    spec = copy.deepcopy(packaged_specification())
    del spec["ledger"]
    with pytest.raises(ValueError, match="missing setting ledger"):
        validate_specification(spec)


def test_contradictory_overrides_fail() -> None:
    spec = packaged_specification()
    assert bind_settings(spec, {"models.spatial.fitting.batch_size": 128}) == spec
    with pytest.raises(ValueError, match="contradicts"):
        bind_settings(spec, {"models.spatial.fitting.batch_size": 64})
    with pytest.raises(ValueError, match="unknown setting"):
        bind_settings(spec, {"models.spatial.fitting.momentum": 0.9})


def test_frozen_status_has_no_unresolved_choices() -> None:
    spec = packaged_specification()
    assert spec["status"] == "frozen"
    assert spec["unresolved_choices"] == []
    require_frozen(spec)


def test_previous_specification_is_preserved_and_inactive() -> None:
    previous = packaged_previous_specification()
    assert previous["version"] == 2
    assert fingerprint(previous) == "dc864452783b778b4dff5fcc5fe993c1f71860a8896d2214ec92b77cd04fcd94"
    with pytest.raises(ValueError, match="historical previous"):
        require_frozen(previous)
    with pytest.raises(ValueError, match="unsupported specification"):
        validate_specification(previous)


def test_preceding_specification_is_preserved_and_inactive() -> None:
    preceding = packaged_preceding_specification()
    assert preceding["version"] == 4
    assert fingerprint(preceding) == "78350a631e563975161ea58f63d9368d913cb99545cec65e50dbd01c8ebac06d"
    with pytest.raises(ValueError, match="historical preceding"):
        require_frozen(preceding)
    with pytest.raises(ValueError, match="unsupported specification"):
        validate_specification(preceding)


def test_corrected_specification_is_preserved_and_inactive() -> None:
    corrected = packaged_corrected_specification()
    assert corrected["version"] == 5
    assert fingerprint(corrected) == "93dc58cbcf954f3c8182e88ca9f375dc29afbfda64c6eca0f31cd318dfbb0cf5"
    with pytest.raises(ValueError, match="historical corrected"):
        require_frozen(corrected)
    with pytest.raises(ValueError, match="unsupported specification"):
        validate_specification(corrected)


def test_inventory_totals() -> None:
    categories = packaged_specification()["data"]["categories"]
    assert sum(c["inventory"]["proposals"] for c in categories.values()) == 278_896
    assert sum(c["inventory"]["views"] for c in categories.values()) == 4_872
    assert sum(c["inventory"]["empty_lists"] for c in categories.values()) == 26
