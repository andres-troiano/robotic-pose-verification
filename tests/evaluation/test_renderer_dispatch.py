from __future__ import annotations

import json
import pickle

import pytest

from pose_verification.datasets.inference_view import ScopeError, listed_feature_inventory
from pose_verification.datasets.robi_inventory import shard_dir
from pose_verification.datasets.synthetic_scenes import INTRINSICS, write_synthetic_tree
from pose_verification.datasets.synthetic_scenes import SyntheticInputError
from pose_verification.evaluation import feature_worker, renderer_dispatch
from pose_verification.evaluation.feature_store import (
    assemble_feature_cohort,
    require_cohort_sources,
    require_one_renderer,
)
from pose_verification.evaluation.feature_worker import init_worker, process_view, view_task
from pose_verification.evaluation.renderer_dispatch import (
    PYTHON_IDENTITY,
    ActiveRenderer,
    RendererSelection,
    load_verified_library,
    select_compiled_renderer,
)
from pose_verification.evaluation.run_guard import IdentityError
from pose_verification.geometry.mesh import load_stl_mm
from pose_verification.preprocessing.storage import IntegrityError
from pose_verification.rendering import compiled
from pose_verification.rendering.depth import render_depth

from feature_fixtures import (
    install_stand_in_build,
    recorded_opens,
    write_development_fixture,
)


@pytest.fixture
def root(tmp_path):
    write_synthetic_tree(tmp_path / "root")
    return tmp_path / "root"


@pytest.fixture
def stand_in(tmp_path, monkeypatch) -> RendererSelection:
    """A qualified selection whose native call is replaced by the reference renderer."""

    folder = tmp_path / "build"
    folder.mkdir()
    selection = select_compiled_renderer(
        scope="synthetic", **install_stand_in_build(folder, monkeypatch)
    )
    monkeypatch.setattr(renderer_dispatch, "CompiledDepthLibrary", lambda path: path)
    monkeypatch.setattr(renderer_dispatch, "_image_path", lambda library: library)
    monkeypatch.setattr(
        renderer_dispatch,
        "render_depth_compiled",
        lambda mesh, pose, intrinsics, _library: render_depth(mesh, pose, intrinsics),
    )
    return selection


def _start(root, renderer=None, library_path=None) -> None:
    meshes = {
        "tube_fitting": load_stl_mm(root / "cad" / "Tube_fitting.stl"),
        "zigzag": load_stl_mm(root / "cad" / "Zigzag.stl"),
    }
    init_worker(meshes, INTRINSICS, library_path, None, None, renderer)


def _process(root, shards, view, resume=False) -> dict:
    return process_view(view_task(root=root, shards_dir=shards, view=view, resume=resume))


@pytest.mark.parametrize("scope", ["development", "transfer", "measured", ""])
def test_real_scope_is_refused_before_any_file_is_opened(tmp_path, scope) -> None:
    names = ("library", "build_record", "local_record")
    with recorded_opens() as opened, pytest.raises(ScopeError, match="cannot produce compiled features"):
        select_compiled_renderer(scope=scope, **{name: tmp_path / name for name in names})
    assert opened == []


def test_default_is_the_reference_function_and_touches_no_library(root, tmp_path, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("the default path must not use a library")

    monkeypatch.setattr(compiled, "CDLL", refuse)
    monkeypatch.setattr(renderer_dispatch, "load_verified_library", refuse)
    assert ActiveRenderer(RendererSelection()).render is render_depth
    view = listed_feature_inventory(root, scope="synthetic")[0]
    _start(root)
    receipt = _process(root, tmp_path / "shards", view)
    marker = json.loads(
        (shard_dir(tmp_path / "shards", view) / "COMPLETE.json").read_text(encoding="utf-8")
    )
    assert receipt["native_calls"] == 0 and receipt["n_valid"] > 0
    assert marker["renderer_identity"] == PYTHON_IDENTITY


def test_library_changed_after_selection_is_refused_by_the_worker(root, stand_in) -> None:
    restored = pickle.loads(pickle.dumps(stand_in))
    assert restored == stand_in
    with open(restored.library_path, "ab") as handle:
        handle.write(b"x")
    with pytest.raises(IdentityError, match="differs from the qualified library"):
        _start(root, restored)


def test_loaded_image_must_be_the_verified_copy(tmp_path, stand_in, monkeypatch) -> None:
    monkeypatch.setattr(renderer_dispatch, "_image_path", lambda _library: tmp_path / "other")
    with pytest.raises(IdentityError, match="not the verified file"):
        load_verified_library(stand_in.library_path, stand_in.identity["library_sha256"])


def test_compiled_worker_refuses_the_observer_and_other_inputs(root, tmp_path, stand_in) -> None:
    with pytest.raises(ValueError, match="cannot also be observed"):
        _start(root, stand_in, library_path=stand_in.library_path)
    other = tmp_path / "other"
    write_development_fixture(other, [{"category": "zigzag", "scene": 1, "view": 10}])
    view = listed_feature_inventory(other, scope="synthetic")[0]
    _start(other, stand_in)
    with pytest.raises(SyntheticInputError, match="not the generated synthetic tree"):
        _process(other, tmp_path / "shards", view)
    assert not (tmp_path / "shards").exists()


def test_worker_refuses_features_that_bypassed_the_native_call(
    root, tmp_path, stand_in, monkeypatch
) -> None:
    view = listed_feature_inventory(root, scope="synthetic")[0]
    _start(root, stand_in)
    assert _process(root, tmp_path / "counted", view)["native_calls"] == 6
    monkeypatch.setattr(feature_worker._WORKER["renderer"], "render", render_depth)
    with pytest.raises(IntegrityError, match="native calls do not match"):
        _process(root, tmp_path / "bypassed", view)
    assert not (tmp_path / "bypassed").exists()


def _strip(shard, name: str) -> None:
    path = shard / name
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["renderer_identity"]
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_shards_of_another_or_unknown_renderer_are_never_reused(root, tmp_path, stand_in) -> None:
    inventory = listed_feature_inventory(root, scope="synthetic")
    excluded = next(view for view in inventory if (view.scene, view.view) == (2, 11))
    shards = tmp_path / "shards"
    _start(root)
    for view in (inventory[0], excluded):
        _process(root, shards, view)
    assert require_one_renderer(shards, inventory, PYTHON_IDENTITY) == 2
    with pytest.raises(IntegrityError, match="missing or different renderer"):
        require_one_renderer(shards, inventory, stand_in.identity)
    _start(root, stand_in)
    for view in (inventory[0], excluded):
        with pytest.raises(IntegrityError, match="stale, conflicting or corrupt"):
            _process(root, shards, view, resume=True)

    _start(root)
    for view, name in (
        (inventory[0], "manifest.json"),
        (inventory[0], "COMPLETE.json"),
        (excluded, "EXCLUDED.json"),
    ):
        _process(root, shards, view)
        _strip(shard_dir(shards, view), name)
        with pytest.raises(IntegrityError):
            _process(root, shards, view, resume=True)
    with pytest.raises(IntegrityError, match="missing or different renderer"):
        require_one_renderer(shards, inventory, PYTHON_IDENTITY)


def test_stored_cohort_must_match_its_renderer_and_shards(root, tmp_path, stand_in) -> None:
    inventory = listed_feature_inventory(root, scope="synthetic")[:4]
    shards, cohort = tmp_path / "shards", tmp_path / "cohort"
    _start(root)
    for view in inventory:
        _process(root, shards, view)
    with pytest.raises(IntegrityError, match="different renderer"):
        assemble_feature_cohort(
            output_dir=cohort, shards_dir=shards, inventory=inventory, renderer=stand_in.identity
        )
    assemble_feature_cohort(output_dir=cohort, shards_dir=shards, inventory=inventory)
    require_cohort_sources(cohort, shards, inventory, PYTHON_IDENTITY)
    with pytest.raises(IntegrityError, match="different renderer"):
        require_cohort_sources(cohort, shards, inventory, stand_in.identity)
    with pytest.raises(IntegrityError, match="covers other views"):
        require_cohort_sources(cohort, shards, inventory[:3], PYTHON_IDENTITY)
    marker = shard_dir(shards, inventory[1]) / "COMPLETE.json"
    marker.write_text(marker.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="differs from its shard"):
        require_cohort_sources(cohort, shards, inventory, PYTHON_IDENTITY)
