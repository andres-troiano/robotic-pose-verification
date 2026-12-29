from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_verification.datasets.inference_view import listed_synthetic_inventory
from pose_verification.evaluation.reconstruction_schedule import reconstruct_views
from pose_verification.evaluation.run_telemetry import RunTelemetry
from pose_verification.geometry.camera import load_camera_yaml
from pose_verification.geometry.mesh import load_stl_mm

from feature_fixtures import write_development_fixture


def test_scheduler_stops_without_submitting_the_remaining_inventory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_development_fixture(
        root,
        [
            {"category": "tube_fitting", "scene": 1, "view": 1},
            {"category": "tube_fitting", "scene": 1, "view": 2},
            {"category": "tube_fitting", "scene": 1, "view": 3},
            {"category": "tube_fitting", "scene": 1, "view": 4},
        ],
    )
    inventory = listed_synthetic_inventory(root)
    output = tmp_path / "out"
    output.mkdir()
    telemetry = RunTelemetry(output, workers=2)
    seen = {"n": 0}

    def stop() -> str | None:
        if seen["n"] >= 1:
            return "interrupt"
        seen["n"] += 1
        return None

    result = reconstruct_views(
        root=root,
        shards_dir=output / "shards",
        views=inventory,
        meshes={
            "tube_fitting": load_stl_mm(root / "cad" / "Tube_fitting.stl"),
            "zigzag": load_stl_mm(root / "cad" / "Zigzag.stl"),
        },
        intrinsics=load_camera_yaml(root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"),
        library_path=None,
        observer_dir=None,
        provenance=None,
        workers=2,
        resume=False,
        max_new_views=None,
        time_budget_seconds=None,
        telemetry=telemetry,
        log=lambda _message: None,
        progress_every=1,
        stop_check=stop,
    )
    assert result["stop_reason"] == "interrupt"
    assert result["reconstruction_complete"] is False
    assert result["max_in_flight"] <= 2
    assert len(result["submitted_view_keys"]) < 4
    remaining = result["remaining_view_keys"]
    assert remaining
    resumed = reconstruct_views(
        root=root,
        shards_dir=output / "shards",
        views=inventory,
        meshes={
            "tube_fitting": load_stl_mm(root / "cad" / "Tube_fitting.stl"),
            "zigzag": load_stl_mm(root / "cad" / "Zigzag.stl"),
        },
        intrinsics=load_camera_yaml(root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"),
        library_path=None,
        observer_dir=None,
        provenance=None,
        workers=1,
        resume=True,
        max_new_views=None,
        time_budget_seconds=None,
        telemetry=RunTelemetry(output, workers=1),
        log=lambda _message: None,
        progress_every=1,
    )
    assert resumed["reconstruction_complete"] is True
    assert resumed["reused_views"] >= 1
    keys = [
        json.loads(path.read_text(encoding="utf-8"))["view_key"]
        for path in sorted((output / "shards").rglob("COMPLETE.json"))
    ]
    assert set(keys) == {view.view_key for view in inventory}
