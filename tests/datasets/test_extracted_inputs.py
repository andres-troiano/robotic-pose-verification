from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.extracted_inputs import (
    additional_scene_folders,
    check_extracted_inputs,
)
from pose_verification.datasets.robi_inventory import PILOT_SCENES
from pose_verification.datasets.robi_layout import baseline_folder, category_layout

CATEGORY = "din_connector"  # Its proposals use another folder name inside the archive.


@pytest.fixture
def tree(tmp_path) -> dict:
    """Extracted text files and matching archives, in the layout used by acquisition."""

    spec, root = category_layout(CATEGORY), tmp_path / "root"
    members: dict[str, dict[str, Path]] = {"ppf": {}, "cad": {}, CATEGORY: {}}
    members["cad"][f"_CAD_models/{spec.cad_name}"] = root / "cad" / spec.cad_name
    for scene in PILOT_SCENES:
        folder = f"{spec.folder}/Scene_{scene}"
        for name in (
            f"{folder}/GT_world2obj.json",
            f"{folder}/Ensenso/list.txt",
            f"{folder}/Ensenso/Depth/DEPTH_view_4.png",
            f"{folder}/Ensenso/Depth/DEPTH_view_4.json",
        ):
            members[CATEGORY][name] = root / name
        proposals = f"PPF/Scene{scene}/view_4.json"
        members["ppf"][f"Baseline_results/Ensenso/{baseline_folder(CATEGORY)}/{proposals}"] = (
            root / "baseline" / "Ensenso" / spec.folder / proposals
        )
    archives = {}
    (root / "archives").mkdir(parents=True)
    files = {"ppf": "Baseline_results.zip", "cad": "_CAD_models.zip", CATEGORY: f"{spec.folder}.zip"}
    for source, content in members.items():
        path = root / "archives" / files[source]
        with zipfile.ZipFile(path, "w") as archive:
            for member, target in content.items():
                text = "view_4\n" if target.name == "list.txt" else member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
                archive.writestr(member, text)
        archives[source] = sha256_file(path)
    calibration = root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"
    calibration.parent.mkdir(parents=True)
    calibration.write_text("fx: 1\n", encoding="utf-8")
    return {"root": root, "archives": archives, "calibration_sha256": sha256_file(calibration)}


def _check(tree) -> dict:
    return check_extracted_inputs(
        tree["root"],
        [CATEGORY],
        archives=tree["archives"],
        calibration_sha256=tree["calibration_sha256"],
    )


def test_every_extracted_file_is_compared_with_its_archive(tree) -> None:
    result = _check(tree)
    assert result["problems"] == []
    assert result["n_files"] == 1 + 1 + 2 * len(PILOT_SCENES) + 3 * len(PILOT_SCENES)
    assert result["latest_modified_ns"] is not None


def test_edited_missing_and_unlisted_files_are_reported(tree) -> None:
    scene = tree["root"] / category_layout(CATEGORY).folder / "Scene_1"
    (scene / "GT_world2obj.json").write_text("edited", encoding="utf-8")
    (scene / "Ensenso" / "Depth" / "DEPTH_view_4.png").unlink()
    (scene / "Ensenso" / "list.txt").write_text("view_4\nview_5\n", encoding="utf-8")
    problems = " ".join(_check(tree)["problems"])
    assert "differs from its archive" in problems and "is missing" in problems


def test_changed_archive_or_calibration_is_reported(tree) -> None:
    tree["archives"]["ppf"] = "0" * 64
    tree["calibration_sha256"] = "0" * 64
    problems = " ".join(_check(tree)["problems"])
    assert "archive differs from its original hash" in problems and "calibration" in problems


def test_additional_scene_folders_are_a_separate_check(tree) -> None:
    root, folder = tree["root"], category_layout(CATEGORY).folder
    assert additional_scene_folders(root, [CATEGORY]) == []
    (root / folder / "Scene_10").mkdir()
    (root / "baseline" / "Ensenso" / folder / "PPF" / "Scene12").mkdir()
    assert _check(tree)["problems"] == []
    assert [Path(name).name for name in additional_scene_folders(root, [CATEGORY])] == [
        "Scene_10",
        "Scene12",
    ]
    with pytest.raises(FileNotFoundError):
        additional_scene_folders(root / "absent", [CATEGORY])
