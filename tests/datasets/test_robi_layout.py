from pathlib import Path
import zipfile

from pose_verification.datasets.archives import extract_zip_members
from pose_verification.datasets.robi_layout import (
    baseline_folder,
    category_layout,
    layout_view_paths,
)
from pose_verification.datasets.robi_inventory import ViewSpec


def test_din_connector_ppf_archive_folder_differs_from_scene_folder() -> None:
    assert category_layout("din_connector").folder == "DIN_connector"
    assert baseline_folder("din_connector") == "DIN_Connector"
    assert baseline_folder("d_sub_connector") == "DSub_connector"
    assert baseline_folder("chrome_screw") == "Chrome_screw"
    assert baseline_folder("tube_fitting") == "Tube_fitting"


def test_din_connector_ppf_extracts_from_archive_spelling(tmp_path: Path) -> None:
    archive = tmp_path / "Baseline_results.zip"
    member = "Baseline_results/Ensenso/DIN_Connector/PPF/Scene1/view_0.json"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(member, b'{"Object_1": []}')
    destination = (
        tmp_path / "baseline" / "Ensenso" / "DIN_connector" / "PPF" / "Scene1" / "view_0.json"
    )
    extract_zip_members(
        str(archive),
        [(member, destination)],
        mode="local",
        local_path=archive,
        expected_root="Baseline_results/",
    )
    view = ViewSpec(
        category="din_connector",
        scene=1,
        sensor="Ensenso",
        generator="PPF",
        view=0,
    )
    assert destination.is_file()
    assert layout_view_paths(tmp_path, view).predictions == destination
    missing = "Baseline_results/Ensenso/DIN_connector/PPF/Scene1/view_0.json"
    with zipfile.ZipFile(archive) as handle:
        assert missing not in handle.namelist()
