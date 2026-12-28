import io
import urllib.request
import zipfile
from pathlib import Path

import pytest

from pose_verification.datasets.archives import (
    extract_zip_members,
    resolve_archive_backend,
    _reject_html,
    _validate_payload,
)


PNG = b"\x89PNG\r\n\x1a\n" + b"payload"
JSON = b'{"Object_1": [1, 0, 0, 0]}'


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def test_html_payloads_are_rejected() -> None:
    with pytest.raises(RuntimeError, match="HTML"):
        _reject_html(b"<!DOCTYPE html><html></html>", "member.png")


def test_png_and_json_payloads_are_validated() -> None:
    with pytest.raises(RuntimeError, match="not a PNG"):
        _validate_payload("DEPTH_view_0.png", b"not-a-png")
    _validate_payload("DEPTH_view_0.png", b"\x89PNG\r\n\x1a\nrest")
    _validate_payload("view_0.json", b'{"Object_1": []}')
    with pytest.raises(Exception):
        _validate_payload("view_0.json", b"{")


def test_local_zip_extracts_required_members(tmp_path: Path) -> None:
    archive = tmp_path / "Tube_fitting.zip"
    _write_zip(
        archive,
        {
            "Tube_fitting/Scene_1/Ensenso/Depth/DEPTH_view_0.png": PNG,
            "Tube_fitting/Scene_1/Ensenso/Depth/DEPTH_view_0.json": JSON,
            "Tube_fitting/Scene_1/RealSense/RGB_view_0.bmp": b"rgb",
        },
    )
    destination = tmp_path / "DEPTH_view_0.png"
    records = extract_zip_members(
        "https://example.invalid/Tube_fitting.zip",
        [("Tube_fitting/Scene_1/Ensenso/Depth/DEPTH_view_0.png", destination)],
        mode="local",
        local_path=archive,
        expected_bytes=archive.stat().st_size,
        expected_root="Tube_fitting/",
        index_path=tmp_path / "index.json",
    )
    assert destination.read_bytes() == PNG
    assert records[0]["backend"] == "local"
    assert records[0]["reused_existing"] is False
    assert (tmp_path / "index.json").is_file()
    assert not (tmp_path / "RGB_view_0.bmp").exists()


def test_local_mode_requires_archive_and_does_not_use_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("network access is forbidden in local mode")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(FileNotFoundError, match="local archive missing"):
        extract_zip_members(
            "https://example.invalid/missing.zip",
            [("Tube_fitting/a.png", tmp_path / "a.png")],
            mode="local",
            local_path=tmp_path / "missing.zip",
        )


def test_corrupt_member_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    _write_zip(archive, {"Tube_fitting/a.png": PNG})
    payload = bytearray(archive.read_bytes())
    payload[-10] ^= 0xFF
    archive.write_bytes(payload)
    with pytest.raises(Exception):
        extract_zip_members(
            "https://example.invalid/bad.zip",
            [("Tube_fitting/a.png", tmp_path / "a.png")],
            mode="local",
            local_path=archive,
            expected_root="Tube_fitting/",
        )
    assert not (tmp_path / "a.png").exists()


def test_existing_verified_member_is_reused(tmp_path: Path) -> None:
    archive = tmp_path / "Tube_fitting.zip"
    member = "Tube_fitting/a.json"
    _write_zip(archive, {member: JSON})
    destination = tmp_path / "a.json"
    destination.write_bytes(JSON)
    records = extract_zip_members(
        "https://example.invalid/Tube_fitting.zip",
        [(member, destination)],
        mode="local",
        local_path=archive,
        expected_root="Tube_fitting/",
    )
    assert records[0]["reused_existing"] is True
    assert destination.read_bytes() == JSON


def test_conflicting_existing_file_is_not_overwritten(tmp_path: Path) -> None:
    archive = tmp_path / "Tube_fitting.zip"
    member = "Tube_fitting/a.json"
    _write_zip(archive, {member: JSON})
    destination = tmp_path / "a.json"
    destination.write_bytes(b'{"other": true}')
    with pytest.raises(RuntimeError, match="conflicts"):
        extract_zip_members(
            "https://example.invalid/Tube_fitting.zip",
            [(member, destination)],
            mode="local",
            local_path=archive,
            expected_root="Tube_fitting/",
        )
    assert destination.read_bytes() == b'{"other": true}'


def test_missing_cad_and_scene_lists_are_prepared_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pose_verification.cli import acquire_development

    cad_zip = tmp_path / "archives" / "_CAD_models.zip"
    cad_zip.parent.mkdir(parents=True)
    _write_zip(
        cad_zip,
        {
            "_CAD_models/Tube_fitting.stl": b"tube-cad",
            "_CAD_models/Zigzag.stl": b"zigzag-cad",
            "_CAD_models/readme.txt": b"cad-readme",
        },
    )
    acquire_development._ensure_cad_meshes(tmp_path)
    assert (tmp_path / "cad" / "Tube_fitting.stl").read_bytes() == b"tube-cad"

    tube_zip = tmp_path / "archives" / "Tube_fitting.zip"
    members = {
        f"Tube_fitting/Scene_{scene}/Ensenso/list.txt": b"view_0\nview_10\n"
        for scene in range(1, 10)
    }
    members["Tube_fitting/Scene_1/RealSense/RGB_view_0.bmp"] = b"rgb"
    _write_zip(tube_zip, members)
    zigzag_zip = tmp_path / "archives" / "Zigzag.zip"
    _write_zip(
        zigzag_zip,
        {
            f"Zigzag/Scene_{scene}/Ensenso/list.txt": b"view_0\nview_10\n"
            for scene in range(1, 10)
        },
    )
    monkeypatch.setattr(
        acquire_development,
        "EXPECTED_ARCHIVE_BYTES",
        {
            "tube_fitting": tube_zip.stat().st_size,
            "zigzag": zigzag_zip.stat().st_size,
            "baseline": 1,
        },
    )
    acquire_development._ensure_scene_lists(tmp_path, "local")
    assert (tmp_path / "Tube_fitting" / "Scene_1" / "Ensenso" / "list.txt").read_text(
        encoding="utf-8"
    ) == "view_0\nview_10\n"
    assert not (tmp_path / "RGB_view_0.bmp").exists()


def test_auto_mode_prefers_local_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("auto mode should not use the network when a local archive exists")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    archive = tmp_path / "Zigzag.zip"
    member = "Zigzag/view.json"
    _write_zip(archive, {member: JSON})
    destination = tmp_path / "view.json"
    records = extract_zip_members(
        "https://example.invalid/Zigzag.zip",
        [(member, destination)],
        mode="auto",
        local_path=archive,
        expected_root="Zigzag/",
    )
    assert records[0]["backend"] == "local"
    backend, source = resolve_archive_backend(
        mode="auto",
        remote_url="https://example.invalid/Zigzag.zip",
        local_path=archive,
    )
    assert backend == "local"
    assert source == archive
    _ = io.BytesIO
