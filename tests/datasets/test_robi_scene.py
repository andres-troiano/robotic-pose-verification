from pathlib import Path

from pose_verification.datasets.robi_scene import load_camera_pose_only


def test_camera_loader_reads_only_the_pose_record(tmp_path: Path) -> None:
    path = tmp_path / "DEPTH_view_10.json"
    path.write_text(
        '{"cam_pose": [1,0,0,1, 0,1,0,2, 0,0,1,3, 0,0,0,1]}\n'
        '{"object_1_visibility": 0.5}\n',
        encoding="utf-8",
    )
    pose = load_camera_pose_only(path)
    assert pose[0, 3] == 1
    assert pose[1, 3] == 2
    assert pose[2, 3] == 3
