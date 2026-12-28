import json
from pathlib import Path

from pose_verification.cli.preflight_transfer import main
from pose_verification.protocol.specification import packaged_specification
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))
from preflight_fixtures import write_synthetic_root


def test_preflight_command_refuses_overwrite_and_stays_blocked(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_synthetic_root(root, ("tube_fitting", "zigzag"))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(packaged_specification()), encoding="utf-8")
    output = tmp_path / "out"
    args = [
        "--specification",
        str(spec),
        "--root",
        str(root),
        "--output-dir",
        str(output),
        "--scope",
        "synthetic",
        "--evidence",
        "synthetic",
        "--camera",
        str(root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"),
    ]
    assert main(args) == 0
    report = json.loads((output / "preflight.json").read_text())
    assert report["outer_execution"] == "blocked"
    assert report["training_permission"] is False
    assert (output / "resources.json").is_file()
    assert main(args) == 1
