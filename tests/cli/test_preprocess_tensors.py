import json

from pose_verification.cli.preprocess_tensors import _parser, main
from pose_verification.evaluation.evidence_cache import encode_candidate_map
from pose_verification.preprocessing.bundle import write_bundle
import numpy as np


def test_plan_run_and_dry_run_commands(tmp_path, capsys):
    view = "zigzag|1|Ensenso|PPF|0"
    mask = np.ones((4, 4), dtype=bool)
    maps = {"silhouette": mask, "agreement": mask, "nearer": ~mask, "farther": ~mask, "missing": ~mask}
    item = encode_candidate_map(candidate_key=f"{view}|0", evidence=maps, native_shape=(4, 4), valid_transform=True)
    bundle = tmp_path / "bundle"
    write_bundle(bundle, cohort_id="c", camera_policy="gram", evidence={view: [item]}, selection={},
                 ledger=[{"view_key": view, "category": "zigzag", "scene": 1, "n_proposals": 1,
                          "n_eligible": 1, "placeholders": [], "selected": True}])
    plan = tmp_path / "plan.json"
    assert main(["plan", "--bundle-dir", str(bundle), "--strategy", "equal_views", "--tasks", "1",
                 "--output", str(plan)]) == 0
    capsys.readouterr()
    assert main(["run", "--bundle-dir", str(bundle), "--plan", str(plan), "--run-dir", str(tmp_path / "run")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert main(["modal-dry-run", "--bundle-dir", str(bundle), "--plan", str(plan)]) == 0
    assert json.loads(capsys.readouterr().out)["executed"] is False
    assert main(["modal-stage", "--bundle-dir", str(bundle), "--volume", "pilot"]) == 1
    assert "authorization" in capsys.readouterr().err


def test_remote_parser_binds_volume_prefix_reference_and_run_identity(tmp_path):
    parser = _parser()
    staged = parser.parse_args([
        "modal-stage", "--bundle-dir", str(tmp_path / "bundle"), "--volume", "pilot-vol",
        "--authorize-remote", "pilot-vol:25f1d586ea11", "--environment", "dev",
    ])
    assert staged.volume == "pilot-vol"
    assert staged.authorize_remote == "pilot-vol:25f1d586ea11"
    compat = parser.parse_args([
        "modal-compatibility", "--bundle-dir", str(tmp_path / "bundle"), "--volume", "pilot-vol",
        "--authorize-remote", "pilot-vol:25f1d586ea11", "--plan", str(tmp_path / "plan.json"),
        "--run-dir", str(tmp_path / "compat"), "--remote-run", "compat-a",
        "--reference-run", str(tmp_path / "local"), "--task", "0",
    ])
    assert compat.remote_run == "compat-a" and compat.reference_run == tmp_path / "local"
    assert compat.task == [0]
    arm = parser.parse_args([
        "modal-run", "--bundle-dir", str(tmp_path / "bundle"), "--volume", "pilot-vol",
        "--authorize-remote", "pilot-vol:25f1d586ea11", "--plan", str(tmp_path / "plan.json"),
        "--run-dir", str(tmp_path / "arm1"), "--remote-run", "arm-one",
        "--compatibility", str(tmp_path / "compat" / "compatibility.json"), "--containers", "1",
    ])
    assert arm.remote_run == "arm-one" and arm.containers == 1
    assert arm.compatibility == tmp_path / "compat" / "compatibility.json"
