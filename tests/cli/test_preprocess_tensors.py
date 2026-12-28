import json

from pose_verification.cli.preprocess_tensors import main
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
