import json

from pose_verification.cli.plan_transfer import main
from pose_verification.protocol.specification import fingerprint, packaged_specification


def test_plan_command_emits_folds_and_fingerprint(tmp_path, capsys) -> None:
    spec = packaged_specification()
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert main(["--specification", str(path)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["fingerprint"] == fingerprint(spec)
    assert len(plan["folds"]) == 5
    output = tmp_path / "plan.json"
    assert main(["--specification", str(path), "--output", str(output)]) == 0
    assert main(["--specification", str(path), "--output", str(output)]) == 1


def test_plan_command_rejects_contradictory_override(tmp_path, capsys) -> None:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(packaged_specification()), encoding="utf-8")
    code = main(["--specification", str(path), "--override", "models.spatial.fitting.epochs=20"])
    assert code == 1
    assert "contradicts" in capsys.readouterr().err
