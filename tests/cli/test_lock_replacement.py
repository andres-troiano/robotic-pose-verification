"""Replace an issued lock with the real command, inside a copied package in a temporary root."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import pose_verification
from pose_verification.datasets.archives import sha256_file
from pose_verification.protocol import structural_evidence as reuse
from pose_verification.protocol.freeze import SOURCE_SUFFIXES, package_sources
from pose_verification.protocol.succession import HISTORY_POINTER, HISTORY_RECORD, only_issuer
from pose_verification.rendering.qualification import packaged_hashes

sys.path.insert(0, str(Path(__file__).parents[1] / "protocol"))
from evidence_fixtures import Case  # noqa: E402
from lock_command_driver import FAULTS  # noqa: E402

SOURCE = Path(pose_verification.__file__).resolve().parent
DRIVER = Path(__file__).with_name("lock_command_driver.py")
LOCK = "lock_manifest.json"
pytestmark = pytest.mark.skipif(
    not (SOURCE.parents[1] / "uv.lock").is_file(), reason="the package does not run from a source tree"
)


@dataclass(frozen=True)
class Root:
    """A copied source tree with an issued lock, an edited source and a staged successor."""

    folder: Path

    @property
    def workspace(self) -> Path:
        return self.folder / "workspace"

    @property
    def package(self) -> Path:
        return self.workspace / "src/pose_verification"

    @property
    def pointer(self) -> Path:
        return self.package / "protocol/issued_lock.json"

    @property
    def history(self) -> Path:
        return self.folder / "history"

    def digest(self, name: str) -> str:
        return sha256_file(self.folder / name / LOCK)

    def named(self) -> str:
        return json.loads(self.pointer.read_text(encoding="utf-8"))["lock_sha256"]

    def start(self, command: str, *arguments: str, **environment: str) -> subprocess.Popen:
        evidence = self.folder / "evidence"
        paths = os.pathsep.join([str(self.workspace / "src"), os.environ["PYTHONPATH"]])
        return subprocess.Popen(
            [
                sys.executable, str(DRIVER), str(self.folder), command,
                "--workspace", str(self.workspace),
                "--design", str(self.folder / "design.md"),
                "--preflight-dir", str(evidence),
                "--preflight-run-manifest", str(evidence / reuse.RUN_MANIFEST),
                "--original-geometry", str(evidence / reuse.GEOMETRY_RECORD),
                "--original-lock", str(evidence / reuse.ORIGINAL_LOCK),
                *arguments,
            ],
            cwd=self.workspace,
            env={**os.environ, "PYTHONPATH": paths, "PYTHONDONTWRITEBYTECODE": "1", **environment},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def call(self, command: str, *arguments: str, **environment: str) -> tuple[int, str, str]:
        process = self.start(command, *arguments, **environment)
        output, error = process.communicate(timeout=120)
        return process.returncode, output, error

    def stage(self, name: str) -> None:
        code, _output, error = self.call("stage", "--output-dir", str(self.folder / name))
        assert code == 0, error

    def replacement(self, **changes: str) -> list[str]:
        options = {
            "staged-dir": str(self.folder / "successor"),
            "predecessor-dir": str(self.folder / "predecessor"),
            "expected-predecessor": self.digest("predecessor"),
            "expected-successor": self.digest("successor"),
            "history-dir": str(self.history),
            "reason": "reviewed generated change",
            **{name.replace("_", "-"): value for name, value in changes.items()},
        }
        return [part for name, value in options.items() for part in (f"--{name}", value)]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> Path:
    root = Root(tmp_path_factory.mktemp("lock").resolve() / "root")
    for path in SOURCE.rglob("*"):
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and path.name != root.pointer.name:
            target = root.package / path.relative_to(SOURCE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(SOURCE.parents[1] / name, root.workspace / name)
    (root.folder / "design.md").write_text("generated design\n", encoding="utf-8")
    (root.folder / "evidence").mkdir()
    for name, payload in _evidence().items():
        (root.folder / "evidence" / name).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    root.stage("predecessor")
    code, _output, error = root.call("issue", "--staged-dir", str(root.folder / "predecessor"))
    assert code == 0, error
    edited = root.package / "cli/plan_transfer.py"
    edited.write_bytes(edited.read_bytes() + b"# reviewed\n")
    (root.package / "cli/reviewed.py").write_text('"""A reviewed file."""\n', encoding="utf-8")
    root.stage("successor")
    return root.folder


def _evidence() -> dict[str, dict]:
    """Generated evidence whose original lock names the current code, so reuse is supported."""

    case = Case()
    original = case.evidence()[reuse.ORIGINAL_LOCK].payload
    names = tuple(name.removeprefix("src/pose_verification/") for name in original["source"])
    original["source"] = {
        f"src/pose_verification/{name}": value for name, value in packaged_hashes(names).items()
    }
    case.payloads[reuse.ORIGINAL_LOCK] = original
    return {name: record.payload for name, record in case.evidence().items()}


@pytest.fixture
def root(prepared, tmp_path) -> Root:
    return Root(Path(shutil.copytree(prepared, tmp_path.resolve() / "root")))


def _files(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_reviewed_successor_replaces_the_lock_and_keeps_its_history(root) -> None:
    old, predecessor = root.pointer.read_bytes(), _files(root.folder / "predecessor")
    code, output, error = root.call("replace", *root.replacement())
    assert code == 0, error
    summary = json.loads(output)
    assert summary["state"] == "replaced" and summary["authorizes_outer_run"] is False
    assert set(summary["structural_checks"].values()) == {"reusable", "reusable_after_input_check"}
    assert root.named() == summary["lock_sha256"] == root.digest("successor")
    assert _files(root.folder / "predecessor") == predecessor
    entry = root.history / summary["history_entry"]
    assert [path.name for path in root.history.iterdir()] == [entry.name]
    assert (entry / HISTORY_POINTER).read_bytes() == old
    assert not (entry / HISTORY_POINTER).stat().st_mode & 0o222
    text = (entry / HISTORY_RECORD).read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["predecessor"]["lock_sha256"] == root.digest("predecessor")
    assert record["successor"]["lock_sha256"] == root.digest("successor")
    assert record["reason"] == "reviewed generated change"
    assert record["sources"] == {
        "changed": ["src/pose_verification/cli/plan_transfer.py"],
        "added": ["src/pose_verification/cli/reviewed.py"],
        "removed": [],
    }
    assert str(root.folder) not in text and str(root.folder) not in root.pointer.read_text()
    lock = json.loads((root.folder / "successor" / LOCK).read_text(encoding="utf-8"))
    assert lock["source"] == package_sources(root.workspace)
    assert not [name for name in lock["source"] if name.endswith("issued_lock.json")]
    assert not list(root.pointer.parent.glob("*.part"))

    # A repeated call confirms the state. Creating a record still never replaces one.
    published = root.pointer.read_bytes()
    code, output, _error = root.call("replace", *root.replacement())
    assert code == 0 and json.loads(output)["state"] == "already_replaced"
    assert root.call("issue", "--staged-dir", str(root.folder / "successor"))[0] == 1
    assert root.pointer.read_bytes() == published
    code, _output, error = root.call("replace", *root.replacement(reason="another reason"))
    assert code == 1 and "describes another replacement" in error


def _swap_stage(root: Root, change) -> None:
    """Apply a change and stage again, so the stage itself is consistent with the tree."""

    change(root)
    shutil.rmtree(root.folder / "successor")
    root.stage("successor")


def _append(name: str):
    def change(root: Root) -> None:
        path = root.folder / name
        path.write_bytes(path.read_bytes() + b"\n")

    return change


def _foreign_pointer(root: Root) -> None:
    payload = json.loads(root.pointer.read_text(encoding="utf-8"))
    root.pointer.write_text(json.dumps({**payload, "lock_sha256": "0" * 64}), encoding="utf-8")


def _self_replacement(root: Root) -> None:
    shutil.rmtree(root.folder / "successor")
    shutil.copytree(root.folder / "predecessor", root.folder / "successor")


def _unlisted(root: Root) -> None:
    (root.package / "cli/unreviewed.py").write_text("", encoding="utf-8")


@pytest.mark.parametrize(
    "change, options, message",
    [
        (None, {"expected_predecessor": "0" * 64}, "does not hold the expected lock"),
        (None, {"expected_successor": "0" * 64}, "not the reviewed one"),
        (None, {"reason": " "}, "needs a reason"),
        (_self_replacement, {}, "cannot replace itself"),
        (_foreign_pointer, {}, "neither the predecessor nor the successor"),
        (_append("predecessor/lock_manifest.json"), {}, "do not belong together"),
        (_append("predecessor/geometry_certification.json"), {}, "do not belong together"),
        (_append("successor/lock_manifest.json"), {}, "do not belong together"),
        (_append("successor/structural_evidence.json"), {}, "not what the current tree"),
        (lambda r: (r.folder / "successor/notes.txt").write_text("x"), {}, "exactly the three"),
        (lambda r: (r.folder / "successor/structural_evidence.json").unlink(), {}, "exactly the three"),
        (_append("workspace/src/pose_verification/cli/plan_transfer.py"), {}, "not what the current tree"),
        (_unlisted, {}, "not what the current tree"),
        (lambda r: _swap_stage(r, _append("design.md")), {}, "more than sources: design_sha256"),
        (lambda r: _swap_stage(r, _append("workspace/uv.lock")), {}, "more than sources: dependencies"),
        (
            lambda r: _swap_stage(r, _append("workspace/src/pose_verification/evaluation/labels.py")),
            {},
            "structural check of the successor is unverified",
        ),
    ],
)
def test_incoherent_replacement_leaves_the_issued_lock(root, change, options, message) -> None:
    if change is not None:
        change(root)
    before = root.pointer.read_bytes()
    code, _output, error = root.call("replace", *root.replacement(**options))
    assert code == 1 and message in error, error
    assert root.pointer.read_bytes() == before and not root.history.exists()


def test_unattested_build_or_mixed_folders_are_refused(root) -> None:
    before = root.pointer.read_bytes()
    code, _output, error = root.call("replace", *root.replacement(), LOCK_COMMAND_UNATTESTED="1")
    assert code == 1 and "attest" in error
    for folder in (root.package / "history", root.folder / "predecessor/history"):
        code, _output, error = root.call("replace", *root.replacement(history_dir=str(folder)))
        assert code == 1 and "must be separate" in error and not folder.exists()
    assert root.pointer.read_bytes() == before and not root.history.exists()


@pytest.mark.parametrize("fault", FAULTS)
def test_killed_replacement_leaves_one_valid_lock_and_can_be_repeated(root, fault) -> None:
    old = root.pointer.read_bytes()
    assert root.call("replace", *root.replacement(), LOCK_COMMAND_FAULT=fault)[0] == 9
    replaced = fault == "after exchange"
    assert root.named() == root.digest("successor" if replaced else "predecessor")
    assert (root.pointer.read_bytes() == old) is not replaced
    # An abandoned file is not a package source, so it cannot invalidate either lock.
    lock = json.loads((root.folder / "successor" / LOCK).read_text(encoding="utf-8"))
    assert package_sources(root.workspace) == lock["source"]
    code, output, error = root.call("replace", *root.replacement())
    assert code == 0, error
    assert json.loads(output)["state"] == ("already_replaced" if replaced else "replaced")
    assert root.named() == root.digest("successor")
    entry = root.history / json.loads(output)["history_entry"]
    assert (entry / HISTORY_POINTER).read_bytes() == old
    assert not list(root.pointer.parent.glob("*.part"))


def test_only_one_process_can_replace_the_lock(root) -> None:
    before = root.pointer.read_bytes()
    with only_issuer(root.pointer.parent):
        code, _output, error = root.call("replace", *root.replacement())
    assert code == 1 and "another process is issuing" in error
    assert root.pointer.read_bytes() == before and not root.history.exists()
    processes = [root.start("replace", *root.replacement()) for _ in range(3)]
    results = [(process.communicate(timeout=120), process.returncode) for process in processes]
    states = [json.loads(output)["state"] for (output, _error), code in results if code == 0]
    refused = [error for (_output, error), code in results if code != 0]
    assert states.count("replaced") == 1 and set(states) <= {"replaced", "already_replaced"}
    assert all("another process is issuing" in error for error in refused)
    assert root.named() == root.digest("successor") and len(list(root.history.iterdir())) == 1
