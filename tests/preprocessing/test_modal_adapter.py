"""Offline contract checks for the optional Modal adapter."""

from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pose_verification.preprocessing import modal_adapter as adapter
from pose_verification.preprocessing.bundle import bundle_files
from pose_verification.preprocessing.coordinator import execute_plan, serial_dispatcher
from pose_verification.preprocessing.plan import BALANCED, build_plan
from pose_verification.preprocessing.storage import IntegrityError


class FakeVolume:
    def __init__(self, root: Path):
        self.root = root
        self.calls = []

    def _path(self, path):
        return self.root / path.lstrip("/")

    def hydrate(self):
        return self

    def listdir(self, path, recursive=False):
        base = self._path(path)
        if not base.exists():
            raise FileNotFoundError(path)
        return [SimpleNamespace(path=p.relative_to(self.root).as_posix(), type=1 if p.is_file() else 2,
                                size=p.stat().st_size if p.is_file() else 0) for p in base.rglob("*")]

    def read_file(self, path):
        yield self._path(path).read_bytes()

    @contextmanager
    def batch_upload(self, force=False):
        assert force is False

        def put_file(local, remote):
            target = self._path(remote)
            assert not target.exists()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(local.read() if hasattr(local, "read") else Path(local).read_bytes())

        yield SimpleNamespace(put_file=put_file)

    def reload(self):
        self.calls.append("reload")

    def commit(self):
        self.calls.append("commit")


class FakeImage:
    def __init__(self):
        self.files, self.steps = [], []

    def __getattr__(self, name):
        def step(*args, **kwargs):
            self.steps.append((name, args, kwargs))
            if name == "add_local_file":
                self.files.append((Path(args[0]), args[1]))
            return self
        return step


class FakeModal:
    def __init__(self, root: Path):
        self.volume = FakeVolume(root)
        self.image = FakeImage()
        self.options = []
        self.behaviour = []
        self.Volume = SimpleNamespace(from_name=lambda name, **kw: self.volume)
        self.Image = SimpleNamespace(debian_slim=lambda **kw: self.image)

    def App(self, name, include_source=True):
        assert include_source is False
        modal = self

        class App:
            def function(self, **options):
                modal.options.append(options)

                def decorate(fn):
                    assert fn is adapter.remote_task

                    def map_(requests, order_outputs=True, return_exceptions=False):
                        assert return_exceptions
                        for request in requests:
                            action = modal.behaviour.pop(0) if modal.behaviour else None
                            if action == "crash":
                                yield RuntimeError("crash")
                            elif action == "lost":
                                adapter.run_on_volume(modal.volume, modal.volume.root, request)
                                yield RuntimeError("lost")
                            elif action == "integrity":
                                yield {"status": "integrity_failure", "task_id": request["descriptor"]["task_id"],
                                       "error": "bad"}
                            else:
                                yield adapter.run_on_volume(modal.volume, modal.volume.root, request)

                    return SimpleNamespace(map=map_)
                return decorate

            @contextmanager
            def run(self, environment_name=None):
                yield self

        return App()


@pytest.fixture
def remote(workload):
    plan = build_plan(workload.bundle, strategy=BALANCED, n_tasks=3)
    local = workload.root / "local"
    log = execute_plan(workload.bundle_dir, local, plan, serial_dispatcher(workload.bundle_dir, local))
    client = FakeModal(workload.root / "volume")
    token = adapter.authorization_token("pilot", workload.bundle["fingerprint"])
    common = {"volume_name": "pilot", "authorization": token, "client": client}
    return SimpleNamespace(plan=plan, local=local, log=log, client=client, common=common, w=workload)


def _compat(remote):
    adapter.stage_bundle(remote.w.bundle_dir, **remote.common)
    return adapter.check_compatibility(remote.w.bundle_dir, remote.w.root / "compat", remote.plan, remote.local,
                                       remote_run="compat", **remote.common)


def test_import_and_dry_run_do_not_load_modal(workload):
    plan = build_plan(workload.bundle, strategy=BALANCED, n_tasks=2)
    report = adapter.dry_run(workload.bundle_dir, plan, rates=adapter.Rates(seconds_per_key=1.0))
    assert report["kind"] == "estimate" and report["executed"] is False
    assert report["n_tasks"] == 2 and report["estimated_compute_usd"] > 0
    code = "import sys, pose_verification.preprocessing.modal_adapter; print('modal' in sys.modules, 'numpy' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False False"
    assert "modal" not in sys.modules


def test_remote_actions_require_explicit_authorization(remote):
    with pytest.raises(PermissionError):
        adapter.stage_bundle(remote.w.bundle_dir, volume_name="pilot", authorization=None, client=remote.client)
    with pytest.raises(PermissionError):
        adapter.stage_bundle(remote.w.bundle_dir, volume_name="other",
                             authorization=remote.common["authorization"], client=remote.client)
    assert not remote.client.volume.root.exists()


def test_staging_uploads_only_the_allowlist(remote):
    result = adapter.stage_bundle(remote.w.bundle_dir, **remote.common)
    staged = remote.client.volume.root / result["staged"]
    present = sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file())
    assert present == sorted(bundle_files(remote.w.bundle))
    assert adapter.stage_bundle(remote.w.bundle_dir, **remote.common)["uploaded"] == 0


def test_execution_requires_staging_and_compatibility(remote):
    with pytest.raises(IntegrityError, match="staged bundle"):
        adapter.check_compatibility(remote.w.bundle_dir, remote.w.root / "c0", remote.plan, remote.local,
                                    remote_run="c0", **remote.common)
    with pytest.raises(IntegrityError, match="compatibility"):
        adapter.execute_remote(remote.w.bundle_dir, remote.w.root / "r0", remote.plan, {}, remote_run="r0",
                               **remote.common)
    record = _compat(remote)
    assert record["exact"]
    assert remote.client.options[0]["max_containers"] == 1
    with pytest.raises(IntegrityError, match="compatibility"):
        adapter.require_compatibility({**record, "exact": False}, remote.plan)


def test_remote_execution_matches_local_content_with_bounded_retries(remote):
    record = _compat(remote)
    remote.client.behaviour = ["crash", "lost"]
    log = adapter.execute_remote(remote.w.bundle_dir, remote.w.root / "remote", remote.plan, record,
                                 remote_run="arm", **remote.common)
    assert log["content_fingerprint"] == remote.log["content_fingerprint"]
    assert log["duplicate_attempts"] == []
    options = remote.client.options[-1]
    assert options["max_containers"] == 4 and options["min_containers"] == 0 and options["retries"] == 0
    assert "gpu" not in options and options["include_source"] is False
    assert remote.client.volume.calls[-2:] == ["reload", "commit"]
    resumed = adapter.execute_remote(remote.w.bundle_dir, remote.w.root / "remote", remote.plan, record,
                                     remote_run="arm", resume=True, **remote.common)
    assert resumed["dispatched"] == []


def test_integrity_failures_are_not_retried(remote):
    record = _compat(remote)
    remote.client.behaviour = ["integrity", "crash", "crash", "crash"]
    with pytest.raises(IntegrityError, match="bad"):
        adapter.execute_remote(remote.w.bundle_dir, remote.w.root / "remote", remote.plan, record,
                               remote_run="arm", **remote.common)
    assert remote.client.behaviour == ["crash"]


def test_retries_are_bounded(remote):
    record = _compat(remote)
    remote.client.behaviour = ["crash"] * 10
    with pytest.raises(RuntimeError, match="bounded retries"):
        adapter.execute_remote(remote.w.bundle_dir, remote.w.root / "remote", remote.plan, record,
                               remote_run="arm", **remote.common)
    assert len(remote.client.behaviour) == 4


def test_image_contains_only_allowlisted_sources_and_locked_dependencies():
    client = FakeModal(Path("unused"))
    adapter.build_image(client)
    root = adapter.package_root()
    assert [src.relative_to(root).as_posix() for src, _ in client.image.files] == list(adapter.SOURCE_MODULES)
    assert all(dst.startswith("/root/pose_verification/") for _, dst in client.image.files)
    pins = {}
    for line in (root / adapter.REQUIREMENTS_FILE).read_text().splitlines():
        if line and not line.startswith("#"):
            spec, digest = line.split(" --hash=")
            name, version = spec.split("==")
            pins[name] = (version, digest)
    assert set(pins) == {"numpy", "pillow"}
    for name, (version, digest) in pins.items():
        assert version == metadata.version(name)
        assert digest.startswith("sha256:") and len(digest) == 71


def test_remote_sources_are_self_contained(tmp_path):
    root = adapter.package_root()
    for name in adapter.SOURCE_MODULES:
        target = tmp_path / "pose_verification" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import pose_verification.preprocessing.worker as w, pose_verification.preprocessing.modal_adapter;"
        "assert w.__file__.startswith(sys.argv[1]); w.implementation_fingerprint()"
    )
    subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], check=True, cwd=tmp_path)


def test_pilot_bounds():
    with pytest.raises(ValueError):
        adapter.RemoteSettings(containers=5)
    with pytest.raises(ValueError):
        adapter.RemoteSettings(application_retries=3)
