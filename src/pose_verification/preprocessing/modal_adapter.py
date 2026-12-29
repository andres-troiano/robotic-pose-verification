"""Opt-in Modal Functions adapter for preprocessing tasks.

Importing this module and producing a dry run never import Modal or touch the network.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import gc
import hashlib
import importlib
import io
import json
import os
from pathlib import Path, PurePosixPath

MODAL_CLIENT_VERSION = "1.7.1"
MOUNT = "/vol"
REMOTE_SOURCE = "/root"
PYTHON_VERSION = "3.12"
NATIVE_PACKAGES = ("zlib1g",)
REQUIREMENTS_FILE = "preprocessing/remote_requirements.txt"
THREAD_ENV = {
    name: "1"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
}
SOURCE_MODULES = (
    "__init__.py",
    "datasets/__init__.py",
    "datasets/archives.py",
    "datasets/category_plan.py",
    "datasets/cohort.py",
    "datasets/robi_inventory.py",
    "datasets/robi_layout.py",
    "datasets/robi_scene.py",
    "decisions/__init__.py",
    "decisions/selection.py",
    "evaluation/__init__.py",
    "evaluation/development.py",
    "evaluation/eligibility.py",
    "evaluation/evidence_cache.py",
    "evaluation/handoffs.py",
    "evaluation/labels.py",
    "evaluation/shards.py",
    "evaluation/support.py",
    "evaluation/weighting.py",
    "geometry/__init__.py",
    "geometry/camera.py",
    "geometry/mesh.py",
    "geometry/transforms.py",
    "models/__init__.py",
    "models/spatial_cache.py",
    "models/spatial_maps.py",
    "preprocessing/__init__.py",
    "preprocessing/bundle.py",
    "preprocessing/modal_adapter.py",
    "preprocessing/plan.py",
    "preprocessing/storage.py",
    "preprocessing/worker.py",
    "rendering/__init__.py",
    "rendering/depth.py",
)
PLATFORM_RETRIES = (
    "Modal restarts preempted inputs on the same input.",
    "Crashed containers of an ephemeral app are rescheduled until a failure-rate limit is reached.",
    "The client retries internal platform failures independently of the application retry limit.",
)


@dataclass(frozen=True)
class RemoteSettings:
    containers: int = 4
    cpu: float = 1.0
    memory_mib: int = 1024
    timeout_seconds: int = 300
    startup_timeout_seconds: int = 120
    scaledown_seconds: int = 2
    application_retries: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.containers <= 4:
            raise ValueError("the remote pilot allows between 1 and 4 containers")
        if not 0 <= self.application_retries <= 2:
            raise ValueError("application retries must be between 0 and 2")
        if not 0.125 <= self.cpu <= 2 or not 128 <= self.memory_mib <= 4096:
            raise ValueError("remote CPU or memory request is outside the pilot bounds")
        if not 1 <= self.timeout_seconds <= 900 or not 1 <= self.startup_timeout_seconds <= 600:
            raise ValueError("remote timeouts are outside the pilot bounds")
        if not 2 <= self.scaledown_seconds <= 60:
            raise ValueError("scaledown window must be between 2 and 60 seconds")


@dataclass(frozen=True)
class Rates:
    cpu_per_core_second: float = 0.0000131
    memory_per_gib_second: float = 0.00000222
    seconds_per_key: float = 0.05
    startup_seconds_per_container: float = 10.0


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def image_spec() -> dict:
    root = package_root()
    return {
        "base": "debian_slim",
        "python": PYTHON_VERSION,
        "platform": "linux/amd64",
        "native_packages": list(NATIVE_PACKAGES),
        "requirements": (root / REQUIREMENTS_FILE).read_text(encoding="utf-8"),
        "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_MODULES},
        "environment": dict(THREAD_ENV),
    }


def image_fingerprint() -> str:
    return hashlib.sha256(json.dumps(image_spec(), sort_keys=True).encode()).hexdigest()


def function_options(settings: RemoteSettings) -> dict:
    return {
        "cpu": (settings.cpu, settings.cpu),
        "memory": (settings.memory_mib, settings.memory_mib),
        "min_containers": 0,
        "max_containers": settings.containers,
        "buffer_containers": 0,
        "scaledown_window": settings.scaledown_seconds,
        "retries": 0,
        "timeout": settings.timeout_seconds,
        "startup_timeout": settings.startup_timeout_seconds,
        "block_network": True,
        "include_source": False,
        "env": dict(THREAD_ENV),
    }


def dry_run(bundle_dir: Path, plan: Mapping, settings: RemoteSettings = RemoteSettings(),
            rates: Rates = Rates()) -> dict:
    from pose_verification.preprocessing.bundle import bundle_files, load_bundle
    from pose_verification.preprocessing.plan import TENSOR_BYTES, validate_plan

    bundle = load_bundle(bundle_dir)
    plan = validate_plan(plan, bundle)
    files = bundle_files(bundle)
    input_bytes = sum((Path(bundle_dir) / name).stat().st_size for name in files)
    n_keys = len(plan["keys"])
    per_second = settings.cpu * rates.cpu_per_core_second + settings.memory_mib / 1024 * rates.memory_per_gib_second
    containers = min(settings.containers, len(plan["tasks"]))
    overhead = containers * (rates.startup_seconds_per_container + settings.scaledown_seconds)
    compute = n_keys * rates.seconds_per_key
    ceiling = len(plan["tasks"]) * (1 + settings.application_retries) * settings.timeout_seconds
    return {
        "kind": "estimate",
        "executed": False,
        "bundle_fingerprint": bundle["fingerprint"],
        "plan_fingerprint": plan["fingerprint"],
        "strategy": plan["strategy"],
        "n_tasks": len(plan["tasks"]),
        "n_keys": n_keys,
        "keys_per_task": [len(t["keys"]) for t in plan["tasks"]],
        "settings": asdict(settings),
        "function_options": function_options(settings),
        "image_fingerprint": image_fingerprint(),
        "staged_files": len(files),
        "input_bytes": input_bytes,
        "output_tensor_bytes": n_keys * TENSOR_BYTES,
        "rates": asdict(rates),
        "estimated_container_seconds": compute + overhead,
        "estimated_compute_usd": (compute + overhead) * per_second,
        "timeout_bound_usd": ceiling * per_second,
        "assumptions": [
            "Every container bills its full CPU and memory request while active.",
            "Per-key time is an assumption supplied by the operator.",
            "Storage, egress and image builds are excluded.",
            "The timeout bound covers application retries only; platform retries can add cost.",
            "These figures are projections, not billing.",
        ],
        "platform_retries": list(PLATFORM_RETRIES),
    }


def authorization_token(volume_name: str, bundle_fingerprint: str) -> str:
    return f"{volume_name}:{bundle_fingerprint[:12]}"


def _require_authorization(token: str | None, volume_name: str, bundle_fingerprint: str) -> None:
    if token != authorization_token(volume_name, bundle_fingerprint):
        raise PermissionError("remote action requires an explicit authorization for this volume and bundle")


def _modal(client=None):
    if client is not None:
        return client
    try:
        modal = importlib.import_module("modal")
    except ImportError as exc:
        raise RuntimeError(f"install the optional Modal client {MODAL_CLIENT_VERSION} to use this action") from exc
    if modal.__version__ != MODAL_CLIENT_VERSION:
        raise RuntimeError(f"expected Modal client {MODAL_CLIENT_VERSION}, found {modal.__version__}")
    return modal


def _volume(modal, name: str, environment: str | None, *, create: bool):
    volume = modal.Volume.from_name(name, environment_name=environment, create_if_missing=create, version=2)
    volume.hydrate()
    return volume


def _list_files(volume, root: str) -> dict[str, int]:
    prefix = root.strip("/")
    try:
        entries = volume.listdir("/" + prefix, recursive=True)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        if type(exc).__name__ == "NotFoundError":
            return {}
        raise
    files = {}
    for entry in entries:
        if int(entry.type) == 2:
            continue
        if int(entry.type) != 1:
            raise ValueError(f"unexpected volume entry: {entry.path}")
        path = entry.path.lstrip("/")
        if not path.startswith(prefix + "/"):
            raise ValueError(f"volume entry outside {prefix}: {entry.path}")
        files[path[len(prefix) + 1:]] = entry.size
    return files


def _read(volume, path: str) -> bytes:
    return b"".join(volume.read_file("/" + path.lstrip("/")))


def _bundle_root(bundle: Mapping) -> str:
    return f"bundles/{bundle['fingerprint']}"


def _verify_staged(volume, bundle: Mapping) -> None:
    from pose_verification.preprocessing.bundle import BUNDLE_FILE, EVIDENCE_FILES, bundle_files
    from pose_verification.preprocessing.storage import IntegrityError

    root = _bundle_root(bundle)
    staged = _list_files(volume, root)
    if set(staged) != set(bundle_files(bundle)):
        raise IntegrityError("staged bundle is missing or differs from the allowlist")
    if json.loads(_read(volume, f"{root}/{BUNDLE_FILE}")) != bundle:
        raise IntegrityError("staged bundle manifest differs from the local bundle")
    for view in bundle["views"]:
        folder = PurePosixPath(view["evidence"]).parent
        for name in EVIDENCE_FILES:
            digest = hashlib.sha256(_read(volume, f"{root}/{folder}/{name}")).hexdigest()
            if digest != view["files"][name]:
                raise IntegrityError(f"staged evidence differs for {view['view_key']}")


def stage_bundle(bundle_dir: Path, *, volume_name: str, authorization: str | None,
                 environment: str | None = None, client=None) -> dict:
    """Upload only the allowlisted bundle files to a volume."""

    from pose_verification.preprocessing.bundle import bundle_files, load_bundle
    from pose_verification.preprocessing.storage import IntegrityError

    bundle = load_bundle(bundle_dir)
    _require_authorization(authorization, volume_name, bundle["fingerprint"])
    volume = _volume(_modal(client), volume_name, environment, create=True)
    root = _bundle_root(bundle)
    if _list_files(volume, root):
        _verify_staged(volume, bundle)
        return {"staged": root, "uploaded": 0}
    files = bundle_files(bundle)
    with volume.batch_upload(force=False) as batch:
        for name in files:
            batch.put_file(Path(bundle_dir) / name, f"/{root}/{name}")
    try:
        _verify_staged(volume, bundle)
    except IntegrityError as exc:
        raise IntegrityError(f"staging verification failed: {exc}") from exc
    return {"staged": root, "uploaded": len(files)}


def remote_task(request: dict) -> dict:
    """Entry point executed inside a Modal container."""

    os.environ.update(THREAD_ENV)
    modal = importlib.import_module("modal")
    volume = modal.Volume.from_name(request["volume"], environment_name=request["environment"])
    return run_on_volume(volume, Path(MOUNT), request)


def run_on_volume(volume, mount: Path, request: Mapping) -> dict:
    from pose_verification.preprocessing.storage import safe_id
    from pose_verification.preprocessing.worker import run_attempt

    descriptor = request["descriptor"]
    gc.collect()
    volume.reload()
    try:
        bundle_dir = mount / "bundles" / safe_id(request["bundle"])
        run_dir = mount / "runs" / safe_id(request["run"])
        receipt = run_attempt(bundle_dir, run_dir, descriptor)
    except (ValueError, KeyError) as exc:
        receipt = {"status": "integrity_failure", "task_id": descriptor["task_id"], "error": str(exc)}
    except OSError as exc:
        receipt = {"status": "transient_failure", "task_id": descriptor["task_id"], "error": str(exc)}
    gc.collect()
    volume.commit()
    return receipt


def build_image(modal):
    root = package_root()
    image = modal.Image.debian_slim(python_version=PYTHON_VERSION, platform="linux/amd64")
    image = image.apt_install(*NATIVE_PACKAGES)
    image = image.pip_install_from_requirements(
        str(root / REQUIREMENTS_FILE), extra_options="--require-hashes --only-binary=:all: --no-deps"
    )
    image = image.env(dict(THREAD_ENV))
    for name in SOURCE_MODULES:
        image = image.add_local_file(root / name, f"{REMOTE_SOURCE}/pose_verification/{name}")
    return image


def _export_attempts(volume, remote_run: str, run_dir: Path) -> int:
    from pose_verification.preprocessing.storage import IntegrityError, relative_path, write_bytes_once
    from pose_verification.preprocessing.worker import COMPLETE_FILE

    root = f"runs/{remote_run}/attempts"
    files = _list_files(volume, root)
    copied = 0
    # Copy completion markers last so an interrupted export leaves an incomplete attempt.
    for name in sorted(files, key=lambda n: (n.endswith(COMPLETE_FILE), n)):
        target = relative_path(Path(run_dir) / "attempts", name)
        if target.exists():
            continue
        payload = _read(volume, f"{root}/{name}")
        if len(payload) != files[name]:
            raise IntegrityError(f"exported size mismatch for {name}")
        write_bytes_once(target, payload)
        copied += len(payload)
    return copied


def _refresh_incomplete(run_dir: Path) -> None:
    """Drop local copies of incomplete attempts so a later export can fetch their final state."""

    import shutil
    from pose_verification.preprocessing.worker import COMPLETE_FILE

    root = Path(run_dir) / "attempts"
    if root.is_dir():
        for attempt in root.glob("*/*"):
            if attempt.is_dir() and not (attempt / COMPLETE_FILE).exists():
                shutil.rmtree(attempt)


class _Session:
    def __init__(self, modal, volume, volume_name, environment, bundle, remote_run, run_dir, settings):
        self.modal, self.volume, self.volume_name, self.environment = modal, volume, volume_name, environment
        self.bundle, self.remote_run, self.run_dir, self.settings = bundle, remote_run, Path(run_dir), settings
        self.exported_bytes = 0

    def sync(self) -> None:
        _refresh_incomplete(self.run_dir)
        self.exported_bytes += _export_attempts(self.volume, self.remote_run, self.run_dir)

    def ensure_plan(self, plan: Mapping) -> None:
        from pose_verification.preprocessing.storage import IntegrityError, canonical_json

        root = f"runs/{self.remote_run}"
        existing = _list_files(self.volume, root)
        if "plan.json" in existing:
            if json.loads(_read(self.volume, f"{root}/plan.json")) != plan:
                raise IntegrityError("remote run holds another plan")
            return
        if existing:
            raise IntegrityError("remote run exists without a plan")
        payload = io.BytesIO(canonical_json(plan) + b"\n")
        with self.volume.batch_upload(force=False) as batch:
            batch.put_file(payload, f"/{root}/plan.json")

    def dispatch(self, descriptors: list[dict]) -> Iterable[dict]:
        from pose_verification.preprocessing.coordinator import reconcile
        from pose_verification.preprocessing.storage import IntegrityError, read_json

        plan = read_json(self.run_dir / "plan.json")
        self.ensure_plan(plan)
        app = self.modal.App("pose-verification-preprocessing", include_source=False)
        function = app.function(
            image=build_image(self.modal),
            volumes={MOUNT: self.volume},
            **function_options(self.settings),
        )(remote_task)
        pending = list(descriptors)
        with app.run(environment_name=self.environment):
            for round_index in range(self.settings.application_retries + 1):
                requests = [
                    {
                        "volume": self.volume_name,
                        "environment": self.environment,
                        "bundle": self.bundle["fingerprint"],
                        "run": self.remote_run,
                        "descriptor": d,
                    }
                    for d in pending
                ]
                results = list(function.map(requests, order_outputs=True, return_exceptions=True))
                self.sync()
                if len(results) != len(pending):
                    raise IntegrityError("remote results do not match the dispatched tasks")
                failed = []
                for descriptor, result in zip(pending, results, strict=True):
                    if isinstance(result, dict):
                        if result.get("task_id") != descriptor["task_id"]:
                            raise IntegrityError("remote receipt names another task")
                        if result.get("status") == "integrity_failure":
                            raise IntegrityError(result.get("error", "remote integrity failure"))
                        if result.get("status") == "complete":
                            yield result
                            continue
                    failed.append(descriptor)
                if not failed:
                    return
                accepted = reconcile(self.run_dir, plan, self.bundle)["accepted"]
                pending = [d for d in failed if d["task_id"] not in accepted]
                if not pending:
                    return
                if round_index == self.settings.application_retries:
                    raise RuntimeError(f"{len(pending)} remote tasks failed after bounded retries")


def _session(bundle_dir, run_dir, plan, *, volume_name, remote_run, authorization, environment, settings, client):
    from pose_verification.preprocessing.bundle import load_bundle
    from pose_verification.preprocessing.plan import validate_plan
    from pose_verification.preprocessing.storage import safe_id

    bundle = load_bundle(bundle_dir)
    plan = validate_plan(plan, bundle)
    safe_id(remote_run)
    _require_authorization(authorization, volume_name, bundle["fingerprint"])
    modal = _modal(client)
    volume = _volume(modal, volume_name, environment, create=False)
    _verify_staged(volume, bundle)
    return _Session(modal, volume, volume_name, environment, bundle, remote_run, run_dir, settings), plan


def check_compatibility(bundle_dir: Path, run_dir: Path, plan: Mapping, reference_run: Path, *,
                        volume_name: str, remote_run: str, authorization: str | None,
                        task_indexes: Sequence[int] = (0,), environment: str | None = None,
                        client=None) -> dict:
    """Run a few tasks on one container and require exact agreement with a local run."""

    from pose_verification.preprocessing.coordinator import open_run, reconcile
    from pose_verification.preprocessing.reader import PartitionedTensors
    from pose_verification.preprocessing.storage import IntegrityError, write_json_once
    from pose_verification.preprocessing.worker import task_descriptor

    reference = PartitionedTensors(reference_run).manifest
    if reference["plan_fingerprint"] != plan["fingerprint"]:
        raise IntegrityError("compatibility reference must come from the same plan")
    if not task_indexes or len(task_indexes) > 2:
        raise ValueError("compatibility checks use one or two tasks")
    tasks = [plan["tasks"][i] for i in task_indexes]
    if any(not t["keys"] for t in tasks):
        raise ValueError("compatibility tasks must contain tensors")
    session, plan = _session(bundle_dir, run_dir, plan, volume_name=volume_name, remote_run=remote_run,
                             authorization=authorization, environment=environment,
                             settings=RemoteSettings(containers=1, application_retries=0), client=client)
    open_run(run_dir, plan, resume=False)
    receipts = list(session.dispatch([task_descriptor(plan, t, "compat") for t in tasks]))
    state = reconcile(run_dir, plan, session.bundle)
    expected = {p["task_id"]: p["content"] for p in reference["partitions"]}
    mismatched = [t["index"] for t in tasks
                  if state["accepted"].get(t["task_id"], {}).get("content") != expected[t["task_id"]]]
    record = {
        "schema": "preprocessing_compatibility_v1",
        "bundle_fingerprint": plan["bundle_fingerprint"],
        "implementation_fingerprint": plan["implementation_fingerprint"],
        "preprocessing_fingerprint": plan["preprocessing_fingerprint"],
        "image_fingerprint": image_fingerprint(),
        "tasks": [t["task_id"] for t in tasks],
        "n_keys": sum(len(t["keys"]) for t in tasks),
        "mismatched_tasks": mismatched,
        "exact": not mismatched,
        "receipts": receipts,
    }
    write_json_once(Path(run_dir) / "compatibility.json", record)
    return record


def require_compatibility(record: Mapping, plan: Mapping) -> None:
    from pose_verification.preprocessing.storage import IntegrityError

    expected = {
        "schema": "preprocessing_compatibility_v1",
        "bundle_fingerprint": plan["bundle_fingerprint"],
        "implementation_fingerprint": plan["implementation_fingerprint"],
        "preprocessing_fingerprint": plan["preprocessing_fingerprint"],
        "image_fingerprint": image_fingerprint(),
    }
    if any(record.get(k) != v for k, v in expected.items()) or record.get("exact") is not True \
            or record.get("mismatched_tasks") != [] or not record.get("n_keys"):
        raise IntegrityError("a matching exact compatibility check is required before remote execution")


def execute_remote(bundle_dir: Path, run_dir: Path, plan: Mapping, compatibility: Mapping, *,
                   volume_name: str, remote_run: str, authorization: str | None,
                   settings: RemoteSettings = RemoteSettings(), resume: bool = False,
                   environment: str | None = None, client=None) -> dict:
    from pose_verification.preprocessing.coordinator import execute_plan, open_run
    from pose_verification.preprocessing.storage import IntegrityError

    require_compatibility(compatibility, plan)
    session, plan = _session(bundle_dir, run_dir, plan, volume_name=volume_name, remote_run=remote_run,
                             authorization=authorization, environment=environment, settings=settings,
                             client=client)
    if not resume and _list_files(session.volume, f"runs/{remote_run}"):
        raise IntegrityError("remote run already exists; resume it or choose another name")
    open_run(run_dir, plan, resume=resume)
    session.sync()
    log = execute_plan(bundle_dir, run_dir, plan, session.dispatch, resume=True)
    return {**log, "exported_bytes": session.exported_bytes}
