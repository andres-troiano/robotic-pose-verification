"""Persistent reconstruction telemetry from standard-library measurements."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import json
import os
from pathlib import Path
import resource
import sys
import time


def current_rss_bytes() -> int | None:
    if sys.platform.startswith("linux"):
        try:
            pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, IndexError, ValueError):
            return None
    if sys.platform == "darwin":
        return _darwin_rss_bytes()
    return None


def peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage * 1024)


def cpu_times_s() -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {"user_s": float(usage.ru_utime), "system_s": float(usage.ru_stime)}


class RunTelemetry:
    def __init__(self, output_dir: Path, *, workers: int) -> None:
        self.output_dir = Path(output_dir)
        self.workers = workers
        self.started = time.perf_counter()
        self.cpu_started = cpu_times_s()
        self.samples_path = self.output_dir / "telemetry.jsonl"
        self.latest_path = self.output_dir / "telemetry_latest.json"
        self.completed = 0
        self.reused = 0
        self.new_views = 0
        self.proposals = 0
        self.compared = 0
        self.failures = 0
        self.render_s = 0.0
        self.candidate_s = 0.0
        self.worker_peak_rss: list[int] = []
        self.category_new = defaultdict(int)
        self.category_elapsed = defaultdict(float)
        self.category_proposals = defaultdict(int)
        self.last_view_key = None
        self.category = None
        self.scene = None
        self.active_tasks = 0
        self.max_in_flight = 0
        self.stage = "setup"

    def record_receipt(self, receipt: Mapping[str, object], *, active_tasks: int) -> None:
        self.completed += 1
        reused = bool(receipt.get("reused"))
        self.reused += int(reused)
        self.new_views += int(not reused)
        self.proposals += int(receipt.get("n_proposals") or 0)
        self.compared += int(receipt.get("n_compared") or 0)
        self.failures += int(receipt.get("n_mismatch") or 0)
        self.render_s += float(receipt.get("render_s") or 0.0)
        self.candidate_s += float(receipt.get("candidate_s") or 0.0)
        peak = receipt.get("peak_rss_bytes")
        if isinstance(peak, int):
            self.worker_peak_rss.append(peak)
        view_key = str(receipt.get("view_key"))
        self.last_view_key = view_key
        category, scene, *_rest = view_key.split("|")
        self.category = category
        self.scene = int(scene)
        self.active_tasks = active_tasks
        self.max_in_flight = max(self.max_in_flight, active_tasks)
        if not reused:
            elapsed = float(receipt.get("elapsed_s") or 0.0)
            self.category_new[category] += 1
            self.category_elapsed[category] += elapsed
            self.category_proposals[category] += int(receipt.get("n_proposals") or 0)
        self.sample(event="view")

    def sample(self, *, event: str, extra: Mapping[str, object] | None = None) -> dict[str, object]:
        elapsed = time.perf_counter() - self.started
        cpu_now = cpu_times_s()
        cpu_delta = (cpu_now["user_s"] + cpu_now["system_s"]) - (
            self.cpu_started["user_s"] + self.cpu_started["system_s"]
        )
        payload = {
            "event": event,
            "stage": self.stage,
            "elapsed_wall_s": elapsed,
            "completed_views": self.completed,
            "reused_views": self.reused,
            "new_views": self.new_views,
            "completed_proposals": self.proposals,
            "compared_proposals": self.compared,
            "failures": self.failures,
            "category": self.category,
            "scene": self.scene,
            "last_view_key": self.last_view_key,
            "workers": self.workers,
            "active_tasks": self.active_tasks,
            "max_in_flight": self.max_in_flight,
            "coordinator_cpu_s": cpu_delta,
            "coordinator_cpu_utilization": (cpu_delta / elapsed) if elapsed > 0 else None,
            "coordinator_instantaneous_rss_bytes": current_rss_bytes(),
            "coordinator_lifetime_peak_rss_bytes": peak_rss_bytes(),
            "worker_lifetime_peak_rss_bytes_max": max(self.worker_peak_rss) if self.worker_peak_rss else None,
            "worker_lifetime_peak_rss_bytes_sum": sum(self.worker_peak_rss) if self.worker_peak_rss else None,
            "reference_rendering_s": self.render_s,
            "candidate_rendering_s": self.candidate_s,
            "throughput_views_per_s": (self.completed / elapsed) if elapsed > 0 else None,
            "throughput_new_views_per_s": (self.new_views / elapsed) if elapsed > 0 else None,
            "rates_by_category": self._rates_by_category(),
            "measurement_kinds": {
                "elapsed_wall_s": "instantaneous_elapsed",
                "coordinator_cpu_utilization": "interval_aggregate",
                "coordinator_instantaneous_rss_bytes": "instantaneous_sample",
                "coordinator_lifetime_peak_rss_bytes": "process_lifetime_peak",
                "worker_lifetime_peak_rss_bytes_max": "aggregate_worker_lifetime_peak",
                "rates_by_category": "measured_new_view_rates",
            },
        }
        if extra:
            payload.update(dict(extra))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.samples_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")
        self.latest_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        return payload

    def _rates_by_category(self) -> dict[str, dict[str, float | int | None]]:
        rates = {}
        for category, n_views in sorted(self.category_new.items()):
            elapsed = self.category_elapsed[category]
            rates[category] = {
                "new_views": n_views,
                "proposals": self.category_proposals[category],
                "summed_view_elapsed_s": elapsed,
                "views_per_s": (n_views / elapsed) if elapsed > 0 else None,
            }
        return rates


def _darwin_rss_bytes() -> int | None:
    try:
        import ctypes
        import ctypes.util
    except ImportError:
        return None
    libc_name = ctypes.util.find_library("c")
    if libc_name is None:
        return None
    libc = ctypes.CDLL(libc_name, use_errno=True)

    class TimeValue(ctypes.Structure):
        _fields_ = [("seconds", ctypes.c_int), ("microseconds", ctypes.c_int)]

    class MachTaskBasicInfo(ctypes.Structure):
        _fields_ = [
            ("virtual_size", ctypes.c_uint64),
            ("resident_size", ctypes.c_uint64),
            ("resident_size_max", ctypes.c_uint64),
            ("user_time", TimeValue),
            ("system_time", TimeValue),
            ("policy", ctypes.c_int),
            ("suspend_count", ctypes.c_int),
        ]

    info = MachTaskBasicInfo()
    count = ctypes.c_uint32(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_uint32))
    mach_task_self = libc.mach_task_self
    mach_task_self.restype = ctypes.c_uint32
    result = libc.task_info(
        mach_task_self(),
        20,
        ctypes.byref(info),
        ctypes.byref(count),
    )
    if result != 0:
        return None
    return int(info.resident_size)
