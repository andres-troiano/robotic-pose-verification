import json
from pathlib import Path

from pose_verification.evaluation.cache_training import job_dir, job_is_complete, run_cpu_pair_job
from pose_verification.models.signed_reader import verify_signed_cache


def test_completed_job_is_reused_and_partial_attempt_is_rejected(
    synthetic_signed_cache, tmp_path: Path
) -> None:
    cohort, cache = synthetic_signed_cache
    verified = verify_signed_cache(cache_dir=cache, cohort_dir=cohort, camera_policy="gram")
    keys = list(verified.mapping)
    tables = {
        "train_keys": keys[:2],
        "target_keys": keys[2:],
        "labels": {keys[0]: True, keys[1]: False},
        "weights": {keys[0]: 1.0, keys[1]: 1.0},
    }
    output = tmp_path / "jobs"
    first = run_cpu_pair_job(
        cache_dir=cache,
        receipt=verified.receipt,
        tables=tables,
        output_dir=output,
        seed=17,
    )
    interrupted = run_cpu_pair_job(
        cache_dir=cache,
        receipt=verified.receipt,
        tables=tables,
        output_dir=output,
        seed=29,
        interrupt_before_complete=True,
    )
    assert first["complete"] is True
    assert interrupted["complete"] is False
    assert job_is_complete(job_dir(output, 17))
    assert not job_is_complete(job_dir(output, 29))
    reused = run_cpu_pair_job(
        cache_dir=cache,
        receipt=verified.receipt,
        tables=tables,
        output_dir=output,
        seed=17,
    )
    recovered = run_cpu_pair_job(
        cache_dir=cache,
        receipt=verified.receipt,
        tables=tables,
        output_dir=output,
        seed=29,
    )
    assert reused["reused"] is True
    assert recovered["complete"] is True
    assert job_is_complete(job_dir(output, 29))
    partial = job_dir(output, 29).with_name("seed_29.partial")
    assert partial.is_dir()
    assert not (partial / "COMPLETE.json").is_file()
    marker = json.loads((job_dir(output, 17) / "COMPLETE.json").read_text(encoding="utf-8"))
    assert marker["methods"]["signed"]["final_sha256"] == first["methods"]["signed"]["final_sha256"]
