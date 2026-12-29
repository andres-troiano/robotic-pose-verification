# Isolated feature reconstruction

Isolated reconstruction renders each valid admitted proposal alone and stores feature evidence without labels, placements, visibility or outcome summaries. The scientific renderer remains `pose_verification.rendering.depth.render_depth`. An optional compiled candidate may observe those Python results during a development comparison. It cannot write the reference cache or change the default import.

Development reconstruction currently accepts Tube fitting and Zigzag only. Transfer scope is rejected before scene access. Labels are generated in a separate keyed store. Synthetic fixtures can exercise the path and cannot qualify a real run.

The current transfer gates for isolated reconstruction and bounded-memory cache remain pending until a reserved run and the outer driver exist. This page does not authorize outer execution.

## Command

A full uninterrupted command remains available, but development reconstruction should use bounded invocations on a 16 GB laptop. Scheduling limits do not change the canonical inventory or scientific scope.

`--max-new-views` counts only newly processed views. Verified completed views are reused and do not consume that limit. `--time-budget-seconds` is a soft limit: the run stops submitting new views after the budget, allows in-flight work to finish, and reports any overrun. `--reconstruction-only` stops after reconstruction and does not assemble an incomplete or complete cohort.

Resume requires matching scientific implementation hashes, candidate implementation and binary identity, and input/configuration identity. Worker count, progress frequency and scheduling limits may change between invocations. Observer reuse verifies evidence contents and provenance, not merely the presence of a JSON file.

The interrupted 4-worker development attempt left 39 Tube fitting shards under `artifacts/geometry/isolated_reconstruction/development/`. Those artifacts are preserved. They cannot be resumed by the current implementation because the stored manifest lacks the new identity groups and the observer files lack provenance. Do not rewrite those manifests or observer records. Recompute into a new output directory.

```bash
uv run python -m pose_verification.cli.reconstruct_features \
  --scope development \
  --root data/robi \
  --output-dir artifacts/geometry/isolated_reconstruction/development_controlled \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --lock artifacts/models/transfer_protocol_v3/lock_manifest.json \
  --preflight-dir artifacts/geometry/development_preflight_checked \
  --historical-cohort artifacts/geometry/development_gram_cohort \
  --historical-cache artifacts/models/development_spatial/cache \
  --candidate-library artifacts/geometry/rendering_pilot/build_guarded/triangle_depth.dylib \
  --compile-record artifacts/geometry/rendering_pilot/build_guarded/compile.json \
  --workers 1 \
  --time-budget-seconds 300 \
  --reconstruction-only
```

Subsequent incremental runs reuse the same output directory:

```bash
uv run python -m pose_verification.cli.reconstruct_features \
  --scope development \
  --root data/robi \
  --output-dir artifacts/geometry/isolated_reconstruction/development_controlled \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --lock artifacts/models/transfer_protocol_v3/lock_manifest.json \
  --preflight-dir artifacts/geometry/development_preflight_checked \
  --historical-cohort artifacts/geometry/development_gram_cohort \
  --historical-cache artifacts/models/development_spatial/cache \
  --candidate-library artifacts/geometry/rendering_pilot/build_guarded/triangle_depth.dylib \
  --compile-record artifacts/geometry/rendering_pilot/build_guarded/compile.json \
  --workers 1 \
  --time-budget-seconds 300 \
  --reconstruction-only \
  --resume
```

After every listed view has a verified shard or exclusion, assemble and validate:

```bash
uv run python -m pose_verification.cli.reconstruct_features \
  --scope development \
  --root data/robi \
  --output-dir artifacts/geometry/isolated_reconstruction/development_controlled \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --lock artifacts/models/transfer_protocol_v3/lock_manifest.json \
  --preflight-dir artifacts/geometry/development_preflight_checked \
  --historical-cohort artifacts/geometry/development_gram_cohort \
  --historical-cache artifacts/models/development_spatial/cache \
  --candidate-library artifacts/geometry/rendering_pilot/build_guarded/triangle_depth.dylib \
  --compile-record artifacts/geometry/rendering_pilot/build_guarded/compile.json \
  --workers 1 \
  --resume
```

Pass `--smoke-only` for deterministic coverage of both development categories. Pass `--skip-candidate` to reconstruct the Python reference without the observer.

Each invocation writes `progress.log`, `telemetry.jsonl`, `telemetry_latest.json` and `run_status.json`. Telemetry distinguishes coordinator lifetime peaks, instantaneous samples and aggregate worker peaks. Category rates use newly processed views only.
