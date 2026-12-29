# Isolated feature reconstruction

Isolated reconstruction renders each valid admitted proposal alone and stores feature evidence without labels, placements, visibility or outcome summaries. The scientific renderer remains `pose_verification.rendering.depth.render_depth`. An optional compiled candidate may observe those Python results during a development comparison. It cannot write the reference cache or change the default import.

Development reconstruction currently accepts Tube fitting and Zigzag only. Transfer scope is rejected before scene access. Labels are generated in a separate keyed store. Synthetic fixtures can exercise the path and cannot qualify a real run.

The current transfer gates for isolated reconstruction and bounded-memory cache remain pending until a reserved run and the outer driver exist. This page does not authorize outer execution.

## Command

A full uninterrupted command remains available, but development reconstruction should use bounded invocations on a 16 GB laptop. Scheduling limits do not change the canonical inventory or scientific scope.

`--max-new-views` counts only newly processed views. Verified completed views are reused and do not consume that limit. `--time-budget-seconds` is a soft limit: the run stops submitting new views after the budget, allows in-flight work to finish, and reports any overrun. `--reconstruction-only` stops after reconstruction and does not assemble an incomplete or complete cohort.

Resume requires matching scientific implementation hashes, candidate implementation and binary identity, and input/configuration identity. Runs created before the renderer identity was recorded cannot be resumed and remain unchanged. Worker count, progress frequency and scheduling limits may change between invocations. Observer reuse verifies evidence contents and provenance, not merely the presence of a JSON file.

Pooling is a separate run inside the output directory and has its own resume decision. When `preprocess_run/` does not exist, pooling starts fresh even if reconstruction was resumed. When it exists, its stored plan must equal the requested plan and its completed tasks are validated and reused. A directory without a stored plan, a changed plan, a corrupted task or a signed cache without its preprocessing run is refused and left in place. A label store left in `labels.staging/` by a killed process is also refused until it is inspected and moved.

The interrupted 4-worker development attempt left 39 Tube fitting shards under `artifacts/geometry/isolated_reconstruction/development/`. Those artifacts are preserved. They cannot be resumed by the current implementation because the stored manifest lacks the new identity groups and the observer files lack provenance. Do not rewrite those manifests or observer records. Recompute into a new output directory.

The completed run under `artifacts/geometry/isolated_reconstruction/development_controlled/` is also preserved evidence. It stores both categories in one label file, so the current command refuses to assemble it again. The commands below use a new directory.

```bash
uv run python -m pose_verification.cli.reconstruct_features \
  --scope development \
  --root data/robi \
  --output-dir artifacts/geometry/isolated_reconstruction/development_new \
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
  --output-dir artifacts/geometry/isolated_reconstruction/development_new \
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
  --output-dir artifacts/geometry/isolated_reconstruction/development_new \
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

## Renderer identity and synthetic rehearsal

The run manifest, every shard or exclusion, and the cohort record which renderer produced the features. A missing, different or mixed identity is refused before any stored work is reused. `invocations/` keeps the code hashes of each command in four groups: feature-affecting, scheduling, renderer checks and downstream. A feature-affecting change blocks resume. The other changes are recorded, and the first manifest is never rewritten.

The Python renderer produces every development feature. The compiled renderer can produce features only for one synthetic tree generated from code, and every input file must equal its generated bytes. `reconstruct_features` has no option that selects it.

```bash
uv run python -m pose_verification.cli.rehearse_renderer \
  --renderer python \
  --root artifacts/geometry/renderer_rehearsal/root \
  --output-dir artifacts/geometry/renderer_rehearsal/python \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --lock artifacts/models/transfer_protocol_v3/lock_manifest.json
```

The command writes the tree if it is absent, then runs reconstruction, pooling, labels, consumption and validation. Like the commands above, it needs the local design and lock files. The public tests run the same path without them.

With `--renderer compiled`, the command also needs `--library`, `--build-record` and `--local-record`. It checks the build and host before loading the library, and each process loads the exact bytes it hashed. An exact comparison with the Python renderer on the first, lower-middle and last valid proposal of each scene must pass before any feature is written. A failed comparison is kept and blocks the run. There is no fallback to Python.

The local record comes from `pose_verification.cli.verify_renderer_build`, which cross-checks existing build evidence and describes the current host. It qualifies one binary on one machine. A passing rehearsal does not qualify a real run.

## Labels

Labels are written after reconstruction as `labels/<category>/operational.csv`, `diagnostic.csv` and `index.json`. Operational rows have a valid transform. `diagnostic_label` marks an invalid proposal whose distance is descriptive only; those rows stay in the diagnostic file and are never fitting or scoring labels.

A fitting consumer names its allowed categories and the exact keys it needs. The request is checked before file access, and only the operational files of the needed categories are opened. A missing label is an error. There is no fallback to a shared file. This interface covers the two development categories; its integration with transfer folds remains pending.

## Validation and run records

Validation requires labels, ledgers, native evidence and tensors to have one-to-one keys in canonical order. The census counts scenes by category and scene number from the listed inventory and compares them with the planned development scenes. The inventory reads the planned scene folders only, so an additional folder in the dataset is neither processed nor reported. A failed validation is recorded as `failed` and the command exits with a nonzero status.

`resources.json` separates `invocation`, the time spent by the latest command, from `recorded_run`, the work recorded across invocations. A stage reused by the latest command has a null invocation time. Repeated and incomplete pooling attempts are counted from the stored attempts. Totals that cannot be recovered are named in `unavailable_run_totals`, and `complete` is false when a view or invocation left no timing.

Each invocation writes `progress.log`, `telemetry.jsonl`, `telemetry_latest.json` and `run_status.json`. Telemetry distinguishes coordinator lifetime peaks, instantaneous samples and aggregate worker peaks. Category rates use newly processed views only.
