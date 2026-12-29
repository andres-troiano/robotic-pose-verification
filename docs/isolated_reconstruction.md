# Isolated feature reconstruction

Isolated reconstruction renders each valid admitted proposal alone and stores feature evidence without labels, placements, visibility or outcome summaries. Under the current specification, development features come from one qualified build of the compiled renderer. `pose_verification.rendering.depth.render_depth` remains the reference: it is the default import, it serves synthetic runs and parity checks, and it renders joint alignment.

The reconstruction command accepts Tube fitting and Zigzag only and rejects transfer scope before scene access. Reserved categories have a separate command, which has run only over generated fixtures; see "Reserved categories". Labels are generated in a separate keyed store. Synthetic fixtures can exercise the path and cannot qualify a real run.

The transfer gates for isolated reconstruction and bounded-memory cache are derived from finished reserved and development features, as described in [the transfer protocol](transfer_protocol.md). They remain pending because no reserved run exists. This page does not authorize outer execution.

## Command

A full uninterrupted command remains available, but development reconstruction should use bounded invocations on a 16 GB laptop. Scheduling limits do not change the canonical inventory or scientific scope.

`--max-new-views` counts only newly processed views. Verified completed views are reused and do not consume that limit. `--time-budget-seconds` is a soft limit: the run stops submitting new views after the budget, allows in-flight work to finish, and reports any overrun. `--reconstruction-only` stops after reconstruction and does not assemble an incomplete or complete cohort.

Resume requires matching scientific implementation hashes, candidate implementation and binary identity, and input/configuration identity. Runs created before the renderer identity was recorded cannot be resumed and remain unchanged. Worker count, progress frequency and scheduling limits may change between invocations. Observer reuse verifies evidence contents and provenance, not merely the presence of a JSON file.

Pooling is a separate run inside the output directory and has its own resume decision. When `preprocess_run/` does not exist, pooling starts fresh even if reconstruction was resumed. When it exists, its stored plan must equal the requested plan and its completed tasks are validated and reused. A directory without a stored plan, a changed plan, a corrupted task or a signed cache without its preprocessing run is refused and left in place. A label store left in `labels.staging/` by a killed process is also refused; "Labels" describes the recovery.

The interrupted 4-worker development attempt left 39 Tube fitting shards under `artifacts/geometry/isolated_reconstruction/development/`. Those artifacts are preserved. They cannot be resumed by the current implementation because the stored manifest lacks the new identity groups and the observer files lack provenance. Do not rewrite those manifests or observer records. Recompute into a new output directory.

The completed run under `artifacts/geometry/isolated_reconstruction/development_controlled/` is also preserved evidence. It stores both categories in one label file, so the current command refuses to assemble it again. The commands below use a new directory.

```bash
uv run python -m pose_verification.cli.reconstruct_features \
  --scope development \
  --root data/robi \
  --output-dir artifacts/geometry/isolated_reconstruction/development_compiled \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --lock artifacts/models/transfer_protocol_v4_successor/lock_manifest.json \
  --historical-cohort artifacts/geometry/development_gram_cohort \
  --historical-cache artifacts/models/development_spatial/cache \
  --library artifacts/geometry/rendering_pilot/build_guarded/triangle_depth.dylib \
  --build-record artifacts/geometry/rendering_pilot/build_guarded/compile.json \
  --local-record artifacts/models/renderer_qualification/local_qualification.json \
  --workers 1 \
  --time-budget-seconds 300 \
  --reconstruction-only
```

Repeat it with `--resume` until every listed view has a verified shard or exclusion. Then replace `--time-budget-seconds` and `--reconstruction-only` with `--resume` to assemble and validate.

`--lock` names the local copy of the lock in force, the one whose hash is in `issued_lock.json`. A replaced lock is refused.

Before any scene is read, output is created or library is loaded, the command verifies the issued lock, the build, the host and the operator attestation. A failure stops it. There is no fallback to Python, no rebuild and no way to mix renderers in one directory. `--preflight-dir` accepts only a development preflight measured under the current version. Python development runs of version 3 stay reproducible from the source revision that carries that version.

### Bounded rehearsal

`--rehearse-views N` runs the whole path on the first `N` listed views of each category, with `N` from 1 to 5. It pools, writes separate labels and compares its views with the historical outputs, which it requires and only reads. Its cohort is marked as a bounded rehearsal, cannot be resumed as a full run and is refused as historical input.

Pass `--smoke-only` for deterministic coverage of both development categories.

## Renderer identity and synthetic rehearsal

The run manifest, every shard or exclusion, and the cohort record which renderer produced the features. A missing, different or mixed identity is refused before any stored work is reused. `invocations/` keeps the code hashes of each command in four groups: feature-affecting, scheduling, renderer checks and downstream. A feature-affecting change blocks resume. The other changes are recorded, and the first manifest is never rewritten.

`rehearse_renderer` exercises either renderer on one synthetic tree generated from code, and every input file must equal its generated bytes. It refuses real data.

```bash
uv run python -m pose_verification.cli.rehearse_renderer \
  --renderer python \
  --root artifacts/geometry/renderer_rehearsal/root \
  --output-dir artifacts/geometry/renderer_rehearsal/python \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --lock artifacts/models/transfer_protocol_v4_successor/lock_manifest.json
```

The generator leaves `fixture_record.json` in the tree, naming that directory. Synthetic scope reads the record before anything else and refuses a directory without it, a copied tree, or a planned file behind a link. An inventory file or a scope name is not enough. A tree written before this record existed is refused; write a new one. The record prevents mistakes and is not a defence against deliberate forgery.

The command writes the tree if it is absent, then runs reconstruction, pooling, labels, consumption and validation. Like the commands above, it needs the local design and lock files. The public tests run the same path without them.

With `--renderer compiled`, the command also needs `--library`, `--build-record` and `--local-record`. It checks the build and host before loading the library, and each process loads the exact bytes it hashed. An exact comparison with the Python renderer on the first, lower-middle and last valid proposal of each scene must pass before any feature is written. A failed comparison is kept and blocks the run. There is no fallback to Python.

The local record comes from `pose_verification.cli.verify_renderer_build`, which cross-checks existing build evidence and describes the current host. It qualifies one binary on one machine. Development use also needs `--attested-by`, the operator's statement that this is the original machine. That statement is not a measurement. A passing rehearsal does not qualify a real run.

## Seven-category fixtures

`pose_verification.datasets.category_plan` names the categories of each scope in fold order. Code passes a plan explicitly, omitting it means development, and a partial, mixed or reordered plan cannot be built. The `synthetic_transfer` plan covers all seven categories with generated geometry. The `transfer` plan names the same categories for real data. Naming it opens nothing: each reader also needs a verified input receipt and an accepted preparation record.

This scope has no command line. Tests call the reconstruction command with a rehearsal that holds typed preparation evidence. The generated tree must be inside the temporary directory of the system. Each view loads its own CAD and camera from that tree, and a caller cannot supply a mesh, camera or symmetry. Features need no annotation, label or historical file, and the command stops after the signed cache. Its outputs record their scope and are refused by development readers.

With the compiled renderer, the comparison covers the first, lower-middle and last valid proposal of every planned reserved scene and no development scene. It must be complete and exact before the first feature is written. A resumed run checks the stored comparison and does not render it again.

```bash
uv run pytest tests/cli/test_seven_category_reconstruction.py
```

One of these tests uses the qualified native build and is skipped unless `POSE_VERIFICATION_NATIVE_LIBRARY` names it.

## Reserved categories

`pose_verification.evaluation.reserved_features` prepares the five reserved categories in this order:

1. Check the preparation evidence described in [the transfer protocol](transfer_protocol.md), without opening a dataset file.
2. Check that the files of the input receipt are unchanged and that no scene folder was added.
3. Check a finished development run and bind it to this run. The run must be complete, unbounded and validated, use the same specification, lock and renderer, and have read files with the hashes in the receipt.
4. Read the proposal lists again, check their hashes and compare the listed scenes, views, proposals and empty lists with the recorded counts.
5. Compare the two renderers on the reserved sample. A failure is final and publishes no feature.
6. Reconstruct, pool and store one signed cache of the reserved categories.

Tube fitting and Zigzag are not rendered again. `consume_fold_cache` takes the development cache beside the reserved one and presents both as one read-only cache, in plan order with full keys. Neither file is copied.

Labels are a second call, `write_reserved_labels`. It checks the same evidence again, requires a finished feature run and writes one partition per category. Transfer labels use only the certified geometry record of that evidence.

`pose_verification.cli.prepare_transfer` exposes both steps as `features` and `labels`. It needs an issued lock that covers the current code, and it has not run on real data. Neither step starts a fold, reports an outcome or marks a gate complete. `pose_verification.cli.run_transfer` does the last from the finished outputs.

```bash
uv run pytest tests/evaluation/test_reserved_features.py tests/cli/test_transfer_preparation.py
```

These tests use generated files. Those that enter transfer scope replace the trust anchors inside the test. Without that replacement the same files are refused.

## Labels

Labels are written after reconstruction as `labels/<category>/operational.csv`, `diagnostic.csv` and `index.json`. Operational rows have a valid transform. `diagnostic_label` marks an invalid proposal whose distance is descriptive only; those rows stay in the diagnostic file and are never fitting or scoring labels.

A fitting consumer names its allowed categories and the exact keys it needs. The request is checked before file access, and only the operational files of the needed categories are opened. A missing label is an error. There is no fallback to a shared file.

Seven-category labels are a separate call to `write_label_store`. It derives every symmetry from the plan and the geometry record, including the offset Eye bolt axis and the 410 and 4,100 angle Chrome screw grids. For fixtures, only the record of the generated parts is accepted. `consume_fold_cache` reads one fold in bounded batches: it names the omitted reserved category, never opens that category's labels and derives unsigned maps from the one shared signed cache. It fits no model. The outer driver, `pose_verification.evaluation.transfer_run`, uses the same joined cache and gives each fold only the labels of its training categories. Labels made from other evidence are refused.

If a process dies while writing labels, `labels.staging/` stays behind and the next command stops. To recover, confirm that no process is still writing to the run directory, move `labels.staging/` outside it and keep it for inspection, then repeat the command with `--resume`. Labels are generated again from the stored cohort. Do not rename the staging folder to `labels/`, because it may be incomplete.

## Validation and run records

Validation requires labels, ledgers, native evidence and tensors to have one-to-one keys in canonical order. The census counts scenes by category and scene number from the listed inventory and compares them with the planned development scenes. The inventory reads the planned scene folders only, so an additional folder in the dataset is neither processed nor reported here. `additional_scene_folders` in `pose_verification.datasets.extracted_inputs` is the separate check for that; it has only run on synthetic folders. A failed validation is recorded as `failed` and the command exits with a nonzero status.

`resources.json` separates `invocation`, the time spent by the latest command, from `recorded_run`, the work recorded across invocations. A stage reused by the latest command has a null invocation time. Repeated and incomplete pooling attempts are counted from the stored attempts. Totals that cannot be recovered are named in `unavailable_run_totals`, and `complete` is false when a view or invocation left no timing.

Each invocation writes `progress.log`, `telemetry.jsonl`, `telemetry_latest.json` and `run_status.json`. Telemetry distinguishes coordinator lifetime peaks, instantaneous samples and aggregate worker peaks. Category rates use newly processed views only.
