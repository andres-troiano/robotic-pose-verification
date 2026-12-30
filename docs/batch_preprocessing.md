# Batch preprocessing of signed tensors

`pose_verification.preprocessing` converts verified native evidence maps into signed 64 × 64 float32 tensors in resumable batches. It calls the same `pooled_signed_tensor` function as the development cache and stores only signed tensors. Unsigned inputs are still derived downstream with `unsigned_from_signed`. This is an engineering path for development inputs. The cross-category transfer specification is frozen as a procedure, and outer execution still requires certified geometry and the remaining preflight gates.

## Data flow

```text
development cohort
  -> label-free evidence bundle (eligible maps, keys, shapes, checksums, view ledger)
  -> deterministic whole-view plan
  -> worker attempts, one private directory each
  -> single coordinator validates and accepts one result per task
  -> immutable manifest
  -> lazy reader in original key order, or a streamed single-file cache
```

The bundle contains eligible evidence crops, candidate keys, shapes, checksums and the preprocessing contract. Its ledger accounts for every admitted view. Empty views and invalid proposals appear only in that ledger. Labels, outcome tables and raw archives are excluded, and only development categories are accepted.

## Planning

`prepare --views-per-scene N` selects N views per category and scene at evenly spaced proposal-count ranks, and always includes empty views and views with ineligible proposals. `--all-views` selects the whole cohort.

- `equal_views` splits the cohort-ordered views into contiguous groups whose sizes differ by at most one.
- `balanced_proposals` assigns views from largest to smallest eligible count to the least-loaded task. Ties go to the earlier view, then to the task with fewer views, then to the lower task index.

Each task identifier hashes the bundle, its views and keys, the implementation and the preprocessing contract. Run and attempt identifiers are separate and do not affect content.

The cohort pooler starts from its preferred 128-task plan when that whole-view allocation fits the 512-key per-task limit. Larger cohorts deterministically scale the task count using the actual view loads; a single view exceeding 512 keys is refused rather than split.

## Execution and failure semantics

One worker function serves in-process, local subprocess and remote execution. It streams one tensor at a time into a single array file per batch, writes an index, validates the partition and only then writes a completion marker.

- Every attempt writes to a new directory. Workers never share a writable file.
- An attempt without a completion marker is ignored on resume.
- A completed attempt is validated for file hashes, key order, source identity, shape, dtype, finite values and plausible ranges. A corrupted completed attempt stops the run.
- Identical duplicate attempts are reconciled to one accepted result. Conflicting duplicates stop the run.
- An accepted result is never replaced. A changed plan, input, implementation or preprocessing contract is rejected as stale.
- The manifest is published once, after the accepted partitions cover exactly the expected keys and views.

A task may execute more than once. The manifest accepts exactly one result per key. Local failures stop dispatch, and `--resume` continues from validated durable artifacts.

The process dispatcher keeps at most one in-flight task per worker. After a worker fails, already submitted peers may finish, and tasks that were never submitted stay unscheduled. The run log field `dispatched` lists the pending task identifiers handed to the dispatcher at the start of that attempt. It is not a list of tasks that actually started. Receipts record successful returns before a failure.

`PartitionedTensors` is a read-only mapping in the original key order that loads one tensor per access. `assemble` streams the same tensors into the single-file signed cache layout. The existing `load_signed_spatial_cache` reader accepts that layout when the bundle covers the full cohort.

## Local results

The pilot used 2,347 eligible keys from 112 development views across all 18 scenes of Tube fitting and Zigzag, split into 24 tasks. It ran on an Apple M4 with 16 GB of memory, Python 3.12.12 and NumPy 2.5.5, with one math thread per worker. The current dispatcher was used. Each arm ran three times into fresh directories after the bundle already existed. Values are medians with ranges. Representative first runs are listed separately.

| Plan | Workers | Total time (s) | Keys/s | Sum of worker peaks | Tail (s) |
|---|---:|---:|---:|---:|---:|
| Balanced proposals | 1 | 72.0 (68.7–72.2) | 33 | 0.16 GB | 0 |
| Balanced proposals | 4 | 20.0 (19.5–20.6) | 118 | 0.62 GB | 0.6 |
| Equal views | 4 | 20.7 (20.3–21.0) | 114 | 0.60 GB | 2.7 |

| Representative run | Total time (s) | Bytes written |
|---|---:|---:|
| Balanced proposals, 1 worker, first repeat | 68.7 | 154,448,948 |
| Balanced proposals, 4 workers, first repeat | 20.0 | 154,448,948 |
| Equal views, 4 workers, first repeat | 21.0 | 154,448,957 |

Total time covers setup, worker execution and final validation. Setup took about 0.02 s and final validation about 0.16 s. Reference comparison took 0.35–0.48 s per run and is excluded from the table. Optional assembly of one balanced four-worker run took 0.31 s. Worker memory above is the sum of per-process peaks. One sampled balanced four-worker run reached 0.69 GB of simultaneous RSS for the coordinator and its workers. Tail is the time between the first and last worker finishing.

Four workers were 3.6 times faster than one, a parallel efficiency of 90%. Equal-view tasks ranged from 8 to 207 keys and balanced tasks from 96 to 100. Balancing shortened the median run by about 0.7 s.

Every run matched the frozen reference cache exactly for all 2,347 keys, in original order. Payload bytes were identical at 153,816,064. The 9-byte size difference is in the partition indexes, not in the tensors.

A later cold workflow rebuilt the same 112-view bundle, planned, ran four balanced workers and compared with the reference. Preparation took 9.3 s, planning 0.1 s, the run 19.9 s and comparison 0.5 s, for 29.7 s from start to verified output. That single observation includes process start-up.

One four-worker balanced pass then covered all 1,387 admitted development views. The ledger kept the two empty Zigzag views and the two invalid placeholders. The run wrote 27,580 tensors in 128 tasks of 213–218 keys, took 234.4 s including 0.25 s setup and 2.2 s validation, and matched the frozen cache exactly. Comparison through the partitioned reader took 3.1 s and did not write a second full cache. Bundle preparation for that pass took 98.3 s. Simultaneous RSS during the run peaked at 1.19 GB. The sum of worker peaks was 1.09 GB.

Four local workers with balanced batches remain the preferred local configuration.

## Reproduce

```bash
uv run python -m pose_verification.cli.preprocess_tensors prepare \
  --cohort-dir artifacts/geometry/development_gram_cohort --source-root . \
  --camera-policy gram --bundle-dir artifacts/preprocessing/pilot/bundle --views-per-scene 6

uv run python -m pose_verification.cli.preprocess_tensors plan \
  --bundle-dir artifacts/preprocessing/pilot/bundle --strategy balanced_proposals \
  --tasks 24 --output artifacts/preprocessing/pilot/balanced.json

uv run python -m pose_verification.cli.preprocess_tensors run \
  --bundle-dir artifacts/preprocessing/pilot/bundle \
  --plan artifacts/preprocessing/pilot/balanced.json \
  --run-dir artifacts/preprocessing/pilot/run --workers 4

uv run python -m pose_verification.cli.preprocess_tensors compare \
  --run-dir artifacts/preprocessing/pilot/run \
  --reference-dir artifacts/models/development_spatial/cache
```

Use `--strategy equal_views` for the other plan and `--workers 0` for in-process execution. `--interrupt-task N` injects a partial failure, and `--resume` continues an existing run. `assemble --run-dir RUN --cache-dir OUT` writes the single-file layout. `--all-views` prepares the full development cohort.

## Optional remote execution

`modal-dry-run` estimates a remote run without network access. The Modal adapter is otherwise inactive. The Modal client is not a project dependency; an operator supplies it for one command with `uv run --with modal==1.7.1`.

The adapter runs the same worker as a Modal Function on a CPU-only Debian slim image with hash-pinned NumPy and Pillow and an explicit list of source modules. A version 2 Volume stores the staged bundle and attempt outputs. The scheduler carries only task descriptors and receipts. Each container reloads the Volume before reading and commits before returning. The local coordinator exports attempts and validates them.

Remote settings are limited to four containers, one active input per container, no warm pool, a 300 s task timeout and at most two application retries. Integrity failures are not retried. Modal can still restart work outside that limit after preemption, container crashes and internal platform failures. Unique attempt directories make those restarts safe.

A bounded CPU pilot used the original 2,347-key balanced plan. Staging uploaded 221 allowlisted files, 3,622,074 bytes, to a private version 2 Volume. A one-task Linux compatibility check on 98 keys matched the local reference run exactly. Fresh one-container and four-container arms each wrote 154,448,948 bytes and matched the frozen cache exactly for all 2,347 keys, in original order. Both arms produced content fingerprint `a3c7428db15dba566382c77ea43f85ce22b00611695ee77efb422ced8e12fb2b`. Receipt overlap was 1 and 4. Worker peak RSS stayed near 0.16 GiB. No attempt was incomplete or duplicated. Each ephemeral app stopped after its step.

| Step | Wall time (s) | Notes |
|---|---:|---|
| Staging and Volume verification | 274 | First upload of the reviewed bundle |
| Compatibility, task 0 | 241 | Includes Volume verification and image setup |
| Balanced plan, one container | 537 | Coordinator execution 327 s; comparison 0.45 s |
| Balanced plan, four containers | 359 | Coordinator execution 151 s; comparison 0.42 s |

Wall times include repeated verification of the staged Volume. The one-container receipt span was 221 s. The four-container receipt span was 62 s. Environment billing later reported `$0.0125` of metered usage and `$0` billed. Those figures can lag the resource report and are not a substitute for the Usage & Billing page.

### Operator sequence

Use the original 2,347-key pilot only. Keep every remote name distinct. Time staging, the compatibility check, each arm and export separately. Do not run this sequence until a Workspace budget is set.

```bash
BUNDLE=artifacts/preprocessing/development_pilot/bundle
PLAN=artifacts/preprocessing/development_pilot/plans/balanced_proposals.json
LOCAL=artifacts/preprocessing/development_pilot/runs/balanced_proposals_w4_r0
REF=artifacts/models/development_spatial/cache
VOL=pose-verify-preproc-pilot
AUTH=${VOL}:25f1d586ea11
OUT=artifacts/preprocessing/remote_pilot

uv run python -m pose_verification.cli.preprocess_tensors modal-dry-run \
  --bundle-dir "$BUNDLE" --plan "$PLAN" --containers 4 --seconds-per-key 0.06

# Stop here until the Modal Usage & Billing budget is in place and the dry-run
# estimate has been reviewed. Estimates are not billing.

uv run --with modal==1.7.1 python -m pose_verification.cli.preprocess_tensors modal-stage \
  --bundle-dir "$BUNDLE" --volume "$VOL" --authorize-remote "$AUTH"

uv run --with modal==1.7.1 python -m pose_verification.cli.preprocess_tensors modal-compatibility \
  --bundle-dir "$BUNDLE" --volume "$VOL" --authorize-remote "$AUTH" \
  --plan "$PLAN" --run-dir "$OUT/compat" --remote-run compat-linux-a \
  --reference-run "$LOCAL" --task 0
# Stop if this command exits nonzero or reports exact=false.

uv run --with modal==1.7.1 python -m pose_verification.cli.preprocess_tensors modal-run \
  --bundle-dir "$BUNDLE" --volume "$VOL" --authorize-remote "$AUTH" \
  --plan "$PLAN" --run-dir "$OUT/arm-one" --remote-run arm-one-a \
  --compatibility "$OUT/compat/compatibility.json" --containers 1

uv run python -m pose_verification.cli.preprocess_tensors compare \
  --run-dir "$OUT/arm-one" --reference-dir "$REF"

uv run --with modal==1.7.1 python -m pose_verification.cli.preprocess_tensors modal-run \
  --bundle-dir "$BUNDLE" --volume "$VOL" --authorize-remote "$AUTH" \
  --plan "$PLAN" --run-dir "$OUT/arm-four" --remote-run arm-four-a \
  --compatibility "$OUT/compat/compatibility.json" --containers 4

uv run python -m pose_verification.cli.preprocess_tensors compare \
  --run-dir "$OUT/arm-four" --reference-dir "$REF"
```

`--authorize-remote` must be `VOLUME:` plus the first 12 characters of the bundle fingerprint. `--volume` is the Volume name. `--remote-run` is the Volume prefix under `runs/`. `--run-dir` is the local export directory. `--reference-run` is a completed local run of the same plan. `--compatibility` is the receipt written to the compatibility `--run-dir`. Pass `--environment` on every remote command when the Volume is not in the default environment. The recorded pilot used `--environment main`. Compatibility uses one container. Each full arm needs a fresh `--run-dir` and `--remote-run`; neither may reuse the compatibility directory or the other arm. After both comparisons, record observed worker overlap from each run log, record billing separately, and delete the private Volume with `modal volume delete` when cleanup is authorized.

## Limitations

- The three-repeat timings reuse an existing bundle, so they exclude preparation.
- Input files were likely in the operating system cache after the first rerun.
- Bundle preparation holds the selected crops in memory.
- The lazy reader opens a file for each tensor access.
- Remote wall times include repeated verification of the staged Volume.
- Worker receipts record `hostname:pid`. Every container in the recorded pilot reported `modal:2`, so overlap comes from receipt timestamps and live container lists.
- Billing summaries can lag completed apps.
