# Batch preprocessing of signed tensors

`pose_verification.preprocessing` converts verified native evidence maps into signed 64 × 64 float32 tensors in resumable batches. It calls the same `pooled_signed_tensor` function as the development cache and stores only signed tensors. Unsigned inputs are still derived downstream with `unsigned_from_signed`. This is an engineering path for development inputs. The cross-category transfer specification remains a draft, and `require_frozen` still blocks transfer execution.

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

## Execution and failure semantics

One worker function serves in-process, local subprocess and remote execution. It streams one tensor at a time into a single array file per batch, writes an index, validates the partition and only then writes a completion marker.

- Every attempt writes to a new directory. Workers never share a writable file.
- An attempt without a completion marker is ignored on resume.
- A completed attempt is validated for file hashes, key order, source identity, shape, dtype, finite values and plausible ranges. A corrupted completed attempt stops the run.
- Identical duplicate attempts are reconciled to one accepted result. Conflicting duplicates stop the run.
- An accepted result is never replaced. A changed plan, input, implementation or preprocessing contract is rejected as stale.
- The manifest is published once, after the accepted partitions cover exactly the expected keys and views.

A task may execute more than once. The manifest accepts exactly one result per key. Local failures stop dispatch, and `--resume` continues from validated durable artifacts.

`PartitionedTensors` is a read-only mapping in the original key order that loads one tensor per access. `assemble` streams the same tensors into the single-file signed cache layout. The existing `load_signed_spatial_cache` reader accepts that layout when the bundle covers the full cohort.

## Local results

The pilot used 2,347 eligible keys from 112 development views across all 18 scenes of Tube fitting and Zigzag, split into 24 tasks. It ran on an Apple M4 with 16 GB of memory, Python 3.12.12 and NumPy 2.5.5, with one math thread per worker. Each arm ran three times into fresh directories. Values are medians with ranges.

| Plan | Workers | Total time (s) | Keys/s | Worker peak memory | Tail (s) |
|---|---:|---:|---:|---:|---:|
| Balanced proposals | 1 | 70.6 (66.0–72.6) | 33 | 0.15 GB | 0 |
| Balanced proposals | 4 | 19.9 (19.8–20.2) | 118 | 0.62 GB | 0.9 |
| Equal views | 4 | 20.9 (20.4–21.1) | 112 | 0.60 GB | 2.5 |

Total time covers setup, worker execution and final validation. Bundle preparation took 8.5 s once and produced 3.6 MB. Each run wrote 154 MB. Setup took about 0.02 s and final validation about 0.16 s. Worker memory is the sum of per-process peaks. Tail is the time between the first and last worker finishing.

Four workers were 3.5 times faster than one, a parallel efficiency of 89%. Equal-view tasks ranged from 8 to 207 keys and balanced tasks from 96 to 100. Measured task times followed key counts closely. Balancing shortened the run by about 1 s, or 5%, because the dynamic worker queue absorbed most of the imbalance.

Every run matched the frozen reference cache exactly for all 2,347 keys.

A deliberate interruption after 48 of 96 tensors in one task left 12 completed tasks. Resuming reused those 12, recomputed the interrupted task and ran the remaining 11. The extra work was the 48 discarded tensors. A lost acknowledgment after a completed task was recovered without recomputation. Both recoveries produced the same content as the clean runs.

Four local workers with balanced batches are the preferred local configuration.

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

Use `--strategy equal_views` for the other plan and `--workers 0` for in-process execution. `--interrupt-task N` injects a partial failure, and `--resume` continues an existing run. `assemble --run-dir RUN --cache-dir OUT` writes the single-file layout.

## Optional remote execution

`modal-dry-run` estimates a remote run without network access. The Modal adapter is otherwise inactive. The Modal client is not a project dependency; an operator supplies it for one command with `uv run --with modal==1.7.1`.

The adapter runs the same worker as a Modal Function on a CPU-only Debian slim image with hash-pinned NumPy and Pillow and an explicit list of source modules. A version 2 Volume stores the staged bundle and attempt outputs. The scheduler carries only task descriptors and receipts. Each container reloads the Volume before reading and commits before returning. The local coordinator exports attempts and validates them.

Remote settings are limited to four containers, one task per container, no warm pool, a 300 s task timeout and at most two application retries. Integrity failures are not retried. Modal can still restart work outside that limit after preemption, container crashes and internal platform failures. Unique attempt directories make those restarts safe.

Remote execution has not been performed. The adapter has only been checked offline against a stand-in client.

### Operator checklist

1. Set a Workspace budget on the Modal Usage & Billing page before any remote action. This is the independent spending guard.
2. Review `modal-dry-run` output and current prices. Estimates are not billing.
3. Confirm that the bundle holds only development evidence and that uploading derived ROBI material is acceptable.
4. Authorize each action explicitly with `--authorize-remote VOLUME:PREFIX`, where `PREFIX` is the first 12 characters of the bundle fingerprint.
5. Stage the bundle with `modal-stage`.
6. Run `modal-compatibility` against a local run of the same plan. It requires exact agreement on one container. Stop on any mismatch.
7. Run `modal-run` with one container, then with four, one after the other and under separate run names.
8. Compare each exported run with the reference and record observed billing separately.
9. Delete the Volume with `modal volume delete VOLUME` after the exported results are verified.

## Limitations

- The pilot covers about 8.5% of the development keys on one machine.
- The three-repeat benchmark arms were measured before dispatch was limited to one queued task per worker. A later four-worker run with the current dispatch took 20.1 s.
- Input files were likely in the operating system cache after the first run.
- Bundle preparation holds the selected crops in memory.
- The lazy reader opens a file for each tensor access.
- Cross-platform equality on Linux is unverified.
