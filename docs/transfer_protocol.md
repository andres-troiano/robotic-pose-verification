# Cross-category transfer protocol

The transfer comparison evaluates a fixed set of pose verifiers on held-out ROBI part categories. It fixes the comparison itself and does not select a winning model.

## Specification

`src/pose_verification/protocol/transfer_specification.json` records the scientific choices: categories, folds, geometry and label contracts, ledger rules, weighting, models, evaluation and uncertainty. Local paths and run metadata are kept outside it. `pose_verification.protocol.specification.validate_specification` checks the file against the installed implementation, and `bind_settings` rejects any override that contradicts it.

The current specification is version 6. The historical draft remains available as `src/pose_verification/protocol/draft_specification.json` and still fails `require_frozen`. Version 5 remains available as `src/pose_verification/protocol/corrected_specification.json` and is not the active procedure. Version 4 remains available as `src/pose_verification/protocol/preceding_specification.json` and is not the active procedure. The earlier frozen specification remains available as `src/pose_verification/protocol/previous_specification.json` and is not the active procedure. Version 3 remains available as `src/pose_verification/protocol/reference_renderer_specification.json`; it uses the Python renderer for every feature and is no longer active. Version 2 froze the four previously unresolved symmetry procedures:

- discrete axis offsets for Eye bolt, and for each candidate Gear direction, are estimated from CAD section extrema without snapping small offsets to the origin;
- the Chrome screw shaft is the longest stable cylindrical interval of interior Z sections;
- borderline Chrome screw labels are recomputed on a nested grid of factor 10;
- the Gear 12-fold sensitivity uses the coordinate axis with the smallest median rotational surface residual, while primary Gear labels remain identity.

Version 3 keeps the version 2 axis estimator and adds one guarded Chrome screw certification rule: a full-profile shaft that fails only the terminal-margin check may be certified when a distinct larger head occupies the opposite end and an interior corroborating fit reproduces the same axis and grids. The interior fit does not replace the full-profile axis.

Version 4 changes how isolated proposals are rendered and nothing else in the scientific comparison:

- isolated features come from one qualified build of the compiled renderer, on the machine where it was compared with the Python reference over all development proposals;
- joint alignment, parity checks and reference comparisons stay on the Python renderer;
- one bounded comparison of both renderers on reserved proposals is allowed, as described below;
- structural checks measured under version 3 can be reused when their dependencies are verified.

Version 5 makes one post-freeze correction to version 4 (fingerprint `78350a631e563975161ea58f63d9368d913cb99545cec65e50dbd01c8ebac06d`). The version 4 input step required every extracted reserved file to be older than the original run manifest, but the manifest was written before those files were extracted. The resulting verification found all 14,750 files equal to their archives or recorded identities, issued no receipt and refused all 10,535 reserved files on their timestamps. No outer-fold result existed. Version 5 changes only the version and `execution.structural_evidence.before_use`: development and calibration files stay strictly older than the original manifest, and only the five reserved categories of the reviewed historical run use its reviewed first-read limit `1798500492820703775` ns, strictly on modification and change times. The version 4 records, original outputs and failed verification are preserved.

Version 6 makes one post-freeze implementation correction to version 5 (fingerprint `93dc58cbcf954f3c8182e88ca9f375dc29afbfda64c6eca0f31cd318dfbb0cf5`). The pooling planner fixed the initial plan at 128 tasks with a 512-key per-task bound, which cannot cover the 250,889 valid reserved keys; the reserved pooling attempt stopped before creating a plan or signed cache. No outer-fold result existed. Version 6 changes only the version: the deterministic planner now scales the whole-view task count to the workload while preserving the 512-key bound and the numerical implementation. All scientific settings and version 5 records, outputs and failed attempt are preserved.

`pose_verification.protocol.renderer_amendment.require_amendment_scope` derives the difference from version 5 and refuses any other change.

### Issued lock

`pose_verification.cli.freeze_protocol` stages a lock, a geometry record rebound to the new version and a structural evidence record in a new directory. Its `issue` command derives all three again and then writes `src/pose_verification/protocol/issued_lock.json` once. That file holds the hash of the lock, so it is the one package file the lock cannot list. A version without it is only staged and cannot process development data. The lock, the design and the measured records are not published.

`replace` exchanges the issued lock for a reviewed one under the same specification, for example after a code change. `issue` never overwrites a record.

```bash
uv run python -m pose_verification.cli.freeze_protocol replace \
  --staged-dir STAGED --predecessor-dir ISSUED \
  --expected-predecessor SHA256 --expected-successor SHA256 \
  --history-dir HISTORY --reason TEXT \
  --design DESIGN \
  --preflight-dir DIR --preflight-run-manifest FILE \
  --original-geometry FILE --original-lock FILE \
  --library FILE --build-record FILE --local-record FILE
```

The command requires all of the following before it writes anything:

- both given hashes, the issued record and the two directories form one chain;
- the two locks differ in their sources only, so the specification, design, dependencies and geometry stay the same;
- the staged files equal the ones derived again from the current tree and the original evidence;
- every reused structural check is still supported, and the attested build and host still match.

It then copies the old record and a list of the changed sources to the history directory, which must be outside the package, and checks the chain again. The new record takes effect in one atomic rename. An interrupted command leaves either the old or the new lock in force and can be repeated with the same arguments. Two issuers cannot run at once. The command never restores an old record.

A replacement gives the code a new identity. Receipts, features, gates and runs bound to the old lock are refused, and no gate counts as passed.

Issuing a version does not qualify a machine and does not permit a run. The compiled renderer also needs a local qualification record with an operator attestation, and transfer has the separate requirements listed under "Launch requirements".

A frozen procedure is not a certified geometry instance. `require_frozen` accepts the version 6 specification only. Outer execution also requires a matching CAD geometry record bound to archive and member hashes, units, measurement parameters, axis transforms, grid sizes and the specification fingerprint. Synthetic geometry may exercise the evaluator and cannot authorize a run. The nine original preflight conditions remain in force.

The scientific comparison still uses deterministic single-thread CPU float32. Attempts to override the locked device fail.

## Fold plan

Validate the specification and print the five-fold plan without reading any data:

```bash
uv run python -m pose_verification.cli.plan_transfer \
  --specification src/pose_verification/protocol/transfer_specification.json
```

The output contains the five folds and a SHA-256 fingerprint of the canonical specification. Pass `--output PATH` to write the plan to a new file. `--override SETTING=JSON` is accepted only when the value equals the locked setting.

Each fold holds out one of Chrome screw, DIN connector, D-Sub connector, Eye bolt and Gear, and trains from scratch on the other six categories, including Tube fitting and Zigzag. Training sets overlap across folds. An earlier audit examined file coverage, transforms and the proximity of candidate origins to annotations in every category. A later CAD-only preflight measured Eye bolt, Chrome screw and Gear meshes from the pinned archive. Reserved images, annotations, proposals and labels were not opened.

## Execution and evaluation

`pose_verification.protocol.folds.training_set` requests labels only for a fold's training categories. `pose_verification.models.fold_fitting` applies the existing baseline and spatial model code to those inputs. `pose_verification.protocol.sealing` stores label-free predictions, winners and decisions and verifies completion markers on restart.

`pose_verification.evaluation.transfer_run` runs the five folds in plan order, one paired fit at a time, and stops at sealed predictions. It computes no outcome.

| Unit | Content |
|---|---|
| `inputs/<target>` | Keys, order, weights and label file hashes used by the fold |
| `baselines/<target>` | Predictions of the constant, support and agreement comparators |
| `seed/<target>/<seed>` | Signed and unsigned checkpoints and predictions for one of the seeds 17, 29 and 43 |
| `fold/<target>` | Mean probabilities, ranking scores and decisions |

Each unit has its own folder and a completion marker, written last. The complete plan has 30 units with 15 paired fits, that is 30 networks. A fold can open the labels of its six training categories only. Its target labels are refused before any path is built. Support ranks proposals by its raw value, and its isotonic probability is used only for the probability threshold.

`SEALED.json` is written after every unit of all five folds has been checked again and the decisions derived again from the stored predictions. Evaluation refuses a run without it, a run with four folds and a run that changed after sealing.

A resumed run derives the gates again, checks every finished unit and continues at the first missing one. An unfinished folder is moved to `incomplete/` and only that unit is computed again. A damaged or foreign unit, changed labels or another code, environment or evidence identity stops the run, and nothing is overwritten. `run_status.json` separates `running`, `partial`, `interrupted`, `failed` and `complete`. A process that was killed outright leaves `running`.

`pose_verification.evaluation.transfer.evaluate_sealed_transfer` loads target labels only after all five folds are sealed under the same specification fingerprint. The primary metric is the weighted candidate Brier score of geometric support minus the signed spatial verifier, averaged equally over the five targets. The operational comparison is selective risk at 80% weighted view coverage. Uncertainty uses a paired scene bootstrap with fixed predictions.

Reserved integrity checks cover keys, shapes, finiteness, ranges and hashes. The only addition is an exact comparison of the two renderers on the first, lower-middle and last valid proposal of each planned scene, in inventory order. Agreement on this sample does not certify every reserved proposal.

## Structural preflight

A local structural check can validate source identities, listed inventories, frame alignment, shared-arrangement evidence and visibility encoding without reconstructing scenes, scoring proposals or reading outcome tables. It never starts the outer runner and never grants training permission. Outputs are refused if the destination already exists.

Development rehearsal on Tube fitting and Zigzag:

```bash
uv run python -m pose_verification.cli.preflight_transfer \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --geometry-record artifacts/geometry/headed_screw_certification/geometry_certification.json \
  --cad-identities artifacts/geometry/reserved_cad/transfer_cad_identity.json \
  --root data/robi \
  --scope development \
  --evidence measured \
  --ledger-dir artifacts/geometry/development_gram_cohort \
  --output-dir artifacts/geometry/development_preflight_checked
```

Reserved scene archives can be acquired from the official ROBI links, then checked with the same command and `--scope transfer`:

```bash
uv run python -m pose_verification.cli.acquire_scenes --root data/robi

uv run python -m pose_verification.cli.preflight_transfer \
  --specification src/pose_verification/protocol/transfer_specification.json \
  --geometry-record artifacts/geometry/headed_screw_certification/geometry_certification.json \
  --cad-identities artifacts/geometry/reserved_cad/transfer_cad_identity.json \
  --root data/robi \
  --scope transfer \
  --evidence measured \
  --output-dir artifacts/geometry/transfer_preflight
```

The reserved check reads lists, ordinary depth, camera metadata, visibility records, annotations and PPF proposals. It compares grouping signatures across all 63 scenes, including the development categories. It does not train, label, score or reconstruct. Camera sequences, scene numbers and file hashes alone are not treated as shared physical arrangements.

Scene archives use `DIN_connector` and `DSub_connector`. The official Ensenso PPF members use `DIN_Connector` for DIN connector and `DSub_connector` for D-Sub connector. Local prediction paths keep the scene-folder names so inventory checks can find the extracted files.

Synthetic fixtures may exercise the transfer command with `--evidence synthetic`. Development or synthetic evidence cannot be claimed as a real transfer check.

## Reuse of structural evidence

The seven structural checks measured under version 3 are not repeated only because the version changed. `pose_verification.protocol.structural_evidence` decides each one separately from the stored records, without opening a scene or rendering. It compares the code, settings and acceptance condition of the check, recomputes the original gate from its evidence and requires full scene coverage. The original records are never edited. The result is a separate record bound to version 6.

| Check | After verification |
|---|---|
| Axis measurement, screw sampling | Reusable |
| Source identity, inventory, frame alignment, shared arrangements, visibility | Reusable after the current files are compared with the original archives |

The original run hashed its archives, not each extracted file. The input verification below therefore compares every file with its archive member before use, and the launch check applies the time limits described there. A failed or unknown dependency leaves that check unverified. Digests of the original records were computed after the measurement and are labelled that way.

### Input verification

`pose_verification.cli.verify_transfer_inputs` compares the extracted files of all seven categories with their archives and looks for scene folders outside the plan. It checks the lock, the structural evidence and the geometry record before it touches the dataset. It needs no receipt, renderer comparison or passed gate.

The required views come from the archived lists. Each archive is hashed and read once, block by block. Missing, repeated or ambiguous members, missing or unplanned scenes, links and unlisted view files all prevent a receipt. Annotation bytes are compared, but no pose, label or score is computed.

The report separates two outcomes that both prevent a receipt:

| Status | Meaning |
|---|---|
| `content_mismatch` | A file, archive or scene differs from the original or from the plan |
| `timestamp_uncertain` | All bytes match, but a file is not strictly older than its time limit, compared in nanoseconds |

For the second, the report names the affected structural checks and the further evidence needed. Do not edit timestamps. Equal bytes and older timestamps fit the original run, but they cannot prove that no file changed and was restored in between.

#### Time limits

| Files | Must be strictly older than | Times compared |
|---|---|---|
| Development categories and calibration | the original run manifest | modification |
| Five reserved categories | the limit of the original run's first read | modification and change |

The second limit is the version 5 correction made after the version 4 freeze. A first verification found equal contents and refused every reserved file on its timestamp alone, before any outer fit or result existed. The manifest is a commitment written before the reserved files were extracted, so they could never be older than it. The question for reuse is whether they changed after the original run first read them.

`pose_verification.protocol.original_run_timing` derives the limit from stored records of that run:

- The run started a timer, created its output directory, read the extracted files, wrote `frame_alignment.json`, stopped the timer and then stored the duration in `resources.json`.
- The limit is the time of `frame_alignment.json` minus the whole duration, rounded up. The duration also covers later work, so the limit precedes the start of the timer.
- The timer stops while the machine sleeps, which could make the limit too late. The output directory was created before the first read, and its creation time is later than the limit. This supports the limit without the timer.

The hashes and times are fixed in the locked code, and no command accepts a limit as an argument. Each command compares the stored records with them, so an altered record or a later copy of the witness stops it. The creation time of the directory was reviewed once and is not read again. Evidence of any other run keeps the manifest limit for every file.

The limit assumes that the system clock was not set back between extraction and the run. The receipt names both limits and still counts the files that are not older than the manifest.

A successful check writes one `input_receipt.json` into a new private directory. It binds the specification, lock, structural evidence, archives, files, inventory and verification code, and it permits no model execution. Its own hash detects damage or careless edits. A deliberate, consistent forgery is detectable only by repeating the comparison.

Later commands do not hash the archives again. They compare file metadata and scene folders once per command, and hash each view when it is used, also after a resume.

## Launch requirements

`pose_verification.protocol.launch.require_transfer_launch` stops unless all of these are present and bound to the issued version:

- a structural evidence record that the original evidence still supports; an unchanged version 3 pass flag is refused;
- the comparison of current inputs with the original archives;
- a separate check for scene folders outside the nine planned scenes;
- passed `isolated_reconstruction` and `bounded_memory_cache` gates that equal the ones derived again from the prepared outputs;
- the exact renderer comparison on the reserved sample, with the current comparison code;
- no package file added after the lock.

`pose_verification.cli.check_transfer_launch` reports prerequisites only: the lock, unlisted files and structural evidence. It takes no input receipt, renderer comparison or prepared output, so it lists those requirements and both gates as open even when they exist, and it always ends with a nonzero status. Its output can show a broken prerequisite but cannot authorize a fold.

To inspect the actual gates before training, use `pose_verification.cli.run_transfer gates`, which derives them from the finished outputs and writes them for review. No outer run has been performed on real data.

### Gate records

`pose_verification.evaluation.preparation_gates` derives both gates from finished outputs. It accepts no success flag, opens no label and needs no trained model.

- `isolated_reconstruction` requires complete development and reserved ledgers, listed counts equal to the specification, and a passed renderer comparison whose sample comes from the reserved ledger.
- `bounded_memory_cache` requires the two signed stores to form one read-only cache in plan order. It reads that cache for all five folds in batches of the training size and derives unsigned maps on demand.

The listed counts come from the proposal lists, which are read again with their hashes checked. Every admitted view must hold exactly its listed proposals, with the same indices, validity and reasons. A view may be absent only if its own camera pose fails the camera rule. A missing proposal or empty view therefore stops the gate in every category, including those with excluded cameras. This check does not render, so it cannot detect a visible proposal whose stored maps were consistently changed to off-image.

Any problem raises an error, so a failed gate is never written. The records bind the specification, lock, inputs, geometry, preparation, parity and both feature stores. The cache gate shows that reads are bounded. It is not a measurement of peak memory at full scale.

`pose_verification.cli.run_transfer` has two commands. `gates` writes the records for review, and `run` derives them again and requires the stored ones to be equal.

### Permission to prepare features

Preparing features is a narrower permission than launching a fold. The two gates and the reserved renderer comparison are products of preparation, so `pose_verification.protocol.preparation` lists them as pending instead of requiring them. It requires:

- code verified against the issued lock, with no added file;
- the attested build of the compiled renderer;
- a structural evidence record that the original evidence supports, and the certified geometry record bound to it;
- an input receipt that covers every planned file and has no extra scene folder.

A plain flag is not accepted as evidence. The verification, preparation and run commands refuse to start when the source tree differs from the issued lock. The earlier verification under version 4 failed without a receipt; versions 5 and 6 each passed one authorized verification on the real files and issued a receipt. The preparation and run commands have run only on generated fixtures:

```bash
uv run pytest tests/evaluation/test_preparation_gates.py tests/evaluation/test_source_inventory.py \
  tests/evaluation/test_transfer_run.py tests/cli/test_run_transfer.py tests/cli/test_lock_replacement.py
```

One of these tests completes all 30 network fits with the frozen settings on small generated inputs. Most orchestration tests use an untrained stand-in for the network pair and say so.
