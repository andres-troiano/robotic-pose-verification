# Cross-category transfer protocol

The transfer comparison evaluates a fixed set of pose verifiers on held-out ROBI part categories. It fixes the comparison itself and does not select a winning model.

## Specification

`src/pose_verification/protocol/transfer_specification.json` records the scientific choices: categories, folds, geometry and label contracts, ledger rules, weighting, models, evaluation and uncertainty. Local paths and run metadata are kept outside it. `pose_verification.protocol.specification.validate_specification` checks the file against the installed implementation, and `bind_settings` rejects any override that contradicts it.

The current specification is version 3. The historical draft remains available as `src/pose_verification/protocol/draft_specification.json` and still fails `require_frozen`. The previous frozen specification remains available as `src/pose_verification/protocol/previous_specification.json` and is not the active procedure. Version 2 froze the four previously unresolved symmetry procedures:

- discrete axis offsets for Eye bolt, and for each candidate Gear direction, are estimated from CAD section extrema without snapping small offsets to the origin;
- the Chrome screw shaft is the longest stable cylindrical interval of interior Z sections;
- borderline Chrome screw labels are recomputed on a nested grid of factor 10;
- the Gear 12-fold sensitivity uses the coordinate axis with the smallest median rotational surface residual, while primary Gear labels remain identity.

Version 3 keeps the version 2 axis estimator and adds one guarded Chrome screw certification rule: a full-profile shaft that fails only the terminal-margin check may be certified when a distinct larger head occupies the opposite end and an interior corroborating fit reproduces the same axis and grids. The interior fit does not replace the full-profile axis.

A frozen procedure is not a certified geometry instance. `require_frozen` accepts the version 3 specification. Outer execution also requires a matching CAD geometry record bound to archive and member hashes, units, measurement parameters, axis transforms, grid sizes and the specification fingerprint. Synthetic geometry may exercise the evaluator and cannot authorize a run. The nine original preflight conditions remain in force.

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

`pose_verification.evaluation.transfer.evaluate_sealed_transfer` loads target labels only after all five folds are sealed under the same specification fingerprint. The primary metric is the weighted candidate Brier score of geometric support minus the signed spatial verifier, averaged equally over the five targets. The operational comparison is selective risk at 80% weighted view coverage. Uncertainty uses a paired scene bootstrap with fixed predictions.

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

No outer run has been performed. Version 3 does not implement the M3 runner, reserved-category reconstruction or transfer labels.
