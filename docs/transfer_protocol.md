# Cross-category transfer protocol

The transfer comparison evaluates a fixed set of pose verifiers on held-out ROBI part categories. It fixes the comparison itself and does not select a winning model.

## Specification

`src/pose_verification/protocol/transfer_specification.json` records the scientific choices: categories, folds, geometry and label contracts, ledger rules, weighting, models, evaluation and uncertainty. Local paths and run metadata are kept outside it. `pose_verification.protocol.specification.validate_specification` checks the file against the installed implementation, and `bind_settings` rejects any override that contradicts it.

The current specification is a draft. Four symmetry procedures remain unresolved:

- the rule for replacing the origin with a measured axis offset for discrete symmetries;
- the shaft-section selection and axis estimator for Chrome screw;
- the refinement factor for borderline Chrome screw labels;
- the axis line for the separate 12-fold Gear sensitivity.

`require_frozen` refuses to proceed while these remain open. The specification also lists preflight conditions, such as recording CAD identities and measuring axis lines, that must be met before an outer run.

## Fold plan

Validate the specification and print the fold plan without reading any data:

```bash
uv run python -m pose_verification.cli.plan_transfer \
  --specification src/pose_verification/protocol/transfer_specification.json
```

The output contains the five folds and a SHA-256 fingerprint of the canonical specification. Pass `--output PATH` to write the plan to a new file. `--override SETTING=JSON` is accepted only when the value equals the locked setting.

Each fold holds out one of Chrome screw, DIN connector, D-Sub connector, Eye bolt and Gear, and trains from scratch on the other six categories, including Tube fitting and Zigzag. Training sets overlap across folds. An earlier audit examined file coverage, transforms and the proximity of candidate origins to annotations in every category.

## Execution and evaluation

`pose_verification.protocol.folds.training_set` requests labels only for a fold's training categories. `pose_verification.models.fold_fitting` applies the existing baseline and spatial model code to those inputs. `pose_verification.protocol.sealing` stores label-free predictions, winners and decisions and verifies completion markers on restart.

`pose_verification.evaluation.transfer.evaluate_sealed_transfer` loads target labels only after all five folds are sealed under the same specification fingerprint. The primary metric is the weighted candidate Brier score of geometric support minus the signed spatial verifier, averaged equally over the five targets. The operational comparison is selective risk at 80% weighted view coverage. Uncertainty uses a paired scene bootstrap with fixed predictions.

No outer run has been performed.
