# Reliable 6D perception for robotic bin picking

When a new industrial part enters production and its CAD model is available, the operational question is whether a verifier can send fewer incorrect poses to a planner while still providing a pose on a comparable fraction of camera views.

## What a pose verifier receives and returns

A perception module may propose one 6D pose, or several candidate poses, for an observed part. A pose verifier receives a proposed rigid transformation together with the inputs available at inference: the CAD geometry, ordinary single-view depth, camera intrinsics and the camera pose. It returns a reliability assessment of that proposal. A later decision rule can then hand off one pose for a camera view, or abstain.

The intended first interface is one pose per view, or none. Checking a shortlist of candidates is a different objective. Abstention may require a fresh observation. These data do not support claims about cycle time, physical picks, monetary savings or collision reduction.

## Geometric validity and grasp success

A geometrically valid prediction agrees with a reference placement under a defined tolerance. That agreement is not grasp success. It does not establish grasp feasibility, collision-free approach, or that a manipulator would complete a pick. This repository studies pose verification under partial observation.

## Implementation status

The package can replay one support-based decision per view from a local derived proposal table, and it can reconstruct original ROBI views from local CAD, ordinary depth, calibration and PPF inputs. New reconstructions admit a PPF transform when it is finite, homogeneous, positively oriented and close to orthogonal in float64. A determinant away from 1 is recorded as a diagnostic flag. The development reconstruction can process every listed Ensenso view of Tube fitting and Zigzag, resume verified shards and cache cropped evidence maps. Isolated feature reconstruction can rebuild those development views from inference inputs without writing labels or outcome summaries, including bounded reconstruction-only runs that resume verified shards. Historical M1.5 commands keep the strict camera predicate. New experiments, including the first development baselines, name the Gram camera policy explicitly. Constant, isotonic geometric-support and fraction-logistic baselines can be fit on one development category and scored on the other. Paired signed and unsigned convolutional verifiers can be trained on the same split from pooled evidence maps. A frozen version 3 specification describes the five-fold cross-category transfer comparison. Outer execution still requires certified CAD geometry and the remaining preflight gates. One development pair can be replayed and timed without changing that locked CPU recipe.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --group dev
```

## Tests

```bash
uv run pytest
```

The public tests import the installed package. They do not require local datasets or private working files.

## Pilot decision replay

A local derived CSV is required. The public repository does not include that table. Pass the input and output paths explicitly:

```bash
uv run python -m pose_verification.cli.replay_pilot \
  --csv data/pilot/ROBI_pilot_labels.csv \
  --output-dir artifacts/pilot \
  --report artifacts/pilot/summary.md
```

The command ranks candidates by view-10 geometric support, applies an always-forward rule and a raw-support illustration at `>= 0.70`, and writes a per-view audit table plus a Markdown summary. The `0.70` cutoff is not a probability. Exact score ties use a documented seed in `pose_verification.decisions.selection`.

## Single-view geometry reconstruction

Original ROBI files are required locally. Pass every input path explicitly. The reconstruction command does not read the pilot CSV. Optional acquisition writes only the members needed for one Tube fitting Ensenso view into a local root:

```bash
uv run python -m pose_verification.cli.acquire_robi_view --root data/robi
```

The reconstruction command then uses those files. The default PPF policy is `oriented`. Pass `--ppf-policy strict` to reproduce the historical unit-determinant admission rule. Single-view reconstruction keeps the full alignment diagnostic by default. Existing output directories are not overwritten.

```bash
uv run python -m pose_verification.cli.reconstruct_view \
  --cad data/robi/cad/Tube_fitting.stl \
  --depth data/robi/Tube_fitting/Scene_4/Ensenso/Depth/DEPTH_view_10.png \
  --depth-meta data/robi/Tube_fitting/Scene_4/Ensenso/Depth/DEPTH_view_10.json \
  --camera data/robi/toolkit/cam/Ensenso_DEPTH.yml \
  --annotations data/robi/Tube_fitting/Scene_4/GT_world2obj.json \
  --predictions data/robi/baseline/Ensenso/Tube_fitting/PPF/Scene4/view_10.json \
  --view-list data/robi/Tube_fitting/Scene_4/Ensenso/list.txt \
  --output-dir artifacts/geometry/tube_fitting/scene_4/view_10_oriented
```

The same reconstruction path can process the 18 development observations of Tube fitting and Zigzag, scenes 1–9, Ensenso view 10. Batch reconstruction defaults to lean diagnostics, which keep per-view input, transform, rendering, ranking and label checks while skipping joint scene renders, inverted-frame controls and diagnostic figures:

```bash
uv run python -m pose_verification.cli.acquire_robi_views --root data/robi
uv run python -m pose_verification.cli.reconstruct_views \
  --root data/robi \
  --output-dir artifacts/geometry/development_views \
  --diagnostics lean
```

A separate comparison step can join those outputs to a derived pilot table:

```bash
uv run python -m pose_verification.cli.compare_pilot_view \
  --candidates artifacts/geometry/tube_fitting/scene_4/view_10_oriented/candidates.csv \
  --references artifacts/geometry/tube_fitting/scene_4/view_10_oriented/references.csv \
  --decisions artifacts/geometry/tube_fitting/scene_4/view_10_oriented/decisions.json \
  --pilot-csv data/pilot/ROBI_pilot_labels.csv \
  --output artifacts/geometry/tube_fitting/scene_4/view_10_oriented/pilot_comparison.json

uv run python -m pose_verification.cli.compare_pilot_views \
  --candidates artifacts/geometry/development_views/candidates.csv \
  --references artifacts/geometry/development_views/references.csv \
  --views artifacts/geometry/development_views/views.csv \
  --pilot-csv data/pilot/ROBI_pilot_labels.csv \
  --output artifacts/geometry/development_views/pilot_comparison.json
```

## Full development reconstruction

Listed views are enumerated from each scene `list.txt`, independently of prediction files. Acquisition writes a separate manifest and reuses verified local files.

To extract without network access, place the official archives at:

- `data/robi/archives/Tube_fitting.zip`
- `data/robi/archives/Zigzag.zip`
- `data/robi/archives/Baseline_results.zip`
- `data/robi/archives/_CAD_models.zip` when the CAD meshes are not already under `data/robi/cad/`

The pinned Ensenso calibration must already be present at `data/robi/toolkit/cam/Ensenso_DEPTH.yml`. Local mode reads the ZIP files directly, checks archive size and identity, verifies member CRCs, records SHA-256 hashes and extracts only the required development members. Missing scene lists are taken from the same archives before the inventory is enumerated.

```bash
uv run python -m pose_verification.cli.acquire_development --root data/robi --mode local
```

`--mode remote` keeps the HTTP Range reader. The default `--mode auto` uses a local archive when that file is present and otherwise reads the remote ZIP. Local mode uses the local archives exclusively.

Offline reconstruction is resumable. The first run writes a new output directory. Pass `--resume` to skip only verified complete or excluded shards:

```bash
uv run python -m pose_verification.cli.reconstruct_development \
  --root data/robi \
  --output-dir artifacts/geometry/development

uv run python -m pose_verification.cli.reconstruct_development \
  --root data/robi \
  --output-dir artifacts/geometry/development \
  --resume
```

Historical reconstruction keeps the strict camera predicate. A view whose camera pose fails the named check is written as an exclusion and omitted from the scored ledgers. Tolerances are not relaxed and matrices are not repaired. Pass `--camera-policy gram` for the camera rule used by new experiments.

Full alignment diagnostics and aggregation are separate:

```bash
uv run python -m pose_verification.cli.diagnose_development \
  --root data/robi \
  --run-dir artifacts/geometry/development \
  --output-dir artifacts/geometry/development_diagnostics \
  --resume

uv run python -m pose_verification.cli.summarize_development \
  --root data/robi \
  --run-dir artifacts/geometry/development \
  --output artifacts/geometry/development/summary.json
```

## Gram development cohort

New experiments use the Gram camera policy. A clean reconstruction from local ROBI files is:

```bash
uv run python -m pose_verification.cli.acquire_development --root data/robi --mode local

uv run python -m pose_verification.cli.reconstruct_development \
  --root data/robi \
  --output-dir artifacts/geometry/development_gram \
  --camera-policy gram
```

The reviewed development cohort can also reuse verified historical shards for cameras that pass both the strict and Gram checks, plus the separately scored Gram-only views:

```bash
uv run python -m pose_verification.cli.assemble_development \
  --root data/robi \
  --camera-policy gram \
  --source-dir artifacts/geometry/development \
  --source-dir artifacts/geometry/development_camera_gram_new_views \
  --output-dir artifacts/geometry/development_gram_cohort
```

The assembler resolves native evidence maps by full candidate key. Historical completion markers are reused only when the camera also passes the strict check, and they are not rewritten as Gram markers. Combined CSV tables alone are not treated as proof that a map exists.

## Development baselines

Lock and run the two development transfer directions from the assembled cohort:

```bash
uv run python -m pose_verification.cli.run_development_baselines \
  --cohort-dir artifacts/geometry/development_gram_cohort \
  --camera-policy gram \
  --output-dir artifacts/models/development_baselines
```

The command writes the locked comparison before fitting, trains on all scenes of one development category, freezes predictions and handoff decisions, and only then joins target labels. Constant prevalence, isotonic geometric support and L2 fraction-logistic models are exploratory on Tube fitting and Zigzag. The other five categories are not opened.

## Paired spatial verifiers

After the baseline comparison is frozen, lock and run the signed and unsigned convolutional comparison:

```bash
uv run python -m pose_verification.cli.run_development_spatial \
  --cohort-dir artifacts/geometry/development_gram_cohort \
  --baseline-dir artifacts/models/development_baselines \
  --camera-policy gram \
  --output-dir artifacts/models/development_spatial
```

The command verifies the frozen baseline artifacts, writes a locked recipe, caches one signed 64 × 64 representation, trains paired models from scratch and freezes predictions before target labels are joined. Unsigned maps are derived from the signed tensors. The other five categories are not opened.

A separate benchmark can replay and time one development pair on the locked CPU path or on a local GPU. See [docs/paired_training_benchmark.md](docs/paired_training_benchmark.md). The scientific comparison still uses the CPU recipe. Bounded cache access and two concurrent CPU pairs are described in [docs/bounded_cache_training.md](docs/bounded_cache_training.md).

## Transfer protocol

The cross-category comparison is described by a versioned specification. Validate it and print the five-fold plan without reading data:

```bash
uv run python -m pose_verification.cli.plan_transfer \
  --specification src/pose_verification/protocol/transfer_specification.json
```

See [docs/transfer_protocol.md](docs/transfer_protocol.md) for its status and scope. Isolated development feature reconstruction is described in [docs/isolated_reconstruction.md](docs/isolated_reconstruction.md).

A structural preflight can check local ROBI inputs before reconstruction. The development command is documented with the transfer protocol. It does not authorize an outer run.

## Batch preprocessing

Signed tensors can also be built in resumable batches from a label-free evidence bundle. See [docs/batch_preprocessing.md](docs/batch_preprocessing.md) for commands, local measurements and the optional remote adapter.

## Project map

- `src/pose_verification/datasets/` — derived tables and original ROBI scene inputs
- `src/pose_verification/geometry/` — transforms, CAD, cameras and symmetry
- `src/pose_verification/rendering/` — CPU depth rendering
- `src/pose_verification/decisions/` — ranking and abstention
- `src/pose_verification/evaluation/` — labels, support, displacement and handoff outcomes
- `src/pose_verification/models/` — development baselines and compact spatial verifiers
- `src/pose_verification/preprocessing/` — batched, resumable signed-tensor preprocessing
- `src/pose_verification/protocol/` — transfer specification, folds and sealed outputs
- `src/pose_verification/cli/` — command-line orchestration
- `docs/` — protocol and engineering documentation
- `tests/` — public tests
- `AGENTS.md` — contributor conventions

## Data source and attribution

This project uses the [ROBI dataset](https://www.trailab.utias.utoronto.ca/robi):

> Jun Yang, Yizhou Gao, Dong Li, and Steven L. Waslander. ROBI: A Multi-View Dataset for Reflective Objects in Robotic Bin-Picking. IEEE International Conference on Intelligent Robots and Systems (IROS), 2021.

Raw ROBI assets are not distributed in this repository. Derived material must follow ROBI's terms.

The ROBI dataset is released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). That license applies to the dataset and to derived dataset material. It does not automatically license this repository's source code. A software license for this project has not been selected.
