# Reliable 6D perception for robotic bin picking

When a new industrial part enters production and its CAD model is available, the operational question is whether a verifier can send fewer incorrect poses to a planner while still providing a pose on a comparable fraction of camera views.

## What a pose verifier receives and returns

A perception module may propose one 6D pose, or several candidate poses, for an observed part. A pose verifier receives a proposed rigid transformation together with the inputs available at inference: the CAD geometry, ordinary single-view depth, camera intrinsics and the camera pose. It returns a reliability assessment of that proposal. A later decision rule can then hand off one pose for a camera view, or abstain.

The intended first interface is one pose per view, or none. Checking a shortlist of candidates is a different objective. Abstention may require a fresh observation. These data do not support claims about cycle time, physical picks, monetary savings or collision reduction.

## Geometric validity and grasp success

A geometrically valid prediction agrees with a reference placement under a defined tolerance. That agreement is not grasp success. It does not establish grasp feasibility, collision-free approach, or that a manipulator would complete a pick. This repository studies pose verification under partial observation.

## Implementation status

The package can replay one support-based decision per view from a local derived proposal table, then join reference labels for outcome counts. Geometry reconstruction, rendering, model fitting and calibrated scoring are not implemented yet.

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

## Project map

- `src/pose_verification/datasets/` — derived ROBI table input
- `src/pose_verification/decisions/` — ranking and abstention
- `src/pose_verification/evaluation/` — labels and handoff outcomes
- `src/pose_verification/cli/` — command-line orchestration
- `tests/` — public tests
- `AGENTS.md` — contributor conventions

## Data source and attribution

This project uses the [ROBI dataset](https://www.trailab.utias.utoronto.ca/robi):

> Jun Yang, Yizhou Gao, Dong Li, and Steven L. Waslander. ROBI: A Multi-View Dataset for Reflective Objects in Robotic Bin-Picking. IEEE International Conference on Intelligent Robots and Systems (IROS), 2021.

Raw ROBI assets are not distributed in this repository. Derived material must follow ROBI's terms.

The ROBI dataset is released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). That license applies to the dataset and to derived dataset material. It does not automatically license this repository's source code. A software license for this project has not been selected.
