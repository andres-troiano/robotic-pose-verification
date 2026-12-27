# Contributor guidance

This repository studies verification of proposed 6D poses for robotic bin picking. Keep public code, tests and documentation self-contained. A clean clone must be able to install the package and run the public tests without private files.

## Package organization

Organize the package by responsibility. As real behavior appears, group related modules inside a domain and give names that describe what the code does. Keep milestone numbers, dates, version suffixes and experiment chronology out of import paths, functions, tests, CLI commands and public document names. Tests follow the same domain structure as the code they cover.

Avoid a flat collection of runners, generic `utils` modules and one wrapper per milestone. Start with the smallest useful boundaries. A future pilot may use `datasets/robi.py` for ROBI input, `decisions/selection.py` for ranking and abstention, `evaluation/handoffs.py` for outcomes and `cli/replay_pilot.py` for orchestration. Add geometry, rendering, models and other domains only as real behavior arrives. Those paths are examples, not files to create in advance.

Reuse tested domain functions across experiments. Keep CLI code thin. Keep file I/O out of decision functions.

## Data boundaries

Ground truth and annotations enter evaluation separately from prediction and selection. Use explicit, configurable input and output paths. Do not discover the repository root by counting parents of source files.

Imports must not open datasets, write files, start jobs or require a particular working directory.

## Documentation and local storage

Public documentation describes current evidence, assumptions and reproducible commands by topic. Introduce a public page only when it has real content. Keep working designs, milestone plans, prompts, audit notes and provisional reports under ignored `internal/`. Keep local datasets in `data/` and generated outputs in `artifacts/`.

Promote only reviewed, appropriately attributed content into public `docs/`. Update the relevant documentation and tests when behavior changes. Do not require private files to run the public tests.

## Verification

The verified local test command is:

```bash
uv run pytest
```

Before finishing a change, check naming, data boundaries, reuse and the paths that changed. If a convention needs to change, explain the reason rather than silently introducing a parallel structure.

## Git workflow

- Do not stage, commit, push, or create pull requests unless
  explicitly requested by the user.
- Do not create, switch, merge, rebase, or delete branches
  unless explicitly requested.
- Read-only Git commands are encouraged for inspecting the
  repository state, reviewing changes and verifying ignore rules.
- Preserve existing user changes and unrelated work.
- At the end of each task, summarize changed files, validation
  results, and any outstanding concerns.
- When appropriate, suggest a concise commit message.

### Commit message conventions

- Follow Conventional Commits style.
- Use lowercase types and generally lowercase descriptions.
- Prefer concise, imperative descriptions without a trailing period.
- Use an optional scope when it improves clarity.
- Describe the change by its purpose, avoiding internal
  milestone identifiers.

Examples:

- feat: implement geometric pose verification
- fix: handle empty candidate pools
- docs: describe the evaluation protocol
- refactor: separate pose selection from outcome evaluation
- test: cover symmetry-aware displacement calculations
- chore: configure the development environment
