# Paired spatial training benchmark

This page describes how one signed/unsigned training pair is timed and checked. It is an engineering measurement. The locked scientific path remains single-thread deterministic CPU execution in float32.

## Workload

The benchmark uses Tube fitting as the fitting category and Zigzag as the development target, with seed 29. That seed is the middle value of the three prespecified seeds. The direction is the larger development training set. Predictive results are not used to choose the seed, direction or recipe.

The declared pair has 18,883 fitting keys, 148 batches per epoch including a final batch of 67, 12 epochs per model and 453,192 training examples across S and U. Those counts are reconciled against the fitting manifests before timing. Inputs, hierarchical weights, cloned CPU initialization, per-epoch key permutations, AdamW settings, mean weighted loss, batch size 128 and the last partial batch stay as locked. Unsigned maps are derived from the signed tensors. Mixed precision, batch-size changes and compilation sweeps are outside this measurement.

## Correctness before timing

A machine-readable specification records software, hardware, file fingerprints, order digests, measurement boundaries, repeat counts and numerical gates before any GPU comparison.

The CPU pair is replayed from scratch and compared with the saved development outputs. Discrete identities, ordered predictions and model tensors are checked exactly. A GPU comparison starts only after that replay matches.

When a local GPU backend is available, fallback to CPU is refused. Parameters and logits must reside on the requested device. Deterministic settings stay enabled. Identical first batches are compared for initial logits, weighted loss, gradients and parameters after one update. Final per-key probabilities, rankings, view winners and 0.90 decisions are reported for the single seed only. Those diagnostics are separate from the official three-seed ensemble.

A faster pair that misses the declared numerical gates remains an exploratory timing result. It does not qualify a new execution backend.

## Timing and profiling

Each timed run uses a fresh process and a new output directory. Cache opening and validation are recorded separately from the pair. Pair time runs from verified tensors through both fits, checkpoint writing, reload and target prediction. A monotonic clock is used, and GPU work is synchronized at measured boundaries. Throughput runs do not serialize every training step.

A short separate window profiles loading and collation, device preparation, the forward pass, loss, backward pass, optimizer step and checkpoint copy. Those figures are host timings. On a GPU they are synchronized section times, not kernel times. Host peak memory and device memory are reported separately.

## Current evidence

On the development pair, the CPU replay reproduced the saved seed-29 checkpoints and ordered target probabilities exactly. The local Apple GPU completed the same recipe faster and repeated its own checkpoints. Those GPU differences are a single-seed diagnostic against the saved seed-29 CPU predictions: full-pair probabilities, rankings and some view winners differed from that seed. They are not an official three-seed ensemble result. Cache verification remains a large fixed cost on both backends. After the tensors are in memory, convolutional training dominates the CPU pair.

These measurements do not change the transfer specification. Outer training remains on the locked CPU path unless a later protocol review accepts a different backend.

## Commands

Write the specification, reconcile the declared pair, then time a fresh output directory:

```bash
uv run python -m pose_verification.cli.benchmark_spatial_pair write-spec \
  --output artifacts/benchmarks/spatial_pair/specification.json \
  --source-root . \
  --locked-config artifacts/models/development_spatial/locked_config.json \
  --cache-dir artifacts/models/development_spatial/cache \
  --reference-dir artifacts/models/development_spatial

uv run python -m pose_verification.cli.benchmark_spatial_pair time-pair \
  --cohort-dir artifacts/geometry/development_gram_cohort \
  --cache-dir artifacts/models/development_spatial/cache \
  --camera-policy gram \
  --device cpu \
  --output-dir artifacts/benchmarks/spatial_pair/cpu_pair
```

`--device mps` requests the local Apple GPU and refuses CPU fallback. Existing outputs are not overwritten. Public tests do not require the development cache or a GPU.
