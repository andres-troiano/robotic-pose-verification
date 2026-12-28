# Bounded signed-cache access and concurrent CPU pairs

This page describes how a verified signed cache is opened without copying every tensor into a private dictionary, and how two independent CPU training pairs can share that cache. The locked scientific recipe remains single-thread deterministic CPU execution in float32.

## Cache access

The development reader still checks schema, fingerprints, camera policy, fitting-key completeness, native-map identity, tensor identity and finite values. The new path builds key sets once, restores each native map once, and keeps the signed array on a read-only memory map. Training and prediction receive a split-specific mapping and materialize one tensor per access. Unsigned maps are still derived per batch.

A launch verifies the cache once and writes a receipt of the file identities. Later workers attach from that receipt and refuse the cache if the files changed. Integrity checks are not skipped to shorten timings.

A small development cache cannot demonstrate the memory use of a full transfer cache.

## Concurrent pairs

The scheduling unit is one seed and one direction, with S and U trained inside the same job. Two declared development jobs use Tube fitting → Zigzag and seeds 17 and 29. Each process keeps one math thread. Completed jobs are reused only after the completion marker, checkpoints and predictions verify. A partial attempt is not accepted.

On the development working set, two concurrent CPU jobs overlapped, kept exact agreement with the frozen CPU checkpoints and ordered probabilities, and reduced wall time relative to the same jobs in series. Each job ran more slowly than in isolation. Swap stayed unused. That result does not by itself authorize a larger worker count or a transfer run.

## Current evidence

The historical cache loader rebuilt a key set inside a loop and scanned the candidate table once per fitting key. Those quadratic constructions are on the measured load path. Native-map restoration remains the dominant verification cost.

The bounded reader reproduced every development tensor in the original order. The locked trainer consumed the lazy mapping without a change to the scientific recipe.

## Commands

```bash
uv run python -m pose_verification.cli.benchmark_cache_training verify-cache \
  --cohort-dir artifacts/geometry/development_gram_cohort \
  --cache-dir artifacts/models/development_spatial/cache \
  --camera-policy gram \
  --output artifacts/benchmarks/cache_training/cache_receipt.json

uv run python -m pose_verification.cli.benchmark_cache_training run-jobs \
  --cohort-dir artifacts/geometry/development_gram_cohort \
  --cache-dir artifacts/models/development_spatial/cache \
  --camera-policy gram \
  --receipt artifacts/benchmarks/cache_training/cache_receipt.json \
  --output-dir artifacts/benchmarks/cache_training/serial_pair \
  --concurrency 1
```

`--concurrency 2` runs the same two jobs together. Existing outputs are not overwritten. Public tests use synthetic caches and do not require ROBI files.
