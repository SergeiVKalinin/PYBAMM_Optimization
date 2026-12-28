# V6 implementation validation

This folder documents release verification. The user-facing notebook starts a fresh run in `results_v6`; these local development checks are separate.

## Completed checks

- **82 regression checks passed**, including continuous waveform bounds and exact identities, cache isolation, joint-DKL acquisition, learned-parameter inference, prospective planning, shared observation accounting, frozen held-out separation, interruption recovery, elapsed-budget stopping, and incremental GitHub storage/reconstruction. See `unit_tests.log`.
- All four presets have the declared physical budgets: LIGHT 64, MEDIUM 480, FULL 1,680, HEAVY 3,120. Each uses the same 1,024-node parameter support, prior bounds, physical model and readouts. See `configuration_check.json`.
- The notebook has 15 cells, seven executable cells, no saved outputs, a LIGHT default, and 15 byte-matched embedded source modules. See `notebook_check.json`.
- The V5 archive preserves every code cell, saved output, and metadata object. Its first Markdown badge is the only content change. See the archive's `archive_record.json`.

## Real LIGHT execution

The complete LIGHT scientific configuration ran locally with **real PyBaMM, real GA, real joint DKL, and full learned-parameter inference**. Only GitHub transport was disabled in that local run; transport behavior was tested independently with a mock immutable Git service.

- 16 shared initial physical attempts.
- 32 adaptive physical attempts: eight in each of Hold, Ramp, Lagrange, and Fourier.
- 16 shared reserved physical attempts, evaluated only after model/forecast freezing.
- 64 total study attempts, 160 logical records after shared reuse.
- Five additional physical preflight probes and separately recorded calibrations.
- All four campaigns completed their generation targets.
- 34 figures generated, including parameter trajectories and held-out checks.
- 326.30 seconds elapsed including preflight on this development machine; this is not a Colab runtime guarantee.

`physical_light_check.json` contains the exact source hashes, manifest, scientific summary and preflight receipt. `light_execution.log` records execution. Selected CSV reports and figures under `local_light_reports/` make the parameter/output checks inspectable. This directory is an implementation-validation record, not a remotely resumable user campaign; actual user campaign checkpoints are written under `results_v6` with all traces and parameter sidecars.

## Compute comparison

`compute_comparison_summary.json` records a small same-seed comparison using synthetic electrical training traces, real joint DKL, and real acquisition. The Lagrange search took 6.021 s with V5 and 0.499 s with V6; candidate keys, scores, selected flags and the chosen waveform were identical. No PyBaMM simulations were used in that particular microbenchmark. It does not imply a 12× full-campaign or Colab speedup.

## GitHub exporter tests

Focused transport tests verify changed-path updates; separation between uploaded objects and verified committed state; bounded tree requests and HTTP 422 subdivision; transient request retries; preservation of concurrent unrelated commits; and byte-exact restoration of gzip-journal chunks and large binary parts. The final notebook and source were published through the authorized GitHub connector. Its Colab `GITHUB_TOKEN` is read only in the user's runtime and is never included in artifacts.

MEDIUM, FULL and HEAVY configurations were verified without executing their complete scientific campaigns. LIGHT is the next user-facing test before choosing a larger profile.
