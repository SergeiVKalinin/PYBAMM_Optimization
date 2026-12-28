# V7 validation

The V7 notebook was checked as ordinary executable Python cells, including a complete local LIGHT campaign. These are implementation and numerical checks, not evidence that all parameters have converged or that one damage law is physically correct.

## Results

| Check | Result |
|---|---|
| Full regression suite | **117 passed; 9 invalid-input subtests passed** |
| Final metadata, visible-cell, publication and recovery regressions | **20 passed** |
| Full LIGHT scientific settings | **Completed all 64 planned physical attempts**, including 32 adaptive evaluations |
| Eligible distinct physical outcomes | **56 of 64**; terminated probes remain recorded and excluded from scientific evidence |
| Structural information at selected candidates | Positive for **all 32** adaptive selections |
| Acquisition decomposition | Maximum difference from `eligibility × (hypothesis information + 0.25 × parameter information)` was **0** |
| LIGHT scientific execution time | **329.88 seconds** on this workspace; hardware-specific, not a Colab runtime guarantee |
| LIGHT preflight plus study time | **345.74 seconds** |
| Integrity verification | **327 scientific/checkpoint files verified** |
| Short-readout physics | Eight nominal 30/60-second cases across all four waveform families completed and were eligible |
| Snapshot/archive checks | V6 code cells, outputs, execution counts and metadata preserved; only its first Colab badge relocated |

The local LIGHT run disabled **only GitHub transport**, to avoid treating a development validation run as a user campaign. All LIGHT scientific, search, physics, initialization, generation and held-out counts were retained. Incremental GitHub publication and interruption/recovery are covered separately by fault-injected transport regressions. The published notebook defaults to required GitHub saving.

## Files

- `all_tests.log`: full regression output.
- `release_metadata_tests.log`: final visible-code, publication and recovery checks.
- `inline_light_validation.json`: full LIGHT counters, checks, source fingerprints and release audit.
- `inline_light.log`: console record of the LIGHT validation.
- `timing_review.json`: short-readout and output-resolution physical comparisons.
- `independent_information_review.json`: independent predictive-density integration, posterior compression checks and synthetic ranking/cost comparison.
- `briefnotes.md`: scientific interpretation and limitations of the independent checks.
- `run_inline_light.py`: a local test harness that executes the visible notebook cells; it is not imported by the notebook.
- `light_example/`: selected CSV and figure outputs from the LIGHT validation. These excerpts are **not a resumable checkpoint**. The harness regenerates the complete run locally.

The full LIGHT run began before two unused fallback metadata strings were relabelled from V6 to V7. Its explicit V7 configuration already supplied both values. The release audit verifies that all other implementation text is exactly identical and records both implementation hashes; the final visible-code and metadata regressions passed after this cleanup. No observations or posterior weights were rewritten.

## Scope of the information checks

The new structural-information calculation integrates calibration slope and discrepancy as nuisance quantities. It gives positive information when family identity is already known but structural parameters predict different outcomes; identical structural predictions and point-mass structural posteriors give zero. Tests also verify the information chain rule, entropy bounds, decomposition, lambda-zero compatibility for a fixed bank/features, DKL channel alignment and unchanged scientific weights during design.

V7 corrects an ordering alias in systematic selection of Sobol parameter representatives. Eight representatives still approximate the full 1,024-node predictive mixture. Independent synthetic comparisons quantify residual compression error. This uncertainty is separate from Monte Carlo variation and should not be interpreted as physical evidence. Parameter-grid boundary concentration and identifiability remain questions for the user campaign.

## Reproduce

From this chapter directory with the notebook's dependencies installed:

```bash
PYTHONPATH=active_v7/src:active_v7/tests python -m pytest -q active_v7/tests
python validation_v7/run_inline_light.py
```

Use a fresh directory for the full LIGHT harness. It intentionally creates a new validation run rather than silently resuming an existing one. The delivered notebook's ordinary cells contain no `exec`, source bootstrap, or custom project imports; only the external test harness emulates a notebook kernel.
