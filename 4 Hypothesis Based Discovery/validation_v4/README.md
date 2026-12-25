# V4 implementation validation

## EXTENDED profile configuration and notebook checks

The default profile is now **EXTENDED**, with **40 adaptive experimental
generations per campaign**, seeds **42, 123, and 2026**, and **36 campaigns**.
Its planned physical candidate budget is
`3 × (32 + 4 × 3 × 40 + 48) = 1,680`, with 4,320 logical campaign records.
EXTENDED uses the same waveform, search, inference, adequacy, validation,
reporting, and checkpoint settings as FULL, including 1,024 prior nodes and
16 posterior representatives per functional family. LIGHT retains its
8-generation, one-seed, 128-attempt budget; FULL retains its 160-generation,
three-seed, 6,000-attempt budget. `HEAVY` remains an alias for FULL.

[Configuration and notebook checks](extended_profile_check.json) · [Profile unit-test output](extended_profile_unit_tests.log)

These records cover the profile configuration and notebook update. **The new
1,680-attempt EXTENDED study has not been executed as part of this update.**
There are no new 40-generation campaign results in this validation package.
EXTENDED is configured to use FULL's synthetic feature-oracle validation
defaults (10 seeds, 40 rounds, and 128 synthetic candidates per seed) and
2,048 held-out predictive draws per model. Physical smoke probes
remain separate from its campaign budget.

## Historical LIGHT implementation validation — revision 582617d

The complete LIGHT notebook at revision `582617d` executed successfully: **128 physical candidate
attempts**, **480 logical campaign records**, and **12 campaigns with 8 adaptive
experimental generations each**. Its 24 executable cells completed.

[Complete LIGHT results](../results_v4/20261225T191337Z_active_v4_light_6f22bd/) · [Execution receipt](notebook_execution_receipt.json) · [Validation summary](validation_summary.json)

Only GitHub publication was disabled in that local execution environment. Artifacts
were subsequently published through the authorized GitHub connector. The recorded
checksum and execution receipt describe the historical LIGHT notebook at that
revision. The current notebook retains its required-GitHub default.

### Historical verification

- 63 unit, inference, search, persistence and recovery tests passed.
- Genuine charge-gate, onset and memory-time posterior updates are checked.
- Complete-grid evidence agrees with the analytic NIG model for identical nodes;
  sequential predictive/evidence identities are verified.
- Parameter-aware DKL has coherent repeated-node predictions and exact
  current-only charge gates at each sampled threshold.
- Shared observations, updates before selection, reserved-test exclusion,
  interrupted-action replay, and sidecar corruption rejection are tested.
- Completed real LIGHT resume performs zero physical evaluations, zero DKL fits,
  zero selections, and leaves scientific journals unchanged.
- FULL-sized DKL and a full 768-candidate GA round were checked on synthetic
  electrical records, separately from physical battery validation.
- Five physical smoke probes retain the original FULL-order algebra checks,
  including degree-five Lagrange and four-harmonic Fourier waveforms.

The 6,000-attempt FULL scientific study was not executed here. LIGHT verifies
implementation and does not establish a physical winner. Priors, finite-grid
resolution, held-out adequacy, and surrogate calibration remain explicit
diagnostics. Plots use the outer experimental generation; the posterior is
frozen within each inner GA search.
