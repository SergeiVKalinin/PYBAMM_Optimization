# Version 2.0.1: endpoint repair and FULL recovery

The interrupted FULL experiment is recoverable from its saved checkpoint. This
release fixes the numerical readout check, preserves the existing scientific
observations, and replays the already-selected pending action before continuing.

## Open the correct notebook

- **[Resume the saved FULL run in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v2_Resume_FULL.ipynb)**: recovery is selected by default; choose **Runtime → Run all**.
- [Start a new LIGHT or FULL run](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v2.ipynb): the standard notebook still defaults to LIGHT.

For continued GitHub publication, enable access to the existing Colab
`GITHUB_TOKEN` secret in the recovery notebook. No token is printed or saved.
If the original local result folder exists, it is reused. Otherwise the notebook
restores the exact named checkpoint from the immutable commit below. It loads
the saved FULL configuration even if the new-run settings cell says LIGHT.

## What failed

The saved round-3 program contains these six durations, in seconds:

```text
52.92025975188375
162.5581759319173
54.62362446478597
135.47136387457553
130.28317183487735
64.14340414196002
```

Their represented sum is **599.9999999999999 s**, while the prescheduled readout
is **600.0 s**. The difference, **1.1368683772161603 × 10⁻¹³ s**, is one floating
point unit at that scale. The original evaluator used an exact `<=` comparison
and raised a `ValueError`. Python versions differ in how their ordinary `sum`
accumulates floating values; accurate summation of this represented vector still
falls one unit below 600 s, so replacing `sum` alone is insufficient.

The repair permits only a numerical endpoint difference, using a tolerance of
`max(1e-9, 32 * machine_epsilon * max(1, abs(probe_duration)))` seconds. It retains
the declared waveform, action identity and scientific readout. It also includes
the nominal endpoint in requested solver outputs and maps a solver-local time
within that tiny tolerance onto the actual step endpoint. A genuine 10⁻⁵ s
overrun is still rejected. Invalid, nonfinite and nonpositive readouts are rejected.

The original message “GitHub failed publication verified” describes publication
of a run whose scientific status was `failed`; the checkpoint upload succeeded.

## What is preserved

[Original checkpoint at commit 3900f4995b7b2bdac15b388e1ccaa6682220825d](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/3900f4995b7b2bdac15b388e1ccaa6682220825d/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff)

| Checkpoint item | Preserved state |
|---|---:|
| Completed evaluation records | 34 |
| Initial programs already evaluated | 32 |
| Adaptive programs already evaluated | 2 |
| Eligible learning observations | 20 |
| Saved full or partial traces | 31 |
| Saved pending action | `hold_seed42_information_round003` |
| Pinned files verified against Git blob identities | 57 |
| Pinned file bytes | 6,024,816 |

Recovery retains all completed rows and traces. The existing prospective plan is
executed directly; the notebook does not refit DKL or rerun the genetic search to
replace that decision. It checks that the saved waveform/readout identity and
presimulation hypothesis state match the retained observations. Later rounds
continue ordinary DKL training, evolution and Bayesian updates.

The pending program's original acquisition is **2.887374093046943 × 10⁻⁷ nats**.
It appeared as `0.00000` solely because the log used five decimal places. Logging
now uses scientific notation and higher-precision model probabilities. This
display repair does not alter the acquisition objective or reset hypothesis weights.

The budget remaining after the checkpoint is **78 adaptive evaluations plus
16 held-out evaluations**. SOC-reference calibration is rebuilt and its calls
are recorded. The held-out observations remain excluded from learning.

## Source migration and provenance

Ordinary resume still requires matching scientific settings and source. The
specific repair transition is verified against the exact original nine-module
source map and the new notebook's embedded source map. Only `ah_physics.py` and
`ah_run.py` may change; `ah_recovery.py` is added. The seven other source modules
retain their original bytes. A source mismatch outside that transition is rejected.

Before installing the repair locally, recovery archives the original source,
configuration, failed manifest, failure report, environment, and available
calibration/publication metadata under
`source_migrations/20261224_rounding_boundary_v1/`. It writes exact source diffs,
old/new hashes, and digests for the scientific journals and traces. Interrupted
installation can finish only from a verified prepared receipt. Repeated recovery
recognizes the completed transition. Fresh runs made by the repaired notebook
can resume with matching source without a migration archive.

Checkpoint download is GET-only, uses the pinned commit, verifies every file
against its Git blob identity, and installs only after the complete staging
directory passes journal/source checks. It refuses to replace an existing local
directory. The historical GitHub checkpoint remains available at its original
commit; future publication records the resumed results and repair provenance.

## Validation performed

| Validation | Outcome |
|---|---|
| Exact failing program, FULL mesh 20 / output period 2 s | Completed all six segments; eligible; 600 s readout; gross deposition 3.2791243986922183 mAh |
| Same-duration six-segment −5 A control, FULL resolution | Completed; eligible; gross deposition 4.88109660513189 mAh |
| Portable tests against exact notebook-embedded source | **72 passed, 28 subtests passed**, including the two targeted physical probes |
| Actual-checkpoint migration on a separate copy | All 34 observations, four journals and 31 traces unchanged; original source and failure metadata archived |
| Recovery notebook setup through configuration | All 14 setup code cells passed; exact FULL settings loaded; 34 existing observations unchanged |
| Standard repaired LIGHT notebook | All 17 code cells completed; 20 evaluations; 15 eligible; 11 learning; 4 held-out; 822 scored candidates |
| Repaired versus original LIGHT path | Same 20 action identities, statuses and eligibility; identical checked features, outcomes, information scores and validity forecasts |

The two FULL probes are targeted repair checks. They do not constitute a completed
80-round FULL campaign. The temporary resume-integration test uses one explicitly
synthetic outcome solely to verify journaling and call order; that outcome is not
part of the scientific results. Validation made no remote writes.

Evidence and reproducible artifacts:

- [regression_report.json](regression_report.json): exact notebook hash, embedded module hashes, runtime and test totals.
- [actual_migration_check.json](actual_migration_check.json): preservation checks on the actual downloaded checkpoint.
- [recovery_notebook_setup.json](recovery_notebook_setup.json): configuration-cell execution and preserved scientific signature.
- [light_notebook_execution.json](light_notebook_execution.json): all-cell LIGHT execution status.
- [light_path_comparison.json](light_path_comparison.json): original versus repaired LIGHT comparison.
- [LIGHT_repaired_executed.ipynb](LIGHT_repaired_executed.ipynb): executed notebook with outputs.
- [LIGHT_repair_results.zip](LIGHT_repair_results.zip): complete new LIGHT run, including frozen source and journals.

From a repository checkout, use the notebook's Python environment plus pytest:

```bash
python "4 Hypothesis Based Discovery/repair_validation_v2/run_checks.py"
```

The portable test directory includes both the original source fixture and the
actual checkpoint metadata required by resume checks. Tests do not require a
GitHub token. The runner extracts and verifies the published notebook's modules
into a temporary directory before executing the checks.

## Hypothesis preference and scientific interpretation

[The separate LIGHT path audit](../path_analysis_v2/) shows the changing posterior,
actual exploration path, and conditional rescoring under alternative hypothesis
weights. It uses the original completed LIGHT data; the repair reproduces those
checked results exactly. C008's high relative model probability remains separate
from predictive adequacy. The current LIGHT evidence does not establish that it
is the correct physical damage law or that the active policy outperforms a baseline.
