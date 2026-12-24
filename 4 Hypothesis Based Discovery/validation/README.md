> **Archived version 1 validation.** This record applies to the original current-functional/dead-lithium notebook, now in [Exploratiory](../Exploratiory/Active_Hypothesis_GA_DKL.ipynb). [Open archived v1 in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/Active_Hypothesis_GA_DKL.ipynb). The reproduction runner follows that archive. For the new gross-deposition study, see [version 2 validation](../validation_v2/).

# Validation of Active_Hypothesis_GA_DKL

The notebook was checked on 22 December 2026 with PyBaMM 26.3.0. The machine-readable [report.json](report.json) records package versions, source hashes, counts and limits. These are implementation checks, not a completed physical-law discovery study.

## End-to-end LIGHT execution

All 15 code cells ran locally through in-process IPython in **42.2 seconds**. This execution method was used because kernel TCP sockets were unavailable in the validation environment. It executed the notebook's embedded implementation, including physical simulations, DKL training, evolutionary selection, evidence updates, diagnostics and ZIP creation. The final expanded diagnostics display was also executed against the saved results.

The run used the default hold grammar, seed 42, initial SOC 0.20 and 600-second probes. `GITHUB_MODE` was set to `off` for local validation; the delivered notebook defaults to `auto`.

| Quantity | Result |
|---|---:|
| Initial candidate evaluations | 12 |
| Adaptive selections | 4 |
| Held-out evaluations | 4 |
| Unique physical commands evaluated | 20 |
| Separate calibration solves | 2 |
| Eligible completed probes | 17 |
| Eligible observations used for hypothesis learning | 14 |
| Eligible held-out observations | 3 |
| Adaptive selections completed and eligible | 4 of 4 |
| GA proposal records | 822 |

All seven embedded scientific/persistence modules match the source files saved with the run. Failed or interrupted probes were retained separately and did not become completed-probe damage evidence. The canonical identity check confirmed that all 20 evaluated commands were distinct at the declared numerical precision.

The final relative model probabilities were approximately **0.061 peak, 0.391 linear, 0.174 threshold, and 0.373 time-weighted**. This short run leaves linear and time-weighted explanations close. With only three eligible held-out observations, it cannot establish a winner, model adequacy or probability calibration.

![Relative hypothesis probabilities in the LIGHT validation](LIGHT_hypothesis_probabilities.png)

![The four adaptively selected physical waveforms](LIGHT_selected_waveforms.png)

Review [LIGHT_observations.csv](LIGHT_observations.csv) and [LIGHT_hypothesis_history.csv](LIGHT_hypothesis_history.csv) directly. The complete [LIGHT_validation_results.zip](LIGHT_validation_results.zip) includes programs, all proposal scores, actual/partial traces, model diagnostics, configuration, source provenance and figures. Its publication receipt correctly records that this local run did not use authenticated notebook export.

## Automated and physical checks

**23 automated test cases passed:** seven inference checks, ten GitHub-export fixture checks, and six search/orchestration checks. They cover integrated evidence and predictive densities, known-truth synthetic recovery for all four hypotheses, genuine joint DKL training, correlated forecasts, exact current-command descriptors, repeatable information-guided selection, interrupted-run recovery, cache provenance and source-mismatch rejection.

Additional analytic checks cover the four disagreement examples, global elapsed time, threshold crossings, segment jumps, polynomial/Fourier integration, continuous bounds and physical command identity. The identity regression includes floating-point coefficient jitter, equivalent split holds/ramps/polynomials and Fourier representations; distinct sharp excursions and control-mode changes remain distinct.

Eight physical DFN checks exercised current/voltage holds, expected physical-event interruption, mixed control and nonconstant ramp/Lagrange/Fourier programs. A separate [FULL-resolution smoke check](full_profile_smoke.json) completed one 600-second mixed-control ramp with mesh 20 and a 2-second output period, with zero SOC boundary discontinuity. All four FULL grammar configurations generated 32 distinct admissible initial programs. **The complete FULL campaign was not run.**

The exporter fixture checks cover non-forced updates, concurrent branch changes, unchanged-blob reuse, lost-response recovery, manifest byte verification, preflight behavior, failure preservation and credential redaction. **An authenticated Colab-secret upload was not exercised in this local runtime.** The notebook's publication status must be inspected when running in Colab.

## Reproduce the checks

Use an environment with the notebook's dependencies. From the repository root:

```bash
python "4 Hypothesis Based Discovery/validation/run_checks.py"
python "4 Hypothesis Based Discovery/validation/run_checks.py" --real
```

The runner extracts the implementation directly from the delivered notebook into a temporary directory. The first command runs automated and analytic checks. `--real` additionally performs the eight physical DFN checks. Neither command publishes to GitHub.

To repeat the complete LIGHT workflow, open the active notebook, keep `RUN_PROFILE="LIGHT"`, and Run all. Use `GITHUB_MODE="off"` for a local-only check or configure a Colab secret to test remote publication. Scientific outcomes use deterministic simulator parameters; search seeds are not independent cell-population samples.
