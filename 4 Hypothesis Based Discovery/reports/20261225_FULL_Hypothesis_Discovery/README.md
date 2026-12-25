# Completed FULL run: active hypothesis discovery

This directory contains the technical report and reproducible audit of run
**20261224T211646Z_active_v2_full_42fbff**, campaign **hold_seed42_information**.
The final run completed on December 25, 2026 at 10:32 a.m. Eastern Standard Time.

## Read the report

- [PyBaMM_FULL_Hypothesis_Discovery_Technical_Report.docx](PyBaMM_FULL_Hypothesis_Discovery_Technical_Report.docx) — illustrated Word report with equations, methods, results, citations, and ten figures.
- [PyBaMM_FULL_Hypothesis_Discovery_Technical_Report.md](PyBaMM_FULL_Hypothesis_Discovery_Technical_Report.md) — the same report in repository-readable Markdown.
- [PyBaMM_FULL_Hypothesis_Discovery_Reproducibility.zip](PyBaMM_FULL_Hypothesis_Discovery_Reproducibility.zip) — frozen audited inputs, portable analysis scripts, verified tables, and figures.
- [PyBaMM_FULL_Hypothesis_Discovery_Reproducibility.zip.sha256](PyBaMM_FULL_Hypothesis_Discovery_Reproducibility.zip.sha256) — archive checksum.

## Principal conclusions

**C008 is the relative winner, but no hypothesis passes the prespecified predictive-adequacy screen.** C008's final held-out RMSE is 0.521563 in log(1 + gross deposition / 1 mAh), above the declared 0.5 limit. Its central 90% predictive intervals cover 13 of 16 reserved outcomes.

The 128 physical evaluations comprise 32 initial, 80 adaptive, and 16 reserved programs. There are 78 eligible learning observations and 16 eligible reserved observations. C008 already had probability 0.99999958744 after initialization. Only the first three adaptive rounds use expected-information ranking; rounds 4–80 use the declared validity-times-latent-novelty fallback.

Retrospective reserved-set error increases from 0.426728 after initialization to 0.521563 after the complete campaign. Thus posterior concentration and predictive adequacy move in different directions. This is a single policy and search seed, without a matched baseline.

No waveform reaches the 80% SOC proxy target; the maximum is 54.700159%. The physical fronts therefore compare final SOC with deposition at a common 600 s endpoint. The learning-only front has 26 members. Adding reserved tests gives a separately labeled 35-member front. The report distinguishes gross deposition, dead-lithium increase, and low-deposition discharging probes.

Frozen-equation validation is a different task: C042 has lower raw-mAh RMSE, while C008 has lower log-response error. The Bayesian winner is a recalibrated cumulative descriptor, not an unconditional validation of the frozen manuscript equation.

## Figures and tables

The [figures](figures/) directory contains posterior trajectories, acquisition and command histories, held-out comparisons, the retrospective learning curve, residuals by waveform regime, physical hypothesis coverage, Pareto fronts and their evolution, and realized waveform examples.

The [tables](tables/) directory contains:

- **Search:** all 80 selected decisions and DKL fit diagnostics.
- **Inference:** evidence updates, reserved predictions, learning curves, regime diagnostics, and frozen-versus-calibrated comparisons.
- **Physics:** all evaluation summaries, trace verification, exact waveform programs, all-stage and learning-only front membership, and front progression.

## Provenance and reproduction

All source results are pinned to commit
**1aa4b7a102237d5d121dd067207307e2dbc7c5aa**:

[Completed source run](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff).

All 82 saved posterior states reproduce exactly in log evidence. The package rerun reproduces all 26 analysis CSV tables byte for byte, and all 121 journal-referenced traces reconcile with the stored physical summaries. The package README provides commands, dependencies, hashes, and the exact inclusion list.

The audit did not rerun electrochemical simulations or alter notebooks, model definitions, selected experiments, or saved scientific results. The large proposal-population files were not downloaded or rescored; the 67,160 proposal count comes from the final manifest. The selected-decision audit uses the archived presimulation plans and frozen implementation. Four unreferenced trace files are explicitly excluded from the package and analysis.
