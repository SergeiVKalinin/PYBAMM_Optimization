# Epsilon-mixture active hypothesis discovery with learned functional parameters

Scientific probabilities are updated only from accepted measured observations. 
Design weights mix those probabilities with a uniform distribution; they guide all four models jointly.

| Campaign | Leader | Assessment |
| --- | --- | --- |
| fourier_seed42_epsilon_mixture | charge_gated | insufficient_heldout_evidence |
| fourier_seed42_posterior_information | memory | insufficient_heldout_evidence |
| fourier_seed42_random | memory | insufficient_heldout_evidence |
| hold_seed42_epsilon_mixture | memory | insufficient_heldout_evidence |
| hold_seed42_posterior_information | charge_gated | insufficient_heldout_evidence |
| hold_seed42_random | charge_gated | insufficient_heldout_evidence |
| lagrange_seed42_epsilon_mixture | memory | insufficient_heldout_evidence |
| lagrange_seed42_posterior_information | charge_gated | insufficient_heldout_evidence |
| lagrange_seed42_random | charge_gated | insufficient_heldout_evidence |
| ramp_seed42_epsilon_mixture | charge_gated | insufficient_heldout_evidence |
| ramp_seed42_posterior_information | charge_gated | insufficient_heldout_evidence |
| ramp_seed42_random | memory | insufficient_heldout_evidence |

## Outputs

- scientific_and_design_history.csv: all scientific probabilities and design weights.
- discovery_decisions.csv: prospective selection, waveform complexity and actual evidence updates.
- heldout_metrics.csv and dkl_response_metrics.csv: reserved predictive checks.
- physical_fronts_600s.csv: learning-only SOC/deposition fronts at the common endpoint.
- candidate_pool_index.jsonl: complete compressed candidate populations and hashes.

LIGHT is an execution check. Relative model dominance alone does not establish physical truth.

## Internal functional-parameter learning

The four functional families infer their declared onset/zero voltages, rate scales, charge threshold and memory time together with calibration and discrepancy. Predictions and model evidence integrate the full within-family posterior on the declared prior grid.

- `functional_parameter_history.csv`: per-round means, medians, 95% credible intervals, prior bounds and boundary mass.
- `calibration_parameter_history.csv`: calibration and discrepancy summaries marginalized over functional parameters.
- `parameter_resolution_history.csv`: effective sample size and dominant-node diagnostics.
- `figures/parameters`: separate campaign trajectories; no pooling of seed-specific credible intervals.

Finite-grid resolution warnings should be reviewed alongside predictive adequacy. The frozen manuscript transfer and fixed-memory ablation remain historical diagnostics, not tests of all newly learned parameter values.
