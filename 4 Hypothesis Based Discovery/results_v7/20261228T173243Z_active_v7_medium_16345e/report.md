# V7 joint hypothesis and parameter discovery

Scientific probabilities and numerical functional parameters are updated from eligible learning observations. 
Design weights use q = 0.8 p + 0.05 for each hypothesis. The acquisition combines hypothesis information with lambda-weighted structural-parameter information; scientific evidence is unchanged.

| Campaign | Leader | Assessment |
| --- | --- | --- |
| fourier_seed123_epsilon_mixture | memory | unresolved_relative_support |
| fourier_seed2026_epsilon_mixture | charge_gated | unresolved_relative_support |
| fourier_seed42_epsilon_mixture | charge_gated | supported_candidate_within_declared_bank |
| hold_seed123_epsilon_mixture | charge_gated | unresolved_relative_support |
| hold_seed2026_epsilon_mixture | memory | unresolved_relative_support |
| hold_seed42_epsilon_mixture | charge_gated | unresolved_relative_support |
| lagrange_seed123_epsilon_mixture | charge_gated | supported_candidate_within_declared_bank |
| lagrange_seed2026_epsilon_mixture | charge_gated | unresolved_relative_support |
| lagrange_seed42_epsilon_mixture | charge_gated | unresolved_relative_support |
| ramp_seed123_epsilon_mixture | charge_gated | supported_candidate_within_declared_bank |
| ramp_seed2026_epsilon_mixture | memory | unresolved_relative_support |
| ramp_seed42_epsilon_mixture | charge_gated | supported_candidate_within_declared_bank |

## Outputs

- scientific_and_design_history.csv: posterior probabilities and prospective design weights.
- discovery_decisions.csv: hypothesis, parameter and combined acquisition components, raw family contributions, waveform complexity, and measured outcomes.
- figures/discovery_v7/*_acquisition_decomposition.png: per-generation expected utility and family parameter contributions for each campaign.
- campaign_summary.csv: actual generations, eligible observations, and held-out conclusions.
- heldout_metrics.csv and dkl_response_metrics.csv: reserved predictive checks.
- physical_fronts_600s.csv: learning-only endpoint SOC/deposition fronts.
- candidate_pool_index.jsonl: complete compressed candidate populations and hashes.

LIGHT checks execution. Relative posterior dominance alone does not establish a physical law.

## Internal functional-parameter learning

The four functional families infer their declared onset/zero voltages, rate scales, charge threshold and memory time together with calibration and discrepancy. Predictions and model evidence integrate the full within-family posterior on the declared prior grid.

- `functional_parameter_history.csv`: per-round means, medians, 95% credible intervals, prior bounds and boundary mass.
- `calibration_parameter_history.csv`: calibration and discrepancy summaries marginalized over functional parameters.
- `parameter_resolution_history.csv`: effective sample size and dominant-node diagnostics.
- `functional_parameter_phase_summary.csv` and `figures/parameters/prior_initial_final.png`: prior, initialized and latest means, medians and intervals in declared prior coordinates.
- `figures/parameters`: separate campaign trajectories; no pooling of seed-specific credible intervals.

Finite-grid resolution warnings should be reviewed alongside predictive adequacy. The frozen manuscript transfer and fixed-memory ablation remain historical diagnostics, not tests of all newly learned parameter values.
