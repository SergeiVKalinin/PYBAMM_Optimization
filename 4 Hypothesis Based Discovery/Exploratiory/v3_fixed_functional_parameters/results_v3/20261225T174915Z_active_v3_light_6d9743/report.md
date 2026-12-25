# Epsilon-mixture active hypothesis discovery

Scientific probabilities are updated only from accepted measured observations. 
Design weights mix those probabilities with a uniform distribution; they guide all four models jointly.

| Campaign | Leader | Assessment |
| --- | --- | --- |
| fourier_seed42_epsilon_mixture | c008 | insufficient_heldout_evidence |
| fourier_seed42_posterior_information | c008 | insufficient_heldout_evidence |
| fourier_seed42_random | c008 | insufficient_heldout_evidence |
| hold_seed42_epsilon_mixture | c008 | insufficient_heldout_evidence |
| hold_seed42_posterior_information | c008 | insufficient_heldout_evidence |
| hold_seed42_random | c008 | insufficient_heldout_evidence |
| lagrange_seed42_epsilon_mixture | c008 | insufficient_heldout_evidence |
| lagrange_seed42_posterior_information | c008 | insufficient_heldout_evidence |
| lagrange_seed42_random | c008 | insufficient_heldout_evidence |
| ramp_seed42_epsilon_mixture | c008 | insufficient_heldout_evidence |
| ramp_seed42_posterior_information | c008 | insufficient_heldout_evidence |
| ramp_seed42_random | c008 | insufficient_heldout_evidence |

## Outputs

- scientific_and_design_history.csv: all scientific probabilities and design weights.
- discovery_decisions.csv: prospective selection, waveform complexity and actual evidence updates.
- heldout_metrics.csv and dkl_response_metrics.csv: reserved predictive checks.
- physical_fronts_600s.csv: learning-only SOC/deposition fronts at the common endpoint.
- candidate_pool_index.jsonl: complete compressed candidate populations and hashes.

LIGHT is an execution check. Relative model dominance alone does not establish physical truth.
