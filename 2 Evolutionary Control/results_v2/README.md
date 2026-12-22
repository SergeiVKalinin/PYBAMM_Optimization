# V2 LIGHT execution results

- [V2 source notebook](../Evolutionary_Grammar_Search_V2.ipynb)
- [Execution report](20261222T221119Z_four_grammars_v2_light_2c9504/report.md)
- [Execution audit](20261222T221119Z_four_grammars_v2_light_2c9504/validation/execution_audit.json)
- [Physical and genetic validation](20261222T221119Z_four_grammars_v2_light_2c9504/validation/physics_and_genetics.json)
- [Executed notebook](20261222T221119Z_four_grammars_v2_light_2c9504/executed_light.ipynb)
- [Complete run folder](20261222T221119Z_four_grammars_v2_light_2c9504/)

Completed 12 campaigns, 21 code cells, 2304 proposals and 156 actual candidate simulations. Target reached in 100; outcomes: {'target_reached': 100, 'horizon_exhausted': 14, 'numerical_failure': 39, 'voltage_ceiling_reached': 3}.

The configurable 180-minute horizon and applied 5 V ceiling were verified across the run. A separate CV voltage gene is included in every proposal; numerical or model-event failures are retained, not converted to successful charges. This is a simulation-only LIGHT exploration, not validated cell charging guidance.

## V2 FULL execution results

- [Complete FULL run](20261222T222124Z_four_grammars_v2_full_a38f89/)
- [Execution report](20261222T222124Z_four_grammars_v2_full_a38f89/report.md)
- [Execution audit](20261222T222124Z_four_grammars_v2_full_a38f89/validation/execution_audit.json)
- [Executed FULL notebook](20261222T222124Z_four_grammars_v2_full_a38f89/executed_full.ipynb)
- [CV completion diagnostics](20261222T222124Z_four_grammars_v2_full_a38f89/figures/finish_diagnostics.png)
- [Complete proposal JSONL (gzip)](20261222T222124Z_four_grammars_v2_full_a38f89/proposals.jsonl.gz) and [CSV (gzip)](20261222T222124Z_four_grammars_v2_full_a38f89/proposals.csv.gz)

FULL: 12 campaigns, 240 generation batches, 23,040 proposals, 1,464 candidate simulations, 975 target-reaching outcomes. All 80 DKL batches active. The independent campaigns were executed in parallel using the original V2 scientific code and common initial library. The full audit verified the 180-minute duration and 5 V ceiling. The two large proposal ledgers are stored losslessly compressed; their original SHA-256 checksums and restoration instructions are in the run folder.
