# Direct sampled waveform evolution — execution report

Physical attempts: 80. Initial shared anchors: 32 (21 target-reaching). Target-reaching total: 44.
Only target-reaching attempts enter the four independent time–damage fronts. The initial population is shared, not physically repeated. Generation plots use newly evaluated cohorts; initial anchors appear logically in each method panel.
The realized prefix terminates at the calibrated 80% SOC event and includes the exact off-grid endpoint. Command values and block modes are evolved directly; the simulator linearly interpolates within each same-mode block.
V2 retains ceil(20% of each failed cohort) as active parents; all failed evaluations remain in the surrogate and physical ledger. GFlowNet uses grouped multiscale masks and local/large reconstruction; lambda variants use matched physical budgets.
Selected candidate budgets are matched by method. Short LIGHT results are descriptive; they do not establish an algorithm ranking or experimental safety.

## Figures
- [pareto_fronts](figures/pareto_fronts.png)
- [hypervolume_by_generation](figures/hypervolume_by_generation.png)
- [time_min_by_generation](figures/time_min_by_generation.png)
- [gross_mAh_by_generation](figures/gross_mAh_by_generation.png)
- [peak_mAh_by_generation](figures/peak_mAh_by_generation.png)
- [dead_mAh_by_generation](figures/dead_mAh_by_generation.png)
- [exposure_mAh_min_by_generation](figures/exposure_mAh_min_by_generation.png)
- [executed_control_points_by_generation](figures/executed_control_points_by_generation.png)
- [executed_mode_blocks_by_generation](figures/executed_mode_blocks_by_generation.png)
- [executed_TV_I_A_by_generation](figures/executed_TV_I_A_by_generation.png)
- [executed_TV_V_V_by_generation](figures/executed_TV_V_V_by_generation.png)
- [executed_extrema_by_generation](figures/executed_extrema_by_generation.png)
- [completion_by_generation](figures/completion_by_generation.png)
- [operator_coverage](figures/operator_coverage.png)
- [candidate_distributions](figures/candidate_distributions.png)
- [latent_space](figures/latent_space.png)
- [truncation_diagnostics](figures/truncation_diagnostics.png)
- [protocol_shared_seed42_direct_initial002](figures/protocol_shared_seed42_direct_initial002.png)
- [program_direct_shared_seed42_direct_initial002](figures/program_direct_shared_seed42_direct_initial002.png)
- [protocol_shared_seed42_direct_initial006](figures/protocol_shared_seed42_direct_initial006.png)
- [program_direct_shared_seed42_direct_initial006](figures/program_direct_shared_seed42_direct_initial006.png)
- [protocol_shared_seed42_direct_initial008](figures/protocol_shared_seed42_direct_initial008.png)
- [program_direct_shared_seed42_direct_initial008](figures/program_direct_shared_seed42_direct_initial008.png)
- [pareto_gallery_gross_mAh](figures/pareto_gallery_gross_mAh.png)
- [pareto_gallery_peak_mAh](figures/pareto_gallery_peak_mAh.png)
- [pareto_gallery_dead_mAh](figures/pareto_gallery_dead_mAh.png)
- [pareto_gallery_exposure_mAh_min](figures/pareto_gallery_exposure_mAh_min.png)
- [failed_retention](figures/failed_retention.png)
- [flow_training](figures/flow_training.png)
- [flow_reconstruction_locations](figures/flow_reconstruction_locations.png)

## Data
- [Method/seed summary](algorithm_summary.csv)
- [Generation metrics](generation_metrics.csv)
- [Waveform complexity](waveform_complexity.csv)
- [Initialization](initialization_metrics.csv)
- [Operator coverage](operator_counts.csv)
- [Pareto memberships](pareto_protocols.csv)
- [Physics](physics_metrics.csv)
- [Budget attainment](time_budget_attainment.csv)