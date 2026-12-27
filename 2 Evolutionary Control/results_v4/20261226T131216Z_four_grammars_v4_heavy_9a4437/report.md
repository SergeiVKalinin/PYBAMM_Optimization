# Fixed-grammar mixed-control battery charging: execution report

Run: `20261226T131216Z_four_grammars_v4_heavy_9a4437`. Profile: `HEAVY`.

## Experiment

Each campaign uses one fixed segment representation: holds, ramps, Lagrange polynomials, or endpoint-aware Fourier series. Current and voltage control may alternate, and the entire battery state is carried between segments. No mandatory constant-voltage stage is appended. The target event terminates the proposed program; the executed genotype is exactly restricted to the elapsed time. Raw voltage-controlled commands are capped pointwise at Vmax; current-control response reaching Vmax triggers an explicit physical event. Time to target is reported only when the configured charge-state proxy reaches its target. The proxy is calibrated from negative-electrode mean concentration using fresh-cell endpoint states; it is not a universal full-cell SOC measurement.

The exact physics options, charge-state definition, solver settings and enabled damage mechanisms are recorded in `config.json` and calibration metadata. The plating statistics describe this configured model. Numerical failure and early model termination are separate outcome labels, not damage measurements.

## Initialization

Strategy: `diverse`. See [physical initial outcomes](initialization_metrics.csv) and [archetype summary](initialization_summary.csv).
For diverse initialization, the continuous reference trajectories are encoded exactly in ramp, Lagrange and Fourier; hold staircases are independently evaluated and their normalized approximation error is recorded.

## Accounting

- Evaluation-ledger records: 17424; actual simulator attempts: 17424; cached evaluations: 0.
- Campaign-history records, including reused initial examples: 19008.
- Target-reaching evaluation-ledger records: 10538.
- Proposed candidates logged: 276480; selected proposal rows: 17280.
- Initial examples may appear in several campaign histories. Diverse initialization assigns independently evaluated hold staircases and linearly encoded continuous anchors. The physical simulator-attempt ledger and campaign histories must be distinguished when reporting budget.
- Failure penalties are algorithmic rewards; the physical damage columns retain their measured values or null when unavailable.

## Campaign summary

| Grammar | Method | Seed | Records | Target reached | Best time (min) | Lowest gross deposition (mAh) |
|---|---|---:|---:|---:|---:|---:|
| hold | Random | 42 | 264 | 104 | 17.652 | 20.775 |
| hold | DKL-Random | 42 | 264 | 122 | 17.195 | 29.173 |
| hold | GA | 42 | 264 | 167 | 17.569 | 19.385 |
| hold | DKL-GA | 42 | 264 | 169 | 17.556 | 21.043 |
| hold | GFlowNet | 42 | 264 | 230 | 17.556 | 16.922 |
| hold | DKL-GFlowNet | 42 | 264 | 219 | 17.235 | 16.839 |
| ramp | Random | 42 | 264 | 130 | 17.113 | 13.095 |
| ramp | DKL-Random | 42 | 264 | 133 | 16.912 | 15.764 |
| ramp | GA | 42 | 264 | 168 | 17.259 | 25.082 |
| ramp | DKL-GA | 42 | 264 | 174 | 17.476 | 19.656 |
| ramp | GFlowNet | 42 | 264 | 218 | 17.228 | 13.184 |
| ramp | DKL-GFlowNet | 42 | 264 | 225 | 17.131 | 12.152 |
| lagrange | Random | 42 | 264 | 113 | 17.167 | 30.145 |
| lagrange | DKL-Random | 42 | 264 | 156 | 17.121 | 30.145 |
| lagrange | GA | 42 | 264 | 154 | 17.544 | 19.477 |
| lagrange | DKL-GA | 42 | 264 | 159 | 17.759 | 19.477 |
| lagrange | GFlowNet | 42 | 264 | 225 | 17.299 | 30.145 |
| lagrange | DKL-GFlowNet | 42 | 264 | 233 | 17.478 | 28.689 |
| fourier | Random | 42 | 264 | 71 | 17.382 | 30.145 |
| fourier | DKL-Random | 42 | 264 | 104 | 17.475 | 27.31 |
| fourier | GA | 42 | 264 | 134 | 17.833 | 25.857 |
| fourier | DKL-GA | 42 | 264 | 161 | 17.833 | 23.102 |
| fourier | GFlowNet | 42 | 264 | 154 | 17.221 | 23.077 |
| fourier | DKL-GFlowNet | 42 | 264 | 149 | 17.483 | 30.145 |
| hold | Random | 12345 | 264 | 100 | 17.414 | 27.364 |
| hold | DKL-Random | 12345 | 264 | 113 | 17.532 | 19.896 |
| hold | GA | 12345 | 264 | 147 | 17.588 | 24.302 |
| hold | DKL-GA | 12345 | 264 | 143 | 17.483 | 19.491 |
| hold | GFlowNet | 12345 | 264 | 229 | 17.559 | 26.179 |
| hold | DKL-GFlowNet | 12345 | 264 | 223 | 17.562 | 14.925 |
| ramp | Random | 12345 | 264 | 128 | 17.322 | 14.677 |
| ramp | DKL-Random | 12345 | 264 | 131 | 17.146 | 22.652 |
| ramp | GA | 12345 | 264 | 168 | 17.078 | 25.618 |
| ramp | DKL-GA | 12345 | 264 | 170 | 17.682 | 24.245 |
| ramp | GFlowNet | 12345 | 264 | 222 | 17.27 | 14.208 |
| ramp | DKL-GFlowNet | 12345 | 264 | 217 | 17.034 | 15.38 |
| lagrange | Random | 12345 | 264 | 112 | 17.687 | 28.907 |
| lagrange | DKL-Random | 12345 | 264 | 137 | 17.67 | 28.907 |
| lagrange | GA | 12345 | 264 | 167 | 17.542 | 26.035 |
| lagrange | DKL-GA | 12345 | 264 | 165 | 17.687 | 23.235 |
| lagrange | GFlowNet | 12345 | 264 | 224 | 17.061 | 28.907 |
| lagrange | DKL-GFlowNet | 12345 | 264 | 219 | 17.053 | 28.907 |
| fourier | Random | 12345 | 264 | 73 | 17.687 | 28.907 |
| fourier | DKL-Random | 12345 | 264 | 100 | 17.687 | 28.907 |
| fourier | GA | 12345 | 264 | 140 | 17.687 | 23.289 |
| fourier | DKL-GA | 12345 | 264 | 168 | 17.396 | 23.767 |
| fourier | GFlowNet | 12345 | 264 | 167 | 17.051 | 18.36 |
| fourier | DKL-GFlowNet | 12345 | 264 | 161 | 17.096 | 24.405 |
| hold | Random | 67890 | 264 | 95 | 17.534 | 24.063 |
| hold | DKL-Random | 67890 | 264 | 109 | 17.48 | 17.113 |
| hold | GA | 67890 | 264 | 154 | 17.578 | 23.133 |
| hold | DKL-GA | 67890 | 264 | 159 | 17.451 | 16.462 |
| hold | GFlowNet | 67890 | 264 | 219 | 17.557 | 27.478 |
| hold | DKL-GFlowNet | 67890 | 264 | 231 | 17.557 | 18.819 |
| ramp | Random | 67890 | 264 | 131 | 16.862 | 18.029 |
| ramp | DKL-Random | 67890 | 264 | 134 | 16.95 | 16.71 |
| ramp | GA | 67890 | 264 | 157 | 17.856 | 20.711 |
| ramp | DKL-GA | 67890 | 264 | 178 | 17.149 | 20.67 |
| ramp | GFlowNet | 67890 | 264 | 212 | 16.903 | 16.182 |
| ramp | DKL-GFlowNet | 67890 | 264 | 219 | 17.373 | 13.722 |
| lagrange | Random | 67890 | 264 | 121 | 17.856 | 31.419 |
| lagrange | DKL-Random | 67890 | 264 | 142 | 17.459 | 30.612 |
| lagrange | GA | 67890 | 264 | 150 | 17.856 | 31.419 |
| lagrange | DKL-GA | 67890 | 264 | 158 | 17.856 | 20.648 |
| lagrange | GFlowNet | 67890 | 264 | 222 | 17.093 | 31.419 |
| lagrange | DKL-GFlowNet | 67890 | 264 | 224 | 17.252 | 26.825 |
| fourier | Random | 67890 | 264 | 91 | 17.076 | 31.419 |
| fourier | DKL-Random | 67890 | 264 | 102 | 17.482 | 22.731 |
| fourier | GA | 67890 | 264 | 159 | 17.821 | 22.311 |
| fourier | DKL-GA | 67890 | 264 | 174 | 17.856 | 23.601 |
| fourier | GFlowNet | 67890 | 264 | 178 | 17.008 | 29.487 |
| fourier | DKL-GFlowNet | 67890 | 264 | 183 | 17.191 | 26.436 |

Minimum time and minimum deposition can belong to different protocols. Their trade-off is shown on the Pareto plots.

## Diagnostics

### Pareto fronts

![Pareto fronts](figures/pareto_fronts.png)

### Search progress

![Search progress](figures/search_progress.png)

### Evaluation outcomes

![Evaluation outcomes](figures/evaluation_outcomes.png)

### Candidate distributions

![Candidate distributions](figures/candidate_distributions.png)

### Latent space

![Latent space](figures/latent_space.png)

### Grammar usage

![Grammar usage](figures/grammar_usage.png)

## Generation-resolved outcomes and waveform complexity

Violins show newly selected successful physical evaluations, not cumulative archives. Individual points and mean curves are shown, with a violin only for three or more non-identical finite measurements. Completion rates include every selected attempt. Generation-zero pooled comparisons count each physical anchor once per method; each grammar uses its assigned physical anchor group, with exact re-encoding where shared.
Proposed and executed segment/shape-coefficient counts are compared on the same successful cohorts. Coefficient counts exclude duration and phase parameters. Effective Lagrange degree and active Fourier harmonic pairs are post-hoc shape diagnostics at a 1% tolerance, not evolvable order. Fourier phase span is tracked separately.

Numerical tables: [generation metrics](generation_metrics.csv), [physical waveform complexity](waveform_complexity.csv), [initial encodings](initial_grammar_complexity.csv), [definitions](generation_analysis.json).

### All time min violins

![All time min violins](figures/generation_analysis/all_time_min_violins.png)

### All gross mah violins

![All gross mah violins](figures/generation_analysis/all_gross_mAh_violins.png)

- [All peak mah violins](figures/generation_analysis/all_peak_mAh_violins.png)
- [All dead mah violins](figures/generation_analysis/all_dead_mAh_violins.png)
- [All exposure mah min violins](figures/generation_analysis/all_exposure_mAh_min_violins.png)
### All segment complexity

![All segment complexity](figures/generation_analysis/all_segment_complexity.png)

- [All segment distributions](figures/generation_analysis/all_segment_distributions.png)
- [Hold time min violins](figures/generation_analysis/hold_time_min_violins.png)
- [Hold gross mah violins](figures/generation_analysis/hold_gross_mAh_violins.png)
- [Hold peak mah violins](figures/generation_analysis/hold_peak_mAh_violins.png)
- [Hold dead mah violins](figures/generation_analysis/hold_dead_mAh_violins.png)
- [Hold exposure mah min violins](figures/generation_analysis/hold_exposure_mAh_min_violins.png)
- [Hold segment complexity](figures/generation_analysis/hold_segment_complexity.png)
- [Hold segment distributions](figures/generation_analysis/hold_segment_distributions.png)
- [Ramp time min violins](figures/generation_analysis/ramp_time_min_violins.png)
- [Ramp gross mah violins](figures/generation_analysis/ramp_gross_mAh_violins.png)
- [Ramp peak mah violins](figures/generation_analysis/ramp_peak_mAh_violins.png)
- [Ramp dead mah violins](figures/generation_analysis/ramp_dead_mAh_violins.png)
- [Ramp exposure mah min violins](figures/generation_analysis/ramp_exposure_mAh_min_violins.png)
- [Ramp segment complexity](figures/generation_analysis/ramp_segment_complexity.png)
- [Ramp segment distributions](figures/generation_analysis/ramp_segment_distributions.png)
- [Lagrange time min violins](figures/generation_analysis/lagrange_time_min_violins.png)
- [Lagrange gross mah violins](figures/generation_analysis/lagrange_gross_mAh_violins.png)
- [Lagrange peak mah violins](figures/generation_analysis/lagrange_peak_mAh_violins.png)
- [Lagrange dead mah violins](figures/generation_analysis/lagrange_dead_mAh_violins.png)
- [Lagrange exposure mah min violins](figures/generation_analysis/lagrange_exposure_mAh_min_violins.png)
- [Lagrange segment complexity](figures/generation_analysis/lagrange_segment_complexity.png)
- [Lagrange segment distributions](figures/generation_analysis/lagrange_segment_distributions.png)
- [Fourier time min violins](figures/generation_analysis/fourier_time_min_violins.png)
- [Fourier gross mah violins](figures/generation_analysis/fourier_gross_mAh_violins.png)
- [Fourier peak mah violins](figures/generation_analysis/fourier_peak_mAh_violins.png)
- [Fourier dead mah violins](figures/generation_analysis/fourier_dead_mAh_violins.png)
- [Fourier exposure mah min violins](figures/generation_analysis/fourier_exposure_mAh_min_violins.png)
- [Fourier segment complexity](figures/generation_analysis/fourier_segment_complexity.png)
- [Fourier segment distributions](figures/generation_analysis/fourier_segment_distributions.png)
### Completion rates

![Completion rates](figures/generation_analysis/completion_rates.png)

### Lagrange coefficient counts

![Lagrange coefficient counts](figures/generation_analysis/lagrange_coefficient_counts.png)

- [Lagrange active shape complexity](figures/generation_analysis/lagrange_active_shape_complexity.png)
### Fourier coefficient counts

![Fourier coefficient counts](figures/generation_analysis/fourier_coefficient_counts.png)

- [Fourier active shape complexity](figures/generation_analysis/fourier_active_shape_complexity.png)
- [Complexity vs time min](figures/generation_analysis/complexity_vs_time_min.png)
- [Complexity vs gross mah](figures/generation_analysis/complexity_vs_gross_mAh.png)
- [Complexity vs peak mah](figures/generation_analysis/complexity_vs_peak_mAh.png)
- [Complexity vs dead mah](figures/generation_analysis/complexity_vs_dead_mAh.png)
- [Complexity vs exposure mah min](figures/generation_analysis/complexity_vs_exposure_mAh_min.png)

## Seed-blocked statistical and additional physical analysis

Seed-level trajectories, seed means/ranges and SDs, paired seed differences, time-budget attainment and archive membership are descriptive. Adaptive candidate rows are not independent replicates. The pooled generation HV averages grammar HVs, while pooled final archive HV uses the union. Conditional successful-cohort statistics exclude failed cases; all attempts enter completion rates.
Additional physical diagnostics measure the sampled response and integrated within-segment threshold excursions, charge/energy, control-mode time, variation and deposition by mode. Diagnostic thresholds are not new constraints. Diagnostic-only best-found fronts are a separate post-hoc subset; the original four fronts remain unchanged.

Tables: [physics_metrics.csv](physics_metrics.csv), [physics_generation_by_seed.csv](physics_generation_by_seed.csv), [seed_generation_benchmark.csv](seed_generation_benchmark.csv), [seed_generation_aggregate.csv](seed_generation_aggregate.csv), [seed_final_generation.csv](seed_final_generation.csv), [seed_early_late.csv](seed_early_late.csv), [seed_final_archive.csv](seed_final_archive.csv), [seed_final_archive_aggregate.csv](seed_final_archive_aggregate.csv), [seed_early_late_changes.csv](seed_early_late_changes.csv), [diagnostic_pareto_membership.csv](diagnostic_pareto_membership.csv), [paired_seed_contrasts.csv](paired_seed_contrasts.csv), [seed_time_budget_attainment.csv](seed_time_budget_attainment.csv), [time_budget_attainment_summary.csv](time_budget_attainment_summary.csv), [pareto_complexity_physics.csv](pareto_complexity_physics.csv), [dkl_prequential_by_seed_generation.csv](dkl_prequential_by_seed_generation.csv), [physics_spearman_by_seed.csv](physics_spearman_by_seed.csv), [extended_analysis.json](extended_analysis.json)

- [All seed outcomes](figures/extended_analysis/all_seed_outcomes.png)
- [All seed hypervolume](figures/extended_analysis/all_seed_hypervolume.png)
- [Hold seed outcomes](figures/extended_analysis/hold_seed_outcomes.png)
- [Hold seed hypervolume](figures/extended_analysis/hold_seed_hypervolume.png)
- [Ramp seed outcomes](figures/extended_analysis/ramp_seed_outcomes.png)
- [Ramp seed hypervolume](figures/extended_analysis/ramp_seed_hypervolume.png)
- [Lagrange seed outcomes](figures/extended_analysis/lagrange_seed_outcomes.png)
- [Lagrange seed hypervolume](figures/extended_analysis/lagrange_seed_hypervolume.png)
- [Fourier seed outcomes](figures/extended_analysis/fourier_seed_outcomes.png)
- [Fourier seed hypervolume](figures/extended_analysis/fourier_seed_hypervolume.png)
- [Wall time hypervolume](figures/extended_analysis/wall_time_hypervolume.png)
- [All physics evolution](figures/extended_analysis/all_physics_evolution.png)
- [Hold physics evolution](figures/extended_analysis/hold_physics_evolution.png)
- [Ramp physics evolution](figures/extended_analysis/ramp_physics_evolution.png)
- [Lagrange physics evolution](figures/extended_analysis/lagrange_physics_evolution.png)
- [Fourier physics evolution](figures/extended_analysis/fourier_physics_evolution.png)
- [Mode resolved physics](figures/extended_analysis/mode_resolved_physics.png)
- [Lagrange seed shape complexity](figures/extended_analysis/lagrange_seed_shape_complexity.png)
- [Fourier seed shape complexity](figures/extended_analysis/fourier_seed_shape_complexity.png)
- [Seed time budget damage](figures/extended_analysis/seed_time_budget_damage.png)
- [Seed time budget attainment](figures/extended_analysis/seed_time_budget_attainment.png)
- [Physical damage scatter](figures/extended_analysis/physical_damage_scatter.png)
- [Damage metric redundancy](figures/extended_analysis/damage_metric_redundancy.png)

## Representative observed protocols

Representatives are selected from the pooled observed time–gross-deposition front within each grammar. Fastest, lowest-deposition and balanced choices are deduplicated. Blue backgrounds indicate current control; green backgrounds indicate voltage control.

### hold: fastest (DKL-Random)

![hold_DKL-Random_42_g022_p034](figures/protocol_hold_DKL-Random_42_hold_DKL-Random_42_g022_p034.png)

### hold: lowest_plating (DKL-GFlowNet)

![hold_DKL-GFlowNet_12345_g003_p051](figures/protocol_hold_DKL-GFlowNet_12345_hold_DKL-GFlowNet_12345_g003_p051.png)

### hold: balanced (GA)

![hold_GA_12345_g013_p008](figures/protocol_hold_GA_12345_hold_GA_12345_g013_p008.png)

### ramp: fastest (Random)

![ramp_Random_67890_g015_p046](figures/protocol_ramp_Random_67890_ramp_Random_67890_g015_p046.png)

### ramp: lowest_plating (DKL-GFlowNet)

![ramp_DKL-GFlowNet_42_g017_p004](figures/protocol_ramp_DKL-GFlowNet_42_ramp_DKL-GFlowNet_42_g017_p004.png)

### ramp: balanced (Random)

![ramp_Random_12345_g011_p061](figures/protocol_ramp_Random_12345_ramp_Random_12345_g011_p061.png)

### lagrange: fastest (DKL-GFlowNet)

![lagrange_DKL-GFlowNet_12345_g011_p046](figures/protocol_lagrange_DKL-GFlowNet_12345_lagrange_DKL-GFlowNet_12345_g011_p046.png)

### lagrange: lowest_plating (GA)

![lagrange_GA_42_g001_p028](figures/protocol_lagrange_GA_42_lagrange_GA_42_g001_p028.png)

### lagrange: balanced (DKL-Random)

![lagrange_DKL-Random_67890_g012_p087](figures/protocol_lagrange_DKL-Random_67890_lagrange_DKL-Random_67890_g012_p087.png)

### fourier: fastest (GFlowNet)

![fourier_GFlowNet_67890_g004_p025](figures/protocol_fourier_GFlowNet_67890_fourier_GFlowNet_67890_g004_p025.png)

### fourier: lowest_plating (GFlowNet)

![fourier_GFlowNet_12345_g021_p026](figures/protocol_fourier_GFlowNet_12345_fourier_GFlowNet_12345_g021_p026.png)

### fourier: balanced (GFlowNet)

![fourier_GFlowNet_42_g040_p053](figures/protocol_fourier_GFlowNet_42_fourier_GFlowNet_42_g040_p053.png)

## Interpretation limits

These are best-found protocols under the recorded model, representation, seed and evaluation budget. They do not establish a globally optimal charging waveform. LIGHT runs validate execution and output generation; method comparisons require larger budgets and independent seeds. The DKL selection and fallback counts in generation logs should be checked before interpreting a DKL-labeled campaign as surrogate-guided.

## Replay

Use `config.json`, `protocols.jsonl`, saved trajectories and the source notebook revision to reproduce the calculation. Every unselected proposal remains available for auditing the allocation decision. The checkpoint directory contains the latest recovery data per campaign; V4 also preserves immutable bundles after each completed campaign and anchor group, enabling exact campaign-boundary restart from the verified GitHub index; incomplete campaigns restart from their beginning.
