# Fixed-grammar mixed-control battery charging: execution report

Run: `20261225T164303Z_four_grammars_v3_full_963890`. Profile: `FULL`.

## Experiment

Each campaign uses one fixed segment representation: holds, ramps, Lagrange polynomials, or endpoint-aware Fourier series. Current and voltage control may alternate, and the entire battery state is carried between segments. No mandatory constant-voltage stage is appended. The target event terminates the proposed program; the executed genotype is exactly restricted to the elapsed time. Raw voltage-controlled commands are capped pointwise at Vmax; current-control response reaching Vmax triggers an explicit physical event. Time to target is reported only when the configured charge-state proxy reaches its target. The proxy is calibrated from negative-electrode mean concentration using fresh-cell endpoint states; it is not a universal full-cell SOC measurement.

The exact physics options, charge-state definition, solver settings and enabled damage mechanisms are recorded in `config.json` and calibration metadata. The plating statistics describe this configured model. Numerical failure and early model termination are separate outcome labels, not damage measurements.

## Accounting

- Evaluation-ledger records: 2904; actual simulator attempts: 2904; cached evaluations: 0.
- Campaign-history records, including reused initial examples: 3456.
- Target-reaching evaluation-ledger records: 1838.
- Proposed candidates logged: 46080; selected proposal rows: 2880.
- Shared initial examples may appear in several campaign histories. The physical simulator-attempt ledger and campaign histories must be distinguished when reporting budget.
- Failure penalties are algorithmic rewards; the physical damage columns retain their measured values or null when unavailable.

## Campaign summary

| Grammar | Method | Seed | Records | Target reached | Best time (min) | Lowest gross deposition (mAh) |
|---|---|---:|---:|---:|---:|---:|
| hold | Random | 42 | 144 | 64 | 17.385 | 21.461 |
| hold | DKL-Random | 42 | 144 | 65 | 17.559 | 21.461 |
| hold | GA | 42 | 144 | 87 | 17.597 | 21.461 |
| hold | DKL-GA | 42 | 144 | 97 | 17.576 | 21.461 |
| hold | GFlowNet | 42 | 144 | 118 | 17.567 | 16.87 |
| hold | DKL-GFlowNet | 42 | 144 | 116 | 17.562 | 15.84 |
| ramp | Random | 42 | 144 | 75 | 17.391 | 21.461 |
| ramp | DKL-Random | 42 | 144 | 81 | 17.373 | 13.581 |
| ramp | GA | 42 | 144 | 100 | 17.486 | 20.79 |
| ramp | DKL-GA | 42 | 144 | 94 | 16.815 | 12.844 |
| ramp | GFlowNet | 42 | 144 | 126 | 17.449 | 16.866 |
| ramp | DKL-GFlowNet | 42 | 144 | 122 | 17.238 | 20.385 |
| lagrange | Random | 42 | 144 | 78 | 17.597 | 21.461 |
| lagrange | DKL-Random | 42 | 144 | 84 | 17.123 | 21.461 |
| lagrange | GA | 42 | 144 | 96 | 17.467 | 21.461 |
| lagrange | DKL-GA | 42 | 144 | 94 | 17.597 | 21.461 |
| lagrange | GFlowNet | 42 | 144 | 127 | 17.359 | 21.461 |
| lagrange | DKL-GFlowNet | 42 | 144 | 130 | 16.916 | 19.12 |
| fourier | Random | 42 | 144 | 68 | 17.312 | 21.461 |
| fourier | DKL-Random | 42 | 144 | 63 | 17.002 | 21.461 |
| fourier | GA | 42 | 144 | 89 | 17.597 | 21.461 |
| fourier | DKL-GA | 42 | 144 | 88 | 17.597 | 20.608 |
| fourier | GFlowNet | 42 | 144 | 108 | 17.42 | 18.528 |
| fourier | DKL-GFlowNet | 42 | 144 | 105 | 17.042 | 21.461 |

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

Violins show newly selected successful physical evaluations, not cumulative archives. Individual points and mean curves are shown, with a violin only for three or more non-identical finite measurements. Completion rates include every selected attempt. Generation-zero comparisons reuse the same physical anchors independently in each method panel; within-family analyses use exactly re-encoded anchors.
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

## Representative observed protocols

Representatives are selected from the pooled observed time–gross-deposition front within each grammar. Fastest, lowest-deposition and balanced choices are deduplicated. Blue backgrounds indicate current control; green backgrounds indicate voltage control.

### hold: fastest (Random)

![hold_Random_42_g008_p003](figures/protocol_hold_Random_42_hold_Random_42_g008_p003.png)

### hold: lowest_plating (DKL-GFlowNet)

![hold_DKL-GFlowNet_42_g017_p080](figures/protocol_hold_DKL-GFlowNet_42_hold_DKL-GFlowNet_42_g017_p080.png)

### hold: balanced (DKL-GFlowNet)

![hold_DKL-GFlowNet_42_g002_p030](figures/protocol_hold_DKL-GFlowNet_42_hold_DKL-GFlowNet_42_g002_p030.png)

### ramp: fastest (DKL-GA)

![ramp_DKL-GA_42_g012_p094](figures/protocol_ramp_DKL-GA_42_ramp_DKL-GA_42_g012_p094.png)

### ramp: lowest_plating (DKL-GA)

![ramp_DKL-GA_42_g002_p011](figures/protocol_ramp_DKL-GA_42_ramp_DKL-GA_42_g002_p011.png)

### ramp: balanced (Random)

![ramp_Random_42_g008_p081](figures/protocol_ramp_Random_42_ramp_Random_42_g008_p081.png)

### lagrange: fastest (DKL-GFlowNet)

![lagrange_DKL-GFlowNet_42_g006_p042](figures/protocol_lagrange_DKL-GFlowNet_42_lagrange_DKL-GFlowNet_42_g006_p042.png)

### lagrange: lowest_plating (DKL-GFlowNet)

![lagrange_DKL-GFlowNet_42_g007_p045](figures/protocol_lagrange_DKL-GFlowNet_42_lagrange_DKL-GFlowNet_42_g007_p045.png)

### lagrange: balanced (DKL-GFlowNet)

![lagrange_DKL-GFlowNet_42_g015_p059](figures/protocol_lagrange_DKL-GFlowNet_42_lagrange_DKL-GFlowNet_42_g015_p059.png)

### fourier: fastest (DKL-Random)

![fourier_DKL-Random_42_g005_p056](figures/protocol_fourier_DKL-Random_42_fourier_DKL-Random_42_g005_p056.png)

### fourier: lowest_plating (GFlowNet)

![fourier_GFlowNet_42_g004_p051](figures/protocol_fourier_GFlowNet_42_fourier_GFlowNet_42_g004_p051.png)

### fourier: balanced (Random)

![fourier_Random_42_g012_p085](figures/protocol_fourier_Random_42_fourier_Random_42_g012_p085.png)

## Interpretation limits

These are best-found protocols under the recorded model, representation, seed and evaluation budget. They do not establish a globally optimal charging waveform. LIGHT runs validate execution and output generation; method comparisons require larger budgets and independent seeds. The DKL selection and fallback counts in generation logs should be checked before interpreting a DKL-labeled campaign as surrogate-guided.

## Replay

Use `config.json`, `protocols.jsonl`, saved trajectories and the source notebook revision to reproduce the calculation. Every unselected proposal remains available for auditing the allocation decision. The checkpoint directory contains the latest recovery data per campaign; saving it does not provide automatic resume or imply that an interrupted run was continued.
