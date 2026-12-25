# Fixed-grammar mixed-control battery charging: execution report

Run: `20261225T154116Z_four_grammars_v3_light_dd1aef`. Profile: `LIGHT`.

## Experiment

Each campaign uses one fixed segment representation: holds, ramps, Lagrange polynomials, or endpoint-aware Fourier series. Current and voltage control may alternate, and the entire battery state is carried between segments. No mandatory constant-voltage stage is appended. The target event terminates the proposed program; the executed genotype is exactly restricted to the elapsed time. Raw voltage-controlled commands are capped pointwise at Vmax; current-control response reaching Vmax triggers an explicit physical event. Time to target is reported only when the configured charge-state proxy reaches its target. The proxy is calibrated from negative-electrode mean concentration using fresh-cell endpoint states; it is not a universal full-cell SOC measurement.

The exact physics options, charge-state definition, solver settings and enabled damage mechanisms are recorded in `config.json` and calibration metadata. The plating statistics describe this configured model. Numerical failure and early model termination are separate outcome labels, not damage measurements.

## Accounting

- Evaluation-ledger records: 156; actual simulator attempts: 156; cached evaluations: 0.
- Campaign-history records, including reused initial examples: 432.
- Target-reaching evaluation-ledger records: 87.
- Proposed candidates logged: 1728; selected proposal rows: 144.
- Shared initial examples may appear in several campaign histories. The physical simulator-attempt ledger and campaign histories must be distinguished when reporting budget.
- Failure penalties are algorithmic rewards; the physical damage columns retain their measured values or null when unavailable.

## Campaign summary

| Grammar | Method | Seed | Records | Target reached | Best time (min) | Lowest gross deposition (mAh) |
|---|---|---:|---:|---:|---:|---:|
| hold | Random | 42 | 18 | 11 | 19.319 | 21.451 |
| hold | DKL-Random | 42 | 18 | 11 | 18.894 | 21.451 |
| hold | GA | 42 | 18 | 11 | 17.608 | 21.451 |
| hold | DKL-GA | 42 | 18 | 13 | 17.608 | 15.641 |
| hold | GFlowNet | 42 | 18 | 12 | 19.319 | 21.451 |
| hold | DKL-GFlowNet | 42 | 18 | 11 | 19.319 | 21.451 |
| ramp | Random | 42 | 18 | 9 | 19.319 | 21.451 |
| ramp | DKL-Random | 42 | 18 | 12 | 19.319 | 21.451 |
| ramp | GA | 42 | 18 | 11 | 19.319 | 21.451 |
| ramp | DKL-GA | 42 | 18 | 12 | 19.319 | 21.451 |
| ramp | GFlowNet | 42 | 18 | 13 | 17.83 | 21.451 |
| ramp | DKL-GFlowNet | 42 | 18 | 14 | 19.319 | 20.159 |
| lagrange | Random | 42 | 18 | 10 | 19.319 | 21.451 |
| lagrange | DKL-Random | 42 | 18 | 10 | 19.319 | 21.451 |
| lagrange | GA | 42 | 18 | 10 | 19.319 | 21.451 |
| lagrange | DKL-GA | 42 | 18 | 11 | 19.319 | 14.649 |
| lagrange | GFlowNet | 42 | 18 | 10 | 19.319 | 21.451 |
| lagrange | DKL-GFlowNet | 42 | 18 | 9 | 17.958 | 21.451 |
| fourier | Random | 42 | 18 | 12 | 19.319 | 21.451 |
| fourier | DKL-Random | 42 | 18 | 10 | 18.309 | 21.451 |
| fourier | GA | 42 | 18 | 14 | 19.319 | 21.451 |
| fourier | DKL-GA | 42 | 18 | 11 | 19.319 | 21.451 |
| fourier | GFlowNet | 42 | 18 | 12 | 19.319 | 21.451 |
| fourier | DKL-GFlowNet | 42 | 18 | 12 | 19.319 | 21.451 |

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

## Representative observed protocols

Representatives are selected from the pooled observed time–gross-deposition front within each grammar. Fastest, lowest-deposition and balanced choices are deduplicated. Blue backgrounds indicate current control; green backgrounds indicate voltage control.

### hold: fastest (GA)

![hold_GA_42_g001_p002](figures/protocol_hold_GA_42_hold_GA_42_g001_p002.png)

### hold: lowest_plating (DKL-GA)

![hold_DKL-GA_42_g002_p006](figures/protocol_hold_DKL-GA_42_hold_DKL-GA_42_g002_p006.png)

### hold: balanced (Random)

![shared_seed42_initial005](figures/protocol_hold_Random_42_shared_seed42_initial005.png)

### ramp: fastest (GFlowNet)

![ramp_GFlowNet_42_g002_p010](figures/protocol_ramp_GFlowNet_42_ramp_GFlowNet_42_g002_p010.png)

### ramp: lowest_plating (DKL-GFlowNet)

![ramp_DKL-GFlowNet_42_g002_p008](figures/protocol_ramp_DKL-GFlowNet_42_ramp_DKL-GFlowNet_42_g002_p008.png)

### ramp: balanced (DKL-GFlowNet)

![ramp_DKL-GFlowNet_42_g003_p002](figures/protocol_ramp_DKL-GFlowNet_42_ramp_DKL-GFlowNet_42_g003_p002.png)

### lagrange: fastest (DKL-GFlowNet)

![lagrange_DKL-GFlowNet_42_g003_p000](figures/protocol_lagrange_DKL-GFlowNet_42_lagrange_DKL-GFlowNet_42_g003_p000.png)

### lagrange: lowest_plating (DKL-GA)

![lagrange_DKL-GA_42_g003_p011](figures/protocol_lagrange_DKL-GA_42_lagrange_DKL-GA_42_g003_p011.png)

### lagrange: balanced (Random)

![shared_seed42_initial005](figures/protocol_lagrange_Random_42_shared_seed42_initial005.png)

### fourier: fastest (DKL-Random)

![fourier_DKL-Random_42_g003_p005](figures/protocol_fourier_DKL-Random_42_fourier_DKL-Random_42_g003_p005.png)

### fourier: lowest_plating (Random)

![shared_seed42_initial000](figures/protocol_fourier_Random_42_shared_seed42_initial000.png)

### fourier: balanced (Random)

![shared_seed42_initial006](figures/protocol_fourier_Random_42_shared_seed42_initial006.png)

## Interpretation limits

These are best-found protocols under the recorded model, representation, seed and evaluation budget. They do not establish a globally optimal charging waveform. LIGHT runs validate execution and output generation; method comparisons require larger budgets and independent seeds. The DKL selection and fallback counts in generation logs should be checked before interpreting a DKL-labeled campaign as surrogate-guided.

## Replay

Use `config.json`, `protocols.jsonl`, saved trajectories and the source notebook revision to reproduce the calculation. Every unselected proposal remains available for auditing the allocation decision. The checkpoint directory contains the latest recovery data per campaign; saving it does not provide automatic resume or imply that an interrupted run was continued.
