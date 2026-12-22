# Fixed-grammar mixed-control battery charging: execution report

Run: `20261222T192843Z_four_grammars_light_1ab5b8`. Profile: `LIGHT`.

## Experiment

Each campaign uses one fixed segment representation: holds, ramps, Lagrange polynomials, or endpoint-aware Fourier series. Current and voltage control may alternate, and the entire battery state is carried between segments. No grammar expansion occurs. Time to target is reported only when the configured charge-state proxy reaches its target. The proxy is calibrated from negative-electrode mean concentration using fresh-cell endpoint states; it is not a universal full-cell SOC measurement.

The exact physics options, charge-state definition, solver settings and enabled damage mechanisms are recorded in `config.json` and calibration metadata. The plating statistics describe this configured model. Numerical failure and early model termination are separate outcome labels, not damage measurements.

## Accounting

- Evaluation-ledger records: 156; actual simulator attempts: 154; cached evaluations: 2.
- Campaign-history records, including reused initial examples: 288.
- Target-reaching evaluation-ledger records: 117.
- Proposed candidates logged: 2304; selected proposal rows: 144.
- Shared initial examples may appear in several campaign histories. The physical simulator-attempt ledger and campaign histories must be distinguished when reporting budget.
- Failure penalties are algorithmic rewards; the physical damage columns retain their measured values or null when unavailable.

## Campaign summary

| Grammar | Method | Seed | Records | Target reached | Best time (min) | Lowest gross deposition (mAh) |
|---|---|---:|---:|---:|---:|---:|
| hold | Random | 42 | 24 | 23 | 17.314 | 20.893 |
| hold | GA | 42 | 24 | 18 | 17.628 | 20.893 |
| hold | DKL-GA | 42 | 24 | 15 | 25.074 | 20.893 |
| ramp | Random | 42 | 24 | 20 | 17.832 | 20.893 |
| ramp | GA | 42 | 24 | 23 | 17.422 | 20.465 |
| ramp | DKL-GA | 42 | 24 | 21 | 25.074 | 20.451 |
| lagrange | Random | 42 | 24 | 20 | 25.074 | 20.893 |
| lagrange | GA | 42 | 24 | 21 | 25.074 | 20.893 |
| lagrange | DKL-GA | 42 | 24 | 19 | 17.564 | 20.893 |
| fourier | Random | 42 | 24 | 19 | 17.687 | 20.893 |
| fourier | GA | 42 | 24 | 21 | 25.074 | 20.465 |
| fourier | DKL-GA | 42 | 24 | 18 | 25.074 | 20.893 |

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

### hold: fastest (Random)

![hold_Random_42_g002_p075](figures/protocol_hold_Random_42_hold_Random_42_g002_p075.png)

### hold: lowest_plating (Random)

![shared_seed42_initial009](figures/protocol_hold_Random_42_shared_seed42_initial009.png)

### hold: balanced (Random)

![shared_seed42_initial003](figures/protocol_hold_Random_42_shared_seed42_initial003.png)

### ramp: fastest (GA)

![ramp_GA_42_g001_p004](figures/protocol_ramp_GA_42_ramp_GA_42_g001_p004.png)

### ramp: lowest_plating (DKL-GA)

![ramp_DKL-GA_42_g001_p028](figures/protocol_ramp_DKL-GA_42_ramp_DKL-GA_42_g001_p028.png)

### ramp: balanced (Random)

![shared_seed42_initial003](figures/protocol_ramp_Random_42_shared_seed42_initial003.png)

### lagrange: fastest (DKL-GA)

![lagrange_DKL-GA_42_g002_p027](figures/protocol_lagrange_DKL-GA_42_lagrange_DKL-GA_42_g002_p027.png)

### lagrange: lowest_plating (Random)

![shared_seed42_initial009](figures/protocol_lagrange_Random_42_shared_seed42_initial009.png)

### lagrange: balanced (Random)

![shared_seed42_initial003](figures/protocol_lagrange_Random_42_shared_seed42_initial003.png)

### fourier: fastest (Random)

![fourier_Random_42_g001_p039](figures/protocol_fourier_Random_42_fourier_Random_42_g001_p039.png)

### fourier: lowest_plating (GA)

![fourier_GA_42_g002_p078](figures/protocol_fourier_GA_42_fourier_GA_42_g002_p078.png)

### fourier: balanced (Random)

![shared_seed42_initial003](figures/protocol_fourier_Random_42_shared_seed42_initial003.png)

## Interpretation limits

These are best-found protocols under the recorded model, representation, seed and evaluation budget. They do not establish a globally optimal charging waveform. LIGHT runs validate execution and output generation; method comparisons require larger budgets and independent seeds. The DKL selection and fallback counts in generation logs should be checked before interpreting a DKL-labeled campaign as surrogate-guided.

## Replay

Use `config.json`, `protocols.jsonl`, saved trajectories and the source notebook revision to reproduce the calculation. Every unselected proposal remains available for auditing the allocation decision. The checkpoint directory contains the latest recovery data per campaign; saving it does not provide automatic resume or imply that an interrupted run was continued.
