# Fixed-grammar mixed-control battery charging: execution report

Run: `20261222T221119Z_four_grammars_v2_light_2c9504`. Profile: `LIGHT`.

## Experiment

Each campaign uses one fixed segment representation: holds, ramps, Lagrange polynomials, or endpoint-aware Fourier series. Current and voltage control may alternate, and the entire battery state is carried between segments. Every protocol appends a constant-voltage finishing stage with independently evolved voltage and the remaining time budget. Raw voltage-controlled commands are capped pointwise at Vmax; current-control response reaching Vmax triggers an explicit physical event. Time to target is reported only when the configured charge-state proxy reaches its target. The proxy is calibrated from negative-electrode mean concentration using fresh-cell endpoint states; it is not a universal full-cell SOC measurement.

The exact physics options, charge-state definition, solver settings and enabled damage mechanisms are recorded in `config.json` and calibration metadata. The plating statistics describe this configured model. Numerical failure and early model termination are separate outcome labels, not damage measurements.

## Accounting

- Evaluation-ledger records: 156; actual simulator attempts: 156; cached evaluations: 0.
- Campaign-history records, including reused initial examples: 288.
- Target-reaching evaluation-ledger records: 100.
- Proposed candidates logged: 2304; selected proposal rows: 144.
- Shared initial examples may appear in several campaign histories. The physical simulator-attempt ledger and campaign histories must be distinguished when reporting budget.
- Failure penalties are algorithmic rewards; the physical damage columns retain their measured values or null when unavailable.

## Campaign summary

| Grammar | Method | Seed | Records | Target reached | Best time (min) | Lowest gross deposition (mAh) |
|---|---|---:|---:|---:|---:|---:|
| hold | Random | 42 | 24 | 14 | 18.881 | 20.893 |
| hold | GA | 42 | 24 | 18 | 25.074 | 20.893 |
| hold | DKL-GA | 42 | 24 | 17 | 21.251 | 20.345 |
| ramp | Random | 42 | 24 | 18 | 17.221 | 20.893 |
| ramp | GA | 42 | 24 | 16 | 25.074 | 20.247 |
| ramp | DKL-GA | 42 | 24 | 18 | 21.058 | 20.893 |
| lagrange | Random | 42 | 24 | 18 | 18.378 | 20.893 |
| lagrange | GA | 42 | 24 | 15 | 17.409 | 20.893 |
| lagrange | DKL-GA | 42 | 24 | 16 | 21.35 | 20.893 |
| fourier | Random | 42 | 24 | 15 | 21.163 | 20.893 |
| fourier | GA | 42 | 24 | 19 | 22.082 | 20.893 |
| fourier | DKL-GA | 42 | 24 | 15 | 19.804 | 20.893 |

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

Representatives are selected from the pooled observed time–gross-deposition front within each grammar. Fastest, lowest-deposition and balanced choices are deduplicated. Blue backgrounds indicate current control; green backgrounds indicate voltage control; amber overlay marks the CV finish.

### hold: fastest (Random)

![hold_Random_42_g002_p066](figures/protocol_hold_Random_42_hold_Random_42_g002_p066.png)

### hold: lowest_plating (DKL-GA)

![hold_DKL-GA_42_g002_p007](figures/protocol_hold_DKL-GA_42_hold_DKL-GA_42_g002_p007.png)

### hold: balanced (Random)

![shared_seed42_initial003](figures/protocol_hold_Random_42_shared_seed42_initial003.png)

### ramp: fastest (Random)

![ramp_Random_42_g001_p077](figures/protocol_ramp_Random_42_ramp_Random_42_g001_p077.png)

### ramp: lowest_plating (GA)

![ramp_GA_42_g001_p015](figures/protocol_ramp_GA_42_ramp_GA_42_g001_p015.png)

### ramp: balanced (Random)

![ramp_Random_42_g002_p029](figures/protocol_ramp_Random_42_ramp_Random_42_g002_p029.png)

### lagrange: fastest (GA)

![lagrange_GA_42_g002_p035](figures/protocol_lagrange_GA_42_lagrange_GA_42_g002_p035.png)

### lagrange: lowest_plating (Random)

![shared_seed42_initial009](figures/protocol_lagrange_Random_42_shared_seed42_initial009.png)

### lagrange: balanced (GA)

![lagrange_GA_42_g001_p058](figures/protocol_lagrange_GA_42_lagrange_GA_42_g001_p058.png)

### fourier: fastest (DKL-GA)

![fourier_DKL-GA_42_g002_p052](figures/protocol_fourier_DKL-GA_42_fourier_DKL-GA_42_g002_p052.png)

### fourier: lowest_plating (Random)

![shared_seed42_initial009](figures/protocol_fourier_Random_42_shared_seed42_initial009.png)

### fourier: balanced (Random)

![fourier_Random_42_g001_p082](figures/protocol_fourier_Random_42_fourier_Random_42_g001_p082.png)

## Interpretation limits

These are best-found protocols under the recorded model, representation, seed and evaluation budget. They do not establish a globally optimal charging waveform. LIGHT runs validate execution and output generation; method comparisons require larger budgets and independent seeds. The DKL selection and fallback counts in generation logs should be checked before interpreting a DKL-labeled campaign as surrogate-guided.

## Replay

Use `config.json`, `protocols.jsonl`, saved trajectories and the source notebook revision to reproduce the calculation. Every unselected proposal remains available for auditing the allocation decision. The checkpoint directory contains the latest recovery data per campaign; saving it does not provide automatic resume or imply that an interrupted run was continued.
