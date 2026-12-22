# 4 Hypothesis Based Discovery

## Active notebook

**[Open Active_Hypothesis_GA_DKL.ipynb in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL.ipynb)**

[View the notebook on GitHub](Active_Hypothesis_GA_DKL.ipynb)

The genetic algorithm generates waveforms freely within the chosen fixed grammar. A shared deep-kernel-learning model forecasts physical response and validity. Candidates are selected by expected information about which of four waveform–damage hypotheses predicts adequately. No other waveform functional is required to remain constant, and charging time or low damage is not the evolutionary reward.

### Run it

1. Open the Colab link and edit the first configuration cell.
2. Start with `RUN_PROFILE = "LIGHT"`, `GRAMMARS = ["hold"]`, and `HYPOTHESIS_FOCUS = "global"`.
3. For automatic GitHub saving, add a Colab secret named `GITHUB_TOKEN`. Give the token access to this repository with **Contents: read and write**, and enable notebook access to the secret.
4. Select **Runtime → Run all**. The notebook embeds its implementation and installs missing compatible dependencies; it does not fetch earlier notebooks or data.
5. Inspect the printed publication status and results link. Change only `RUN_PROFILE` to `"FULL"` for the larger campaign, or select additional grammars/seeds explicitly.

If setup upgrades a numerical package already imported in the runtime, restart once and Run all again. PyBaMM is pinned to the tested **26.3.0** version. The remaining package versions are recorded in `environment.json`.

### LIGHT and FULL

The budgets below are **per grammar and search seed**. The default is one hold-grammar campaign and seed 42.

| Setting | LIGHT | FULL |
|---|---:|---:|
| Initial physical programs | 12 | 32 |
| Sequential adaptive selections | 4 | 80 |
| Held-out programs | 4 | 16 |
| Candidate evaluations, upper bound | **20** | **128** |
| Separate SOC-reference calibration solves | 2 per execution | 2 per execution |
| GA population | 48 | 128 |
| GA generations per selection | 3 | 5 |
| DKL optimization steps per fit | 40 | 80 |
| Response forecast draws per candidate | 4 | 8 |
| Information Monte Carlo samples | 48 | 96 |
| Physical mesh points | 10 | 20 |
| Saved solver sampling period | 5 s | 2 s |
| GitHub checkpoint interval | 4 observations | 10 observations |

Both profiles perform real PyBaMM simulations and actual DKL training. LIGHT verifies the connected inference/search/persistence workflow; its sample is too small to establish a physical law. FULL uses the same algorithm. Selecting all four grammars multiplies the candidate budget by four; additional seeds multiply it again. Equivalent-command caching can reduce physical calls. Search seeds are not independent draws from a cell population.

## Scientific setup

The default diagnostic probe has a scheduled duration of **600 seconds**, starts at **SOC 0.20**, and uses an isothermal DFN with OKane2022 parameters, partially reversible lithium plating and constant SEI. State carries continuously between segments. Current is negative for charging. The default command domain is −15 to 0 A and 3.4–4.2 V; physical response guards include a 30 A current-magnitude limit. Unresolved or interrupted episodes are retained with their status and partial traces, but are excluded from completed-probe damage inference.

These identification probes finish at their scheduled endpoint, rather than stopping at target SOC. Target crossing is recorded diagnostically. A common optional post-probe rest is configurable and included in the damage endpoint. Variable delivered exposure is necessary to identify the linear-current-dose hypothesis: fixing supplied charge would make that descriptor constant.

For stress `s=max(-I,0)/I_ref`, the four functionals are:

| Hypothesis | Functional |
|---|---|
| Peak | Maximum stress |
| Linear | Integral of stress divided by common reference time |
| Threshold | Integral of excess stress above a fixed threshold, divided by reference time |
| Time-weighted | Integral of stress times global elapsed time/reference time, divided by reference time |

Defaults are `I_ref=5 A`, `t_ref=600 s`, and stress threshold 1. Reference scales are common to the campaign; splitting segments does not reset the clock. Threshold exposure is integrated excess, not threshold dwell time.

The observed damage is incremental dead-lithium capacity in mAh. Each hypothesis has an intercept and positive slope on its nominated functional, with a common prior and Gaussian working-discrepancy likelihood on `log1p(dead_mAh / 0.005)`. Parameter uncertainty is integrated analytically using a normal–inverse-gamma prior conditioned on positive slope. Model probabilities use marginal evidence, not Softmax of fitting errors.

The four models are approximate alternatives. Their relative probabilities do not establish that the leading model is adequate or identify a unique microscopic mechanism. The simulator uses deterministic cell parameters; no synthetic measurement noise is added. Model probabilities and conditional predictive uncertainty are not measured battery-failure probabilities across a cell population. Held-out checks report predictive density, interval coverage, and predictive mass below the nonnegative transformed-damage domain.

## Waveforms and selection

Set `GRAMMARS` to any subset of `hold`, `ramp`, `lagrange`, and `fourier`. Adjacent endpoints are independent. The GA changes levels/endpoints/coefficients and durations, inserts/deletes segments, splits/merges, reorders, changes control mode, and performs crossover. The grammar does not expand during a run. All programs are normalized to the declared probe duration.

The shared DKL model jointly trains a neural encoder, GP kernel and response covariance. It forecasts the four physical response functionals. Known all-current functionals are calculated directly instead of approximated. Correlated response draws satisfy necessary feature-consistency constraints; these constraints do not guarantee complete trajectory realizability.

Validity is estimated from observed completion/failure labels using command summaries and the shared learned representation. It remains a predictive proxy requiring validation; the physical solver and event guards determine actual eligibility. GP uncertainty is conditional on fitted encoder/kernel parameters. Conservative Fourier bounds can reject some admissible shapes.

Every evolutionary parent and offspring is rescored under the current hypothesis posterior. Expected information, weighted by predicted valid completion, chooses one new physical observation per round. Actual traces and damage update all four hypotheses. `HYPOTHESIS_FOCUS` can be `global`, `peak`, `linear`, `threshold`, or `time_weighted`. Focus changes the acquisition question, not the scientific model priors or evidence updates.

Repeated deterministic commands cannot add independent evidence. Their identity is calculated analytically in global normalized time, across equivalent segment splits and polynomial representations. Canonical function coefficients/frequencies are rounded to 8 decimal places and merged durations to 9 decimal places in seconds; near-constant detection uses 12 decimals. This declared numerical precision removes floating-point representation artifacts without using a sampled waveform or the four hypothesis features as an identity test.

## Saving, interruption and recovery

The default destination is:

```text
4 Hypothesis Based Discovery/results/<UTC_timestamp>_active_<profile>_<unique_id>/
```

`GITHUB_MODE="auto"` publishes when a notebook-runtime secret is available, otherwise clearly reports local-only execution. `"required"` verifies a small authenticated write before expensive work. `"off"` disables remote export.

Each observation is journaled locally immediately. Remote checkpoints and final publication preserve the current repository tree and use non-forced branch updates. Concurrent writes from the evolutionary-control run are retained. Unchanged blobs are reused during later checkpoints. The committed manifest is verified against local bytes.

An upload failure preserves local scientific results. The final notebook cell can retry publication without running simulations. A ZIP is also available for download. To resume an interrupted **local** result folder, set `RESUME_RUN_DIR` and keep identical scientific settings and embedded source. The run reconstructs models from unique recorded observations and skips completed evaluations. A new Colab runtime must first have that result directory restored locally; it is not automatically downloaded.

The data bundle includes configuration, environment/source provenance, full programs, actual and partial traces, all proposal scores/operators, posterior trajectories, frozen held-out predictions, adequacy and DKL/validity checks, figures, summary, and publication status. Credentials are neither printed nor included in the bundle.

## Validation

See [validation/README.md](validation/README.md) and [validation/report.json](validation/report.json) for what was executed, its limits, and reproducible checks. The full physical campaign has not been run as part of notebook creation. Synthetic known-truth tests verify inference wiring; they are not battery measurements.

## Earlier notebooks

Earlier work is retained in the existing `Exploratiory/` archive:

- [Competing_Hypotheses_Charging_and_Plating.ipynb](Exploratiory/Competing_Hypotheses_Charging_and_Plating.ipynb)
- [Selected_Hypotheses_Disagreement_Demo.ipynb](Exploratiory/Selected_Hypotheses_Disagreement_Demo.ipynb)

The second is the analytical disagreement demonstration, preserved with its calculated tables and figures. Neither archived notebook is a runtime dependency of the new active notebook.

[Return to the project overview](../README.md)
