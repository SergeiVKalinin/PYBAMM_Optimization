# 4 Hypothesis Based Discovery

## Active notebook: version 5.0.0 — epsilon-mixture discovery

**[Open Active_Hypothesis_GA_DKL_v5.ipynb in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v5.ipynb)**

[Notebook on GitHub](Active_Hypothesis_GA_DKL_v5.ipynb) · [V5 run guide, priors and architecture](README_Active_Hypothesis_V5.md) · [Implementation validation](validation_v5/)

V5 uses **epsilon-mixture as its only acquisition policy**. It retains all four
damage hypotheses and learns the numerical parameters inside each functional:
C042 rate scale, onset and secondary voltage zero; C008 rate scale and three
polynomial zeros; charge activation threshold; and memory onset voltage and
relaxation time. Each eligible unique observation updates these within-family
posteriors together with the calibration slope, discrepancy variance, and four
scientific model probabilities.

The waveform algebra, physical model, GA controls, joint DKL architecture,
parameter priors, numerical integration settings, and GitHub workflow retain
their V4 definitions. The default is **EXTENDED**, with **40 adaptive
experimental generations per campaign and three search seeds**. LIGHT retains
8 generations and one seed; FULL retains 160 generations and three seeds.
The smaller total budgets come from running one selection policy. All four
waveform families remain: hold, ramp, Lagrange, and Fourier.

The design weights remain `q = 0.8 p + 0.05` for each of four hypothesis
families. They guide acquisition without altering scientific posterior weights.
Every selected waveform can provide evidence for every hypothesis. The
posterior-information and random comparison campaigns are retained in V4's
archived workflow.

| Profile | LIGHT | EXTENDED (default) | FULL |
| --- | ---: | ---: | ---: |
| Search seeds | 1 | 3 | 3 |
| Grammar families | 4 | 4 | 4 |
| Selection policies | 1 | 1 | 1 |
| Campaigns | 4 | 12 | 12 |
| Shared initial probes per seed | 16 | 32 | 32 |
| Adaptive experimental generations per campaign | 8 | **40** | **160** |
| Shared reserved probes per seed | 16 | 48 | 48 |
| Inner GA population | 48 | 128 | 128 |
| Inner GA offspring generations per experiment | 3 | 5 | 5 |
| Total physical candidate attempts | **64** | **720** | **2,160** |
| Prior quadrature nodes per functional family | 256 | 1,024 | 1,024 |
| Posterior representatives per family for acquisition | 8 | 16 | 16 |

EXTENDED requests `3 × (32 + 4 × 40 + 48) = 720` physical candidate attempts:
96 shared initial probes, 480 adaptive attempts, and 144 shared reserved probes.
Its 12 campaigns have 1,440 logical observation records because initial and
reserved observations are reused by identity within each seed. Calibration and
physical validation calls are additional and separately recorded.

The fixed Sobol support approximates the continuous-parameter posterior; the
notebook reports effective sample size and boundary mass so sparse support is
visible. These diagnostics remain necessary when model probabilities concentrate.
Unit references and functional structure remain fixed.

Keep `RUN_PROFILE = "EXTENDED"` for the default 40-generation study. Choose
`"LIGHT"` for the shorter implementation check, or `"FULL"` for 160 adaptive
generations per campaign (`"HEAVY"` remains an alias for FULL). V5 has no
comparison-policy switch: every campaign uses epsilon-mixture selection.
Set the Colab secret `GITHUB_TOKEN` with repository Contents read/write access,
leave `GITHUB_MODE = "required"`, and choose **Runtime → Run all**. Priors and
the resolved budget are printed before scientific observations.

V5 starts a fresh study under `results_v5`. The new 720-attempt EXTENDED study
has not been executed as part of this notebook update. Its [validation records](validation_v5/)
describe implementation and configuration checks. A V5 checkpoint can be resumed
with the same source and scientific settings; a V4 checkpoint continues through
the archived V4 notebook with its recorded configuration.

### Parameter evolution and saved outputs

The notebook displays posterior means and 95% credible intervals for every
internal functional parameter versus **experimental generation**. One such
generation evaluates one waveform and updates all four hypotheses. Parameters
remain fixed during the inner GA offspring generations. Per-campaign plots,
calibration/noise histories, prior specifications, posterior node weights, and
CSV data are saved under `results_v5`, alongside scientific/design probabilities,
hypothesis contributions, same-pool counterfactual rankings, physical fronts,
held-out checks, candidate populations, realized traces, exact source snapshots,
and verified recovery checkpoints. Same-pool diagnostics do not execute extra
comparison campaigns.

### Archived V4 notebook and existing results

**[Open the archived V4 notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v4_three_policy_benchmark/Active_Hypothesis_GA_DKL_v4.ipynb)**

[Browse the V4 notebook archive](Exploratiory/v4_three_policy_benchmark/) · [Existing V4 results](results_v4/) · [V4 source](active_v4/) · [V4 run guide](README_Active_Hypothesis_V4.md)

Only the V4 notebook is moved into this archive. Its source, validation records,
and result directories remain at their original locations, including the
three-policy checkpoints. Use the archived notebook to resume those runs.

### Archived V3 notebook and results

[Browse the intact V3 archive](Exploratiory/v3_fixed_functional_parameters/).
It contains the V3 notebook, implementation source, validation artifacts, and
both V3 LIGHT result directories. V3 inferred an external calibration slope and
discrepancy variance while keeping internal functional coefficients fixed.

---

## Historical V2 documentation

The material below applies to the prior V2 notebooks and result folders. Use the
V4 link above for the parameter-learning epsilon-mixture experiment. Existing V2 runs retain
their original settings and recovery workflow.

### Previous notebook: version 2.0.1

**[Open Active_Hypothesis_GA_DKL_v2.ipynb in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v2.ipynb)**

[View the notebook on GitHub](Active_Hypothesis_GA_DKL_v2.ipynb)

The goal is to select experiments that identify which electrical description of
lithium deposition predicts new observations adequately. A genetic algorithm creates
waveforms within a declared grammar. A shared, jointly trained deep-kernel-learning
model forecasts the relevant response descriptors. Expected information about the
competing hypotheses, weighted by predicted valid completion, selects the next
physical simulation. Its outcome updates every hypothesis before another waveform
is selected. The default search reward is hypothesis discrimination.

The GA can change all waveform genes simultaneously. No other functional has to be
held constant. Voltage/current control, segment parameters, durations, ordering,
insertion/deletion, splitting/merging, and crossover remain available within the
chosen fixed grammar. The GA also mutates the planned readout time. Every selected
experiment is recorded before simulation or cached outcome access.

## Resume the interrupted FULL run

**[Open the prepared FULL recovery notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v2_Resume_FULL.ipynb)**

For `20261224T211646Z_active_v2_full_42fbff`, choose **Runtime → Run all** in the
recovery notebook. It restores the pinned GitHub checkpoint if the local folder
is missing, retains all **34 completed evaluations**, loads the original FULL
configuration, and executes the saved round-3 decision before continuing. Enable
the recovery notebook's access to your existing `GITHUB_TOKEN` Colab secret for
continued publication. The remaining budget is **78 adaptive experiments and
16 held-out programs**, plus rebuilt SOC-reference calibration.

The error came from a nominal 600 s waveform whose represented segment durations
sum to `599.9999999999999` s. Version 2.0.1 tolerates that numerical endpoint
difference while rejecting genuinely out-of-range readouts. It also replays a
saved pending decision directly on resume and prints small information scores in
scientific notation. The original source, settings, environment and failed state
are archived before a narrowly checked source migration; observation journals and
traces are preserved.

The exact failing program completed at FULL resolution after the repair. The
updated LIGHT notebook also completed all 17 code cells and 20 evaluations.
See [repair validation and recovery details](repair_validation_v2/) for the
72-test regression report, preserved-checkpoint checks and executable fixtures.

## How C008 preference shaped the LIGHT path

[Read the step-by-step hypothesis and acquisition audit](path_analysis_v2/).
It provides posterior histories, waveform-path figures, complete candidate
scores, and a comparison that rescores the same candidate pools under equal
hypothesis weights. C008 already had 99.9961% relative support before adaptive
selection began. Changing the acquisition weights changes the winning members
of the recorded pools in rounds 1 and 3; this comparison is not an alternative
full experiment or proof that C008 is an adequate physical law.

## Run a new experiment in Colab

1. Open the Colab link and keep `RUN_PROFILE = "LIGHT"` for the first run.
2. Keep `SELECTION_POLICIES = ["information"]`, `GRAMMARS = ["hold"]`, and
   `SEEDS = [42]` for the default active campaign.
3. To save directly to GitHub, add a Colab secret named `GITHUB_TOKEN`, grant access
   to this repository with **Contents: read and write**, and enable notebook access
   to the secret.
4. Choose **Runtime → Run all**. All implementation source is embedded; the notebook
   does not fetch an earlier notebook or historical dataset.
5. Inspect the scientific status, hypothesis and predictive checks, and publication
   receipt. `auto` publishes when a token is available; `required` checks a small
   authenticated write before expensive simulation; `off` keeps files local.
6. For the larger experiment, change `RUN_PROFILE` to `"FULL"` and start a fresh run.
   Select additional grammars, policies, or search seeds explicitly when desired.

If setup upgrades an already imported numerical package, restart the runtime once
and Run all again. PyBaMM is pinned to **26.3.0**. The actual package versions and
exact embedded source are saved with every run. A CPU runtime is supported.

## LIGHT and FULL

Both profiles perform real PyBaMM simulations, joint DKL training, GA selection,
Bayesian evidence updates, held-out prediction, and persistence. LIGHT checks that
the connected workflow works; it is too small to establish a deposition law.

| Setting | LIGHT | FULL |
|---|---:|---:|
| Initial programs per campaign | 12 | 32 |
| Sequential adaptive selections | 4 | 80 |
| Held-out programs | 4 | 16 |
| Candidate evaluations per campaign, upper bound | **20** | **128** |
| GA population | 48 | 128 |
| GA generations per adaptive selection | 3 | 5 |
| DKL optimization steps per fit | 40 | 80 |
| Correlated response draws per candidate | 4 | 8 |
| Information Monte Carlo samples | 48 | 96 |
| Physical mesh points | 10 | 20 |
| Saved solver sampling period | 5 s | 2 s |
| GitHub checkpoint interval | 4 observations | 10 observations |

A campaign is one grammar, one selection policy, and one search seed. The default
runs only the hold grammar and information policy. Extra choices multiply the
budget. Deterministic-command caching can reduce physical calls. Separate
SOC-reference calibration solves are recorded. Search seeds measure algorithmic
sensitivity, not variability across a battery population.

## Scientific setup

The default physical program lasts 600 seconds and starts from SOC 0.20 in an
isothermal DFN/OKane2022 cell with partially reversible plating and constant SEI.
Physical state carries continuously between segments. Current is negative for
charging. Command bounds are −15 to 0 A and 3.4–4.2 V; the response includes explicit
completion and current/voltage guards. The 80% target SOC is recorded diagnostically
and does not terminate a scheduled probe.

The experiment selects one readout from `[150, 300, 450, 600]` seconds before seeing
the physical outcome. Only that observation supplies a likelihood contribution for
the waveform; the full trace is saved for separate trajectory checks. Repeating an
identical deterministic program cannot add independent evidence. Two programs with
an identical observed command prefix and different future suffixes cannot supply
independent evidence either. Observation times
are part of the declared design and do not use a fraction of an unknown future
charging time.

This version retains the conservative full-probe completion contract: an observation
enters inference only if the entire scheduled probe completes admissibly. A failure
after an early readout still excludes the probe from the likelihood. Partial traces
and diagnostics are retained. The inferred relationship is therefore conditioned
on completion under the declared limits.

The primary response is **gross deposited lithium capacity in mAh at the selected
readout**, saved as `gross_observation_mAh`; `gross_mAh` retains the full-probe
endpoint. The evaluator takes the positive depositing part of the local plating
flux before spatial integration. Gross deposition differs from signed net plating,
final active plated lithium, and dead-lithium inventory. Those quantities and
charging performance remain available as secondary outcomes.

### Four priority hypotheses

All descriptors use realized voltage and current trajectories and their causal
history. Grammar, optimizer, generation, and simulator internal state are not
scientific predictors. Internal plating variables supply the response labels only.

| Key | Candidate descriptor | Scientific contrast |
|---|---|---|
| `c042` | Integrated frozen C042 rate, linear in current magnitude with a specified voltage multiplier | Instantaneous voltage–current response |
| `c008` | Integrated frozen C008 rate, quadratic in current with a different voltage multiplier | Alternative current scaling and voltage response |
| `charge_gated` | Integral of normalized charging-current squared after net supplied charge exceeds 1.5 Ah | Dependence on accumulated charge history |
| `memory` | Integral of voltage excess times its causal 240 s exponential memory | Dependence on recent electrical history |

For the memory candidate, `x=max((V−4 V)/(0.2 V),0)` and the filter follows
`240 s * dM/dt = x−M`, initialized at zero. Integration is in numerical hours. The
charge-gated feature uses `J=max(−I,0)/(5 A)` and net supplied charge calculated from
the current history.

The charge-gated and memory descriptors are **new causal cumulative candidates
inspired by the manuscript**. The published signed two-term memory endpoint fit is
not silently treated as a rate law. Its frozen predictions, the printed charge
equation, and the frozen C042/C008 equations are retained as transfer diagnostics.
An instantaneous voltage-dose comparator is assessed separately from the primary
four-hypothesis acquisition bank; a win for `memory` alone does not identify a
memory mechanism or a physical relaxation time.

The primary inference uses `y=log1p(gross_observation_mAh / 1 mAh)` and
`x_h=log1p(feature_h / scale_h)`, with fixed scales `[1 mAh, 1 mAh, 0.1, 0.1]`.
Each hypothesis has zero intercept and one positive slope. A common
normal–inverse-gamma prior, conditioned on positive slope, is integrated for
marginal evidence and predictive densities. The fitted latent mean starts at zero
and is nondecreasing with its cumulative score. The Gaussian working discrepancy
can place predictive mass below zero transformed deposition; that limitation is
reported rather than hidden by clipping the likelihood.

Model probabilities compare these four alternatives under that calibration. They
do not validate the frozen equation coefficients or prove a unique microscopic
mechanism. All four can fail prospective predictive checks. The simulator is
deterministic, no synthetic cell-population noise is added, and these probabilities
are not battery-failure probabilities.

## Acquisition and comparison policies

`SELECTION_POLICIES = ["information"]` is the default active experiment. Optional
`["information", "random"]` runs an equal-budget random-selection comparison in
addition to the information-directed campaign. The policies share initial programs
and a held-out set reserved before learning; each policy has its own learning
history. Held-out observations never update the models. The random policy is a
sampling baseline, not a second optimization algorithm.

The default held-out design uses prespecified current, mixed-control, charge-gate,
and memory-oriented strata with continuous parameter draws. Those programs are
reserved before learning and are not selected by simulated outcomes. This evaluates
prediction on that declared design distribution, rather than uniform sampling over
the entire grammar. Physical eligibility is still checked for every program.

`HYPOTHESIS_FOCUS` can be `global`, `c042`, `c008`, `charge_gated`, or `memory`.
Focus changes which disagreement drives selection; it does not change scientific
priors or evidence updates. DKL forecasts the joint electrical descriptors, with
uncertainty conditional on its fitted encoder and kernel. Its response encoder uses
128 command-prefix samples, control-mode channels, and the planned readout duration.
The future command suffix does not enter that response representation. The sampling
grid is used only by the surrogate; continuous command admissibility and duplicate
prefix identity are checked analytically.

For admissible all-current charging programs, the charge-gated descriptor is
calculated from the known current command instead of predicted. This override
affects only `charge_gated`. C042, C008, and memory still need the voltage response
and retain forecast uncertainty. Actual physical simulation and event guards
determine validity.

The selected program, planned readout, model state, acquisition metadata, and available
forecasts are written to `planned_experiments.jsonl` before the physical simulation
or a cached outcome is accessed. Thus, the experiment sequence and its prospective
selection decisions can be reconstructed independently of the final fitted models.

The wider comparison with performance-directed optimization remains a separate
study using the project's evolutionary-control workflow. This notebook does not
claim that active discovery learns faster merely because a posterior concentrates.
Fresh held-out prediction, adequacy, failed evaluations, and actual simulation cost
must be considered alongside model weights.

## Reading the conclusion

The default report applies a declared engineering screen:

| Requirement | Default |
|---|---:|
| Eligible held-out programs | At least 8 |
| Coverage by central 90% predictive intervals | At least 75% |
| RMSE of transformed gross deposition | At most 0.5 |
| Posterior probability of the leading candidate | At least 0.95 |
| Range of transformed responses in the learning sample | At least 0.01 |

The predictive conditions must hold for the leading candidate, with sufficient
held-out evidence and learning-response variation, for support to be reported
within the declared bank. Other report outcomes include insufficient
held-out evidence, no adequate candidate under the predictive screen, and unresolved
relative support. These thresholds are explicit engineering choices, not a formal
statistical proof or a test of microscopic causality. They are saved in the run
configuration.

**LIGHT always reports insufficient evidence for a scientific conclusion**, even
when one model has a high posterior probability. A memory-candidate win also needs
the separate instantaneous-dose comparison in `memory_ablation.json`.

## Saved results and recovery

The default GitHub destination is:

```text
4 Hypothesis Based Discovery/results_v2/<UTC_timestamp>_active_v2_<profile>_<unique_id>/
```

The bundle includes programs and identities, actual and partial traces, primary and
secondary responses, acquisition scores and genetic operators, predictions saved
before observation, evidence histories, frozen-equation diagnostics, held-out
checks, DKL/validity diagnostics, source/configuration/environment provenance,
figures, a manifest, and a local ZIP. Credentials are never written to the bundle.

| File | Purpose |
|---|---|
| `planned_experiments.jsonl` | Program, readout, hypothesis state, and selection metadata saved before outcome access |
| `prequential_scores.csv` | Predictive density with parameters frozen before each response update |
| `frozen_equation_metrics.csv` | Unchanged manuscript equations evaluated on held-out readouts |
| `prefix_transfer_metrics.csv` | Held-out trajectory-prefix checks, treated as correlated diagnostics |
| `memory_ablation.json` | Instantaneous voltage-dose versus memory-dose prediction |
| `adequacy.json`, `summary.json` | Predictive checks and the declared conclusion screen |
| `figures/gross_deposition_trajectories.png` | Selected deposition curves and frozen-equation transfer through time |

Observations are journaled locally immediately. Remote checkpoints preserve the
existing repository tree and use non-forced branch updates. Upload failure keeps
local scientific results; the final retry cell publishes saved files without
repeating simulations. Set `RESUME_RUN_DIR` for an existing local run; the notebook
loads its saved scientific settings. Source must match, except for the explicitly
verified version-2.0.1 repair of the recorded FULL boundary failure. The dedicated
recovery notebook can download that named checkpoint into a fresh runtime and
preserves the original source and failure metadata before applying the repair.

See [validation_v2](validation_v2/) for the new execution record and meaningful
checks. The original validation record remains in [validation](validation/), and
does not by itself validate the new scientific setup. A FULL campaign is intended
to generate the substantive prospective results after LIGHT verification.

## Archived notebooks

- [Active_Hypothesis_GA_DKL.ipynb](Exploratiory/Active_Hypothesis_GA_DKL.ipynb):
  original current-functional bank with dead lithium as response.
- [Competing_Hypotheses_Charging_and_Plating.ipynb](Exploratiory/Competing_Hypotheses_Charging_and_Plating.ipynb).
- [Selected_Hypotheses_Disagreement_Demo.ipynb](Exploratiory/Selected_Hypotheses_Disagreement_Demo.ipynb).

The new notebook does not depend on these archived files at runtime.

[Return to the project overview](../README.md)



