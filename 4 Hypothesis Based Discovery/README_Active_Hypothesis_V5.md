> **Archived V5 documentation.** The active workflow is [V6](README_Active_Hypothesis_V6.md). Existing V5 runs keep their recorded settings and matching archived notebook.

# Active hypothesis discovery V5 — epsilon-mixture only

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v5_epsilon_mixture/Active_Hypothesis_GA_DKL_v5.ipynb)

The self-contained notebook combines the new waveform algebra, a genetic algorithm, joint deep kernel learning, and **epsilon-mixture hypothesis design**. V5 uses epsilon-mixture as its only acquisition policy while learning all four damage hypotheses and their numerical parameters. Its purpose is to choose experiments that distinguish the declared damage hypotheses. Charging performance and physical Pareto fronts are diagnostics, not the selection objective.

## Run

1. Open the notebook using the Colab badge.
2. Keep the default `RUN_PROFILE = "EXTENDED"` for 40 adaptive generations per campaign with three search seeds. Choose `"LIGHT"` for the shorter implementation check or `"FULL"` for 160 adaptive generations. `"HEAVY"` remains an alias for FULL.
3. Add a Colab secret named `GITHUB_TOKEN`, grant this notebook access, and give the token Contents read/write permission for `SergeiVKalinin/PYBAMM_Optimization`.
4. Select **Runtime → Run all**. CPU execution is supported.
5. Results are saved in `4 Hypothesis Based Discovery/results_v5/<run_id>`. The final cell displays the verified commit-specific results link and a portable ZIP.

`GITHUB_MODE = "required"` verifies write access before validation and research simulations. Completed observations are written locally immediately. Periodic remote checkpoints, seed completion, and final publication preserve the available run. A transient checkpoint publication failure is recorded and retried without changing the scientific observations.

## LIGHT, EXTENDED, and FULL

**EXTENDED is the default.** It uses FULL's waveform, search, inference, adequacy, validation, reporting, and checkpoint settings, with **40 adaptive experimental generations per campaign**. The search seeds remain **42, 123, and 2026**. All three profiles retain V4's per-campaign rounds, seeds, priors, numerical settings, waveform settings, initialization, and reserved-test sizes. The total budgets decrease because V5 runs only epsilon-mixture campaigns.

| Setting | LIGHT | EXTENDED (default) | FULL |
| --- | ---: | ---: | ---: |
| Independent search seeds | 1: 42 | 3: 42, 123, 2026 | 3: 42, 123, 2026 |
| Waveform families | 4 | 4 | 4 |
| Selection policies | 1: epsilon mixture | 1: epsilon mixture | 1: epsilon mixture |
| Campaigns | 4 | 12 | 12 |
| Shared initial experiments per seed | 16 | 32 | 32 |
| Sequential adaptive rounds per campaign | 8 | **40** | **160** |
| Shared reserved experiments per seed | 16 | 48 | 48 |
| Planned physical candidate attempts | **64** | **720** | **2,160** |
| Logical campaign observations | 160 | 1,440 | 2,880 |
| GA population | 48 | 128 | 128 |
| Inner GA offspring generations per round | 3 | 5 | 5 |
| Joint DKL training steps per fit | 40 | 80 | 80 |
| Encoder samples per retained segment | 32 | 64 | 64 |
| Correlated feature draws per candidate | 4 | 8 | 8 |
| Total predictive-mixture samples per feature draw | 48 | 96 | 96 |
| Finalists / independent reranking samples | 3 / 96 | 5 / 384 | 5 / 384 |
| Prior quadrature nodes per functional family | 256 | 1,024 | 1,024 |
| Posterior representatives per family for acquisition | 8 | 16 | 16 |
| Lagrange degree / coefficients per segment | 3 / 4 | 5 / 6 | 5 / 6 |
| Fourier harmonics / shape coefficients per segment | 2 / 6 | 4 / 10 | 4 / 10 |

The EXTENDED physical budget is `3 × (32 + 4 × 40 + 48) = 720`: 96 shared initial probes, 480 adaptive attempts, and 144 shared reserved probes. LIGHT requests `16 + 4 × 8 + 16 = 64` attempts. FULL requests `3 × (32 + 4 × 160 + 48) = 2,160` attempts, including 1,920 adaptive attempts. EXTENDED and FULL use five inner GA offspring generations per physical round. Calibration and optional validation are additional and separately recorded. A failed physical attempt consumes its round.

For EXTENDED, this removes 960 physical attempts from the V4 three-policy benchmark, a 57.1% reduction in its total study budget. Adaptive attempts decrease by two thirds. These are physical-call savings, not a promised wall-clock speedup: initialization, validation, reserved testing, and per-candidate numerical work still have their own costs.

EXTENDED also uses FULL's validation defaults: 10 synthetic feature-oracle seeds, 40 synthetic rounds, and 128 synthetic candidates per seed; its held-out assessment uses 2,048 predictive draws per model. The five physical smoke probes use the same FULL coefficient orders in every profile. These validation calls are separate from the campaign budget.

Initial and reserved observations are physically evaluated once per seed and reused by identity in each campaign. Adaptive experiments are independent across campaigns. The journal distinguishes actual simulations from logical reuse. Reducing `GRAMMARS` or `SEEDS` changes the displayed budget. There is no `RUN_COMPARISONS` control in V5; its campaign policy is always `epsilon_mixture`.

## What changed from V4

V5 runs the epsilon-mixture policy alone. The posterior-information and random comparison campaigns remain part of the archived V4 study. All four hypothesis families remain in V5's scientific bank, and every eligible unique observation updates all four families' internal parameters and relative probabilities. Selecting one acquisition policy does not select a single damage hypothesis.

V5 retains V4's waveform algebra and operators, four grammars, joint DKL architecture, physical state/reset contract, prescheduled readouts, declared parameter priors, per-campaign round counts, seed lists, numerical integration settings, parameter-evolution figures, held-out separation, and checkpoint cadence. The fresh V5 study uses `active-hypotheses-5.0`, notebook version `5.0.0`, source under `active_v5`, and results under `results_v5`.

This focuses computation on hypothesis discovery. It does not by itself measure whether epsilon-mixture outperforms independent posterior-information or random trajectories. The retained same-pool counterfactual rankings remain useful selection diagnostics, but are not substitute trajectories.

The V4 notebook is preserved at [`Exploratiory/v4_three_policy_benchmark/`](Exploratiory/v4_three_policy_benchmark/). Its existing [`results_v4`](results_v4/), [`active_v4`](active_v4/), and [run guide](README_Active_Hypothesis_V4.md) stay at their original locations. A V5 run starts fresh; continuing a V4 checkpoint uses the archived V4 notebook and its saved three-policy configuration. V3's fixed-functional-parameter study remains archived separately under [`Exploratiory/v3_fixed_functional_parameters/`](Exploratiory/v3_fixed_functional_parameters/).

### Learned quantities and declared priors

The reference numerical voltage/current units are V and A. Priors are declared before outcomes and retained unchanged from V4.

| Family | Internal parameter | Prior | Reference value from V3 |
| --- | --- | --- | ---: |
| C042 | Rate scale | Log-uniform 1.914307965–191.4307965 | 19.14307965 |
| C042 | Onset voltage | Uniform 3.4–4.2 V | 3.98453658 V |
| C042 | Second voltage zero | Uniform 3.9–4.6 V | 4.21956375 V |
| C008 | Rate scale | Log-uniform 0.001450564907–0.1450564907 | 0.01450564907 |
| C008 | Low polynomial-zero voltage | Uniform 2.8–3.6 V | 3.33583855 V |
| C008 | Middle polynomial-zero voltage | Uniform 3.6–4.4 V | 4.0286224 V |
| C008 | High polynomial-zero voltage | Uniform 4.5–7.5 V | 6.0706974 V |
| Charge-gated | Net-charge gate | Uniform 0–2.5 Ah | 1.5 Ah |
| Memory | Voltage onset | Uniform 3.4–4.2 V | 4.0 V |
| Memory | Relaxation time | Log-uniform 15–1,200 s | 240 s |

Each rate-scale prior spans 0.1–10 times its V3 reference value; the stored parameter is the absolute numerical rate scale. The four functional forms are

- C042: `A × abs(I) × positive_part(1 − V_on/V) × abs(1 − V_zero/V)`.
- C008: `A × I² × (V − v_low)² × (V − v_mid)² × (V − v_high)²`.
- Charge-gated: the integral of `([−I]_+/5 A)²` while net supplied charge exceeds the inferred charge gate.
- Memory: `x = [(V − V_on)/0.2 V]_+`, `tau dM/dt = x − M`, `M(0)=0`, and the dose is the integral of `xM`.

C008 zeros are polynomial zeros, not hard activation thresholds. The 5 A and 0.2 V normalizations, current exponents, causal-memory kernel and initial conditions remain fixed. Each family also learns its positive log-space calibration slope and discrepancy variance, using the same priors and zero-intercept observation model as V3.

`FUNCTIONAL_PARAMETER_OVERRIDES` permits explicit recursive changes to the parameter-prior configuration for a **new** run. The resolved priors and quadrature identity are displayed before physical execution and stored with the run. Resume uses the saved scientific specification; it does not apply new priors to an old checkpoint.

### Numerical inference and DKL integration

LIGHT uses 256 deterministic scrambled-Sobol prior nodes per hypothesis; EXTENDED and FULL use 1,024. The likelihood integrates the positive-slope normal–inverse-gamma calibration analytically at each internal-parameter node. Within-family evidence then averages over the complete declared prior grid. Every new eligible observation changes the parameter weights and the relative probabilities of the four families.

The DKL response model forecasts the original four frozen reference descriptors plus functionals at 8 posterior representative nodes per family in LIGHT and 16 in EXTENDED or FULL. The representatives are fixed throughout one inner GA and finalist reranking, and updated before the next experimental round. They approximate parameter marginalization for acquisition only. The complete prior grid is used for scientific evidence and reserved prediction checks. The exact parameter-feature tensors are evaluated from the realized voltage/current prefix and stored in compressed files; parameter posteriors do not use DKL predictions as observed evidence.

This is finite numerical integration, not an exact continuous posterior. Saved effective sample size, maximum node weight, prior-boundary mass and resolution warnings indicate when the grid or declared support needs review. Increasing physical rounds does not automatically increase grid resolution. Parameter means are summaries; substituting a posterior mean threshold into the evidence would be a different model and is not done here.

## Hypothesis design

The scientific bank contains C042, C008, charge-gated current exposure, and causal voltage memory. These are functionals of the realized electrical history. Gross lithium deposition measured from the physical simulator supplies the response; internal degradation variables do not enter a hypothesis as predictors.

Scientific model probabilities are `p`. The design weights are

`q[h] = (1 - epsilon) * p[h] + epsilon / 4`, with **epsilon = 0.20**.

The scientific posterior is never flattened for exploration. The design mixture gives each hypothesis at least 0.05 weight when selecting a new waveform. This is a mixture over hypothesis weights, not a rule that executes random experiments 20% of the time.

For each physical round:

1. Update the internal-parameter posterior and marginal scientific evidence of all four functional families from accepted, unique measured observations.
2. Select the declared number of representative posterior nodes and train the joint DKL response model on their electrical functionals, frozen reference descriptors and physical eligibility.
3. Freeze these models while the inner GA evolves fresh candidates.
4. Rank candidates by predicted eligibility multiplied by global hypothesis information under `q`, averaging over correlated response-feature forecasts.
5. Rescore a small finalist set with independent, larger Monte Carlo budgets.
6. Save the selected protocol and predictions before executing it.
7. Measure its realized electrical trajectory and damage; evaluate its full parameter-feature tensor, then update every family’s numerical parameters and scientific probability.

Every V5 campaign uses epsilon-mixture information with the declared epsilon. All four hypotheses enter each score; there is no pairwise scheduling or charging-optimization campaign. The scientific bank can favor one family while the design weights retain attention on all four.

Same-pool comparisons record how the selected waveform ranks under epsilon zero, epsilon 0.20, and uniform design weights. They diagnose the effect of hypothesis preference on that candidate pool; they are not alternate adaptive trajectories. V5 does not execute independent posterior-information or random trajectories.

## Waveforms and observation contract

Each campaign uses one fixed grammar family: hold, ramp, Lagrange, or Fourier. The transferred operators include insertion, deletion, splitting, merging, reordering, extension, mode change, local duration and coefficient mutation, Fourier phase mutation, and block/within-segment/coefficient crossover where eligible. Exact restrictions preserve inherited segment functions. Approximate merges and duration repairs are explicitly logged.

The study fixes a 600-second horizon, allows up to eight segments, and uses a 60-second minimum for proposed segments. Global-duration mutation is disabled. An observed prefix can be shorter than 60 seconds and is never repaired or retimed. Fourier phase windows survive splitting and physical evaluation.

Each candidate starts at 20% SOC. Physical state carries continuously across its current- and voltage-controlled segments. Current commands lie between −15 and 0 A and voltage commands between 3.4 and 4.2 V. Continuous bounds and response limits determine admissibility/eligibility. Readout time is prescheduled at 150, 300, 450, or 600 seconds. Reaching 80% SOC is a diagnostic, not a stopping event.

Only a completed eligible probe contributes a scientific likelihood, once per unique observed command prefix. Failed or incomplete probes train eligibility but do not receive an invented damage label. Full 600-second traces support comparable physical-front diagnostics regardless of the selected scientific readout.

## Parameter evolution from generation to generation

The final notebook gallery automatically shows every learned internal parameter in four hypothesis-specific figures, overlaying the four waveform-family campaigns for the default epsilon-mixture policy and first search seed. It also shows calibration-slope and discrepancy-variance trajectories. Per-campaign plots and corresponding figures for all waveform families and seeds are saved even when the compact default gallery is selected; `DISPLAY_ALL_FIGURES=True` displays everything.

The horizontal axis is **Experimental generation (one evaluated waveform)**. Generation 0 follows shared initialization; generations 1 onward are successive selected waveform evaluations. The inner GA uses 3 offspring generations in LIGHT and 5 in EXTENDED or FULL, with a frozen parameter posterior and surrogate. An ineligible physical attempt consumes its experimental generation and leaves the scientific posterior unchanged. No artificial learning trajectory is interpolated within an inner GA.

All parameter-history tables include both `round` and the identical `generation` column. Lines are posterior means; bands are conditional 95% credible intervals. Calibration and discrepancy summaries marginalize over internal functional parameters. Separate search seeds retain separate curves and intervals; they are not pooled as independent battery measurements.

## Outputs

- `functional_parameter_history.csv`: onset/zero voltages, rate scales, charge gate and memory time at every round, with posterior means/medians, 95% credible intervals, prior bounds and boundary mass.
- `calibration_parameter_history.csv`: positive calibration-slope summaries and mean discrepancy variance, marginalized over internal parameters.
- `parameter_resolution_history.csv` and `parameter_learning_diagnostics.json`: numerical integration diagnostics, including node ESS and dominant weights.
- `figures/parameters`: per-campaign parameter trajectories with white backgrounds; bands are conditional within-family posterior uncertainty, not pooled variability across search seeds.
- The declared parameter-grid manifest, compressed per-observation feature tensors and compressed per-round particle weights support exact reconstruction of the finite-grid inference.

- `scientific_and_design_history.csv`: separate scientific probabilities, design weights, and entropies at every round.
- `discovery_decisions.csv`: selected waveform complexity, acquisition, hypothesis contributions, same-pool counterfactual ranks, and actual posterior update.
- `candidate_pools/*.jsonl.gz`: complete generated populations, genomes, scores, and lineage, indexed and hashed in `candidate_pool_index.jsonl`.
- `planned_experiments.jsonl`: durable prospective choices and predictions.
- `evaluations.jsonl`, `observations.csv`, and `traces/*.npz`: observed outcomes, physical/logical accounting, and electrical/deposition trajectories.
- `heldout_metrics.csv`: reserved checks of the parameter-marginal scientific bank. `dkl_response_metrics.csv` retains the four frozen-reference functional checks. `dkl_parameter_response_metrics.csv` and `dkl_parameter_response_predictions.csv` assess prospective DKL forecasts at the parameter nodes used for design, with analytic charge-gate overrides separated.
- `physical_fronts_600s.csv` and figures: descriptive SOC/deposition fronts from learning observations at the same endpoint.
- `figures/discovery_v5`: scientific-versus-design histories, exploration paths, hypothesis influence, and physical fronts, with white backgrounds.
- `source_code`, `source_hashes.json`, `environment.json`, `config.json`, and `checkpoint_integrity.json`: reproducibility and recovery records.

All campaign models and reserved forecasts for one seed are frozen before any shared reserved outcome is exposed. Reserved observations never update the scientific bank or appear in the learning front. Conclusions can be unresolved, unsupported by enough validation coverage, or “none adequate”; a large relative probability does not establish physical truth.

## Resume and publication retry

For a V5 checkpoint, set `RESUME_GITHUB_URL` to its printed GitHub results-directory URL and run the same notebook revision. The restorer pins the remote commit, verifies artifact hashes, source, scientific configuration, and critical package versions, and installs the checkpoint atomically. Alternatively use `RESUME_RUN_DIR` for an existing local checkpoint.

A pending planned experiment is replayed; an already durable observation is not repeated or counted twice. Recovery retries after a lost outcome are separately counted. Completed-run resume loads the saved summary and retries publication without running the physical study again. Publication can also be retried from the final optional cell alone.

For a resume, retain the recorded Python major/minor and critical package versions. If the environment differs, restore its versions before continuing. A scientifically changed configuration requires a new run. V5 does not reinterpret a V4 three-policy checkpoint as an epsilon-only study. To resume the earlier V4 run, open its [archived notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v4_three_policy_benchmark/Active_Hypothesis_GA_DKL_v4.ipynb).

## Verification scope

The notebook includes algebra tests at both coefficient orders, causal-identity checks, design/scientific separation tests, synthetic feature-oracle recovery cases, and five physical smoke probes at FULL coefficient orders. Synthetic tests are explicitly not claims that their independent descriptor combinations are physically realizable.

V5's configuration/notebook checks and unit-test record are stored under [`validation_v5`](validation_v5/). These checks establish the epsilon-only budgets and preservation of V4's scientific and numerical settings apart from version/storage identifiers and the policy list. They are not results from an executed 720-attempt EXTENDED study.

V4's earlier validation records remain under [`validation_v4`](validation_v4/), including its complete 128-attempt LIGHT implementation validation at revision `582617d`. Existing V4 scientific run artifacts remain under [`results_v4`](results_v4/). Search seeds represent algorithmic variability, not independent experimental battery cells.

Historical V2 notebooks and result folders remain available for comparison. V3 and its results remain under `Exploratiory/v3_fixed_functional_parameters/`; the V4 notebook is under `Exploratiory/v4_three_policy_benchmark/`. V5 writes to `results_v5` with its own schema and source identity.

