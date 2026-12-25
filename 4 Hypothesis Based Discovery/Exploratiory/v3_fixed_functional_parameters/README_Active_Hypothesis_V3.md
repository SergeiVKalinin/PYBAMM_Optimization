# Active hypothesis discovery V3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v3.ipynb)

The self-contained notebook combines the new waveform algebra, a genetic algorithm, joint deep kernel learning, and **epsilon-mixture hypothesis design**. Its purpose is to choose experiments that distinguish the declared damage hypotheses. Charging performance and physical Pareto fronts are diagnostics, not the selection objective.

## Run

1. Open the notebook using the Colab badge.
2. Start with `RUN_PROFILE = "LIGHT"`; use `"FULL"` for the research budget. `"HEAVY"` aliases FULL.
3. Add a Colab secret named `GITHUB_TOKEN`, grant this notebook access, and give the token Contents read/write permission for `SergeiVKalinin/PYBAMM_Optimization`.
4. Select **Runtime → Run all**. CPU execution is supported.
5. Results are saved in `4 Hypothesis Based Discovery/results_v3/<run_id>`. The final cell displays the verified commit-specific results link and a portable ZIP.

`GITHUB_MODE = "required"` verifies write access before validation and research simulations. Completed observations are written locally immediately. Periodic remote checkpoints, seed completion, and final publication preserve the available run. A transient checkpoint publication failure is recorded and retried without changing the scientific observations.

## LIGHT and FULL

| Setting | LIGHT | FULL |
| --- | ---: | ---: |
| Independent search seeds | 1: 42 | 3: 42, 123, 2026 |
| Waveform families | 4 | 4 |
| Selection policies | 3 | 3 |
| Shared initial experiments per seed | 16 | 32 |
| Sequential adaptive rounds per campaign | 8 | **160** |
| Shared reserved experiments per seed | 16 | 48 |
| Planned physical candidate attempts | **128** | **6,000** |
| GA population | 48 | 128 |
| Inner GA offspring generations per round | 3 | 5 |
| Joint DKL training steps per fit | 40 | 80 |
| Encoder samples per retained segment | 32 | 64 |
| Correlated feature draws per candidate | 4 | 8 |
| Total predictive-mixture samples per feature draw | 48 | 96 |
| Finalists / independent reranking samples | 3 / 96 | 5 / 384 |
| Lagrange degree / coefficients per segment | 3 / 4 | 5 / 6 |
| Fourier harmonics / shape coefficients per segment | 2 / 6 | 4 / 10 |

The FULL adaptive budget is doubled by increasing the **outer experimental rounds from 80 to 160**. Its inner five-generation GA is unchanged. The adaptive calls increase from 2,880 to 5,760; initialization and reserved tests keep their sizes. Thus the complete FULL budget is `3 × (32 + 4 × 3 × 160 + 48) = 6,000`. Calibration and optional validation are additional and separately recorded. A failed physical attempt consumes its round.

Initial and reserved observations are physically evaluated once per seed and reused by identity in each campaign. Adaptive experiments are independent across campaigns. The journal distinguishes actual simulations from logical reuse. Reducing `GRAMMARS`, `SEEDS`, or `RUN_COMPARISONS` changes the displayed budget.

## Hypothesis design

The scientific bank contains C042, C008, charge-gated current exposure, and causal voltage memory. These are functionals of the realized electrical history. Gross lithium deposition measured from the physical simulator supplies the response; internal degradation variables do not enter a hypothesis as predictors.

Scientific model probabilities are `p`. The design weights are

`q[h] = (1 - epsilon) * p[h] + epsilon / 4`, with **epsilon = 0.20**.

The scientific posterior is never flattened for exploration. The design mixture gives each hypothesis at least 0.05 weight when selecting a new waveform. This is a mixture over hypothesis weights, not a rule that executes random experiments 20% of the time.

For each physical round:

1. Fit the four scientific hypotheses to accepted, unique measured observations.
2. Train the joint DKL response model on electrical descriptors and physical eligibility.
3. Freeze these models while the inner GA evolves fresh candidates.
4. Rank candidates by predicted eligibility multiplied by global hypothesis information under `q`, averaging over correlated response-feature forecasts.
5. Rescore a small finalist set with independent, larger Monte Carlo budgets.
6. Save the selected protocol and predictions before executing it.
7. Measure its realized electrical trajectory and damage, then update all four hypotheses.

The three policies are epsilon-mixture information, posterior information with epsilon zero, and independent admissible random selection. All use matched physical attempt budgets. All four hypotheses enter each score; there is no pairwise scheduling or charging-optimization campaign.

Same-pool comparisons record how the selected waveform ranks under epsilon zero, epsilon 0.20, and uniform design weights. They diagnose the effect of hypothesis preference on that candidate pool; they are not alternate adaptive trajectories. The independent campaigns provide the trajectory comparison.

## Waveforms and observation contract

Each campaign uses one fixed grammar family: hold, ramp, Lagrange, or Fourier. The transferred operators include insertion, deletion, splitting, merging, reordering, extension, mode change, local duration and coefficient mutation, Fourier phase mutation, and block/within-segment/coefficient crossover where eligible. Exact restrictions preserve inherited segment functions. Approximate merges and duration repairs are explicitly logged.

The study fixes a 600-second horizon, allows up to eight segments, and uses a 60-second minimum for proposed segments. Global-duration mutation is disabled. An observed prefix can be shorter than 60 seconds and is never repaired or retimed. Fourier phase windows survive splitting and physical evaluation.

Each candidate starts at 20% SOC. Physical state carries continuously across its current- and voltage-controlled segments. Current commands lie between −15 and 0 A and voltage commands between 3.4 and 4.2 V. Continuous bounds and response limits determine admissibility/eligibility. Readout time is prescheduled at 150, 300, 450, or 600 seconds. Reaching 80% SOC is a diagnostic, not a stopping event.

Only a completed eligible probe contributes a scientific likelihood, once per unique observed command prefix. Failed or incomplete probes train eligibility but do not receive an invented damage label. Full 600-second traces support comparable physical-front diagnostics regardless of the selected scientific readout.

## Outputs

- `scientific_and_design_history.csv`: separate scientific probabilities, design weights, and entropies at every round.
- `discovery_decisions.csv`: selected waveform complexity, acquisition, hypothesis contributions, same-pool counterfactual ranks, and actual posterior update.
- `candidate_pools/*.jsonl.gz`: complete generated populations, genomes, scores, and lineage, indexed and hashed in `candidate_pool_index.jsonl`.
- `planned_experiments.jsonl`: durable prospective choices and predictions.
- `evaluations.jsonl`, `observations.csv`, and `traces/*.npz`: observed outcomes, physical/logical accounting, and electrical/deposition trajectories.
- `heldout_metrics.csv` and `dkl_response_metrics.csv`: separate predictive checks of the hypothesis bank and response model.
- `physical_fronts_600s.csv` and figures: descriptive SOC/deposition fronts from learning observations at the same endpoint.
- `figures/discovery_v3`: scientific-versus-design histories, exploration paths, hypothesis influence, and physical fronts, with white backgrounds.
- `source_code`, `source_hashes.json`, `environment.json`, `config.json`, and `checkpoint_integrity.json`: reproducibility and recovery records.

All campaign models and reserved forecasts for one seed are frozen before any shared reserved outcome is exposed. Reserved observations never update the scientific bank or appear in the learning front. Conclusions can be unresolved, unsupported by enough validation coverage, or “none adequate”; a large relative probability does not establish physical truth.

## Resume and publication retry

Set `RESUME_GITHUB_URL` to a printed GitHub results-directory URL and run the same notebook revision. The restorer pins the remote commit, verifies artifact hashes, source, scientific configuration, and critical package versions, and installs the checkpoint atomically. Alternatively use `RESUME_RUN_DIR` for an existing local checkpoint.

A pending planned experiment is replayed; an already durable observation is not repeated or counted twice. Recovery retries after a lost outcome are separately counted. Completed-run resume loads the saved summary and retries publication without running the physical study again. Publication can also be retried from the final optional cell alone.

For a resume, retain the recorded Python major/minor and critical package versions. If the environment differs, restore its versions before continuing. A scientifically changed configuration requires a new run.

## Verification scope

The notebook includes algebra tests at both coefficient orders, causal-identity checks, design/scientific separation tests, synthetic feature-oracle recovery cases, and five physical smoke probes at FULL coefficient orders. Synthetic tests are explicitly not claims that their independent descriptor combinations are physically realizable.

Implementation validation and its exact execution receipt are stored alongside this notebook under `validation_v3`. The 6,000-attempt FULL study is intended to be launched by the user after reviewing LIGHT. Search seeds represent algorithmic variability, not independent experimental battery cells.

Historical V2 notebooks and result folders remain available for comparison. V3 results use their own directory and schema.
