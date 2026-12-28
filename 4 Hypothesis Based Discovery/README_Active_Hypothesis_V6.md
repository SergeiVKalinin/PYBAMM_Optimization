> **Archived version.** The executed V6 notebook is now in [Exploratiory/v6_hypothesis_information](Exploratiory/v6_hypothesis_information/). Its results remain at their original paths. For a new joint hypothesis/parameter study, use [V7](README_Active_Hypothesis_V7.md).

# Active hypothesis discovery V6

**[Open the LIGHT-default notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v6_hypothesis_information/Active_Hypothesis_GA_DKL_v6.ipynb)**

V6 is a streamlined implementation of active damage-hypothesis discovery. A genetic algorithm generates admissible electrical programs; joint deep kernel learning predicts the relevant electrical functionals; epsilon-mixture expected information selects one experiment; the observed trajectory and deposition update every hypothesis before that campaign selects another experiment.

## Run

1. Add the Colab secret `GITHUB_TOKEN` with Contents read/write permission for `SergeiVKalinin/PYBAMM_Optimization`, and enable notebook access.
2. Keep `RUN_PROFILE = "LIGHT"` and `RESUME_CHECKPOINT = ""` for the first test.
3. Choose **Runtime → Run all**. A CPU runtime is sufficient.
4. Inspect the verified GitHub results link, parameter-evolution plots, and held-out assessment.
5. Start a fresh study with MEDIUM, FULL, or HEAVY after reviewing LIGHT.

These are the only user controls. The complete implementation appears in ordinary, visible Python cells, organized by waveform algebra, hypotheses, parameter learning, simulation, GA–DKL search, saving, and reporting. Run all cells in order; the notebook works without project-source downloads or custom module imports. The development source and regression tests in `active_v6/` are not required to execute it.

Each run saves the exact executed implementation cells as a plain-text provenance snapshot, together with hashes, settings, and resolved software versions. That snapshot is an output artifact, never a program loaded to run the notebook. Only marked implementation cells are recorded; unrelated execution history and credential cells are excluded.

## Four explicit profiles

| Setting | LIGHT | MEDIUM | FULL | HEAVY |
|---|---:|---:|---:|---:|
| Study time budget | 30 min | 2 h | 12 h | 24 h |
| Search seeds | 42 | 42, 123, 2026 | 42, 123, 2026 | 42, 123, 2026 |
| Waveform families | 4 | 4 | 4 | 4 |
| Shared initial probes per seed | 16 | 32 | 32 | 32 |
| Adaptive generations per family and seed | 8 | 20 | 120 | 240 |
| Shared reserved probes per seed | 16 | 48 | 48 | 48 |
| Physical attempts at generation cap | 64 | 480 | 1,680 | 3,120 |
| Logical observation records at cap | 160 | 1,200 | 2,400 | 3,840 |
| GA population | 32 | 64 | 64 | 64 |
| GA offspring generations per selection | 2 | 3 | 3 | 3 |
| Candidate rows per selection | 96 | 256 | 256 | 256 |
| DKL optimizer steps | 40 | 80 | 80 | 80 |
| Response draws for acquisition | 4 | 4 | 4 | 4 |
| Screening information samples | 32 | 64 | 64 | 64 |
| Finalists / independent samples | 3 / 96 | 3 / 192 | 3 / 192 | 3 / 192 |
| Full observed-evidence nodes per hypothesis | 1,024 | 1,024 | 1,024 | 1,024 |
| Acquisition representatives per hypothesis | 8 | 8 | 8 | 8 |
| Lagrange degree / Fourier harmonics | 5 / 4 | 5 / 4 | 5 / 4 | 5 / 4 |

One experimental generation selects one waveform, runs its simulation, and updates all four hypotheses. Inner GA generations generate and score prospective candidates without physical experiments. Failed physical attempts consume their experimental generation. Calibration and the five physical preflight probes are counted separately.

The study finishes at the generation cap or reaches its exploration deadline. The deadline reserves 15% of the profile budget, with a five-minute minimum, for frozen validation, reporting, and publication. Generation counts are therefore upper bounds, and a fast machine can finish substantially earlier. Installation and notebook preparation are additional. The time boundary is cooperative: the current indivisible calculation can finish before the next check, and exceptionally slow validation or network activity can overrun the allowance. The recorded completion reason and actual per-campaign counts are authoritative.

Campaigns advance round-robin across every family and seed. No posterior is pooled between campaign histories. Shared initialization and reserved experiments are simulated once per seed and reused by exact physical identity. These search seeds characterize algorithmic sensitivity, not independently sampled batteries.

## Scientific model

The physical calculation retains the isothermal DFN/OKane2022 setup: initial SOC 0.20, 600-second scheduled probes, current bounds −15 to 0 A, voltage bounds 3.4–4.2 V, and a prescheduled observation time selected from 150, 300, 450, and 600 seconds. The mesh, solver tolerances, response guards, and completion eligibility follow the existing V5 definitions. Charging to 80% SOC is a diagnostic, not the acquisition objective.

The response is gross deposited lithium in mAh at the selected readout. The four functional families use only realized voltage, current, and their causal histories. Internal simulator deposition variables supply response labels only.

| Hypothesis | Learned internal parameters |
|---|---|
| C042 | Rate scale, onset voltage, second voltage zero |
| C008 | Rate scale and three polynomial-zero voltages |
| Charge-gated exposure | Net supplied-charge activation threshold |
| Causal voltage memory | Onset voltage and relaxation time |

The declared bounded priors retain V5's ranges. The notebook displays the full prior table before observations. Positive calibration slopes and working discrepancy distributions are inferred with the internal functional parameters. Each eligible unique learning observation updates the full 1,024-node prior support for all four hypotheses.

Only acquisition uses eight posterior representatives per hypothesis. The observed-data update, prequential assessment, and held-out checks use the full parameter bank. Reported effective sample size and boundary mass expose finite-grid limitations; a narrow interval supported by very few nodes is not sufficient evidence of continuous-parameter convergence.

Scientific posterior weights and design weights are distinct:

`q_h = 0.8 p_h + 0.05` for each of four hypotheses.

The GA ranks candidates by the active epsilon-mixture information criterion, weighted by predicted valid completion. Independent finalist reranking reduces selection sensitivity to the screening Monte Carlo approximation. V6 removes unused alternative-policy scoring and comparison controls. It preserves scientific weights, design weights, hypothesis contributions, candidate scores, and the reason for every selected experiment.

## Runtime simplification

Deterministic waveform algebra, exact identities, continuous bounds, and command encodings are cached using immutable numerical inputs. A mutated coefficient, phase interval, readout, or relevant configuration receives a new cache key. Physical admissibility and duplicate-observation rejection retain their previous definitions.

There is one policy, one preset table, one round-robin scheduler, and one time guard. V6 does not stop learning because a hypothesis reaches a probability threshold. No adaptive confidence-based policy switch is introduced.

## Frozen validation

The held-out design is declared before learning and stratified across waveform families and physical regimes. At the end of adaptive discovery, a durable phase marker records the stopping reason and actual rounds. Every campaign's model and predictions are frozen before any reserved test outcome is accessed. Reserved outcomes never fit parameters, calibration, the validity model, or DKL.

The report includes predictive RMSE and interval coverage, relative hypothesis support, realized information, parameter histories, and grid diagnostics. LIGHT always remains an implementation check. A relative winner among four candidates can still fail the declared predictive-adequacy screen. Physical SOC/deposition fronts describe the explored experiments and do not replace the information acquisition objective.

## Saving and recovery

Results go to `4 Hypothesis Based Discovery/results_v6/<run_id>/`.

- Prospective selections are journaled before their physical outcome is accessed.
- Each physical trace and parameter-feature tensor is saved before its observation row.
- Each posterior update saves the complete node weights and a readable summary.
- GitHub checkpoints occur about every five minutes at safe boundaries, including callbacks between GA populations, plus initialization, frozen-model, seed-completion, and final boundaries.
- Publication updates changed paths in bounded tree batches and retries transient transport failures. Oversized requests are subdivided. Concurrent unrelated repository updates are preserved.
- If publication cannot be verified after retries, the study pauses; local data and a portable ZIP are preserved. It does not continue accumulating unsaved experiments.

To recover in a fresh Colab runtime, use the same notebook code, paste the last printed **commit-specific verified results URL** into `RESUME_CHECKPOINT`, then Run all. A local run directory is also accepted. Recovery checks the executed cells, environment, configuration, artifact hashes, physical identities, and parameter sidecars. It replays a durable pending action without selecting a different experiment, reconstructs missing posterior snapshots from durable observations, and reuses frozen test forecasts. The saved profile is retained. A checkpoint created by an earlier notebook implementation must use that matching revision; existing results remain unchanged.

Growing JSONL journals are stored on GitHub as deterministic gzip chunks with a `.chunks.json` reconstruction index. Recovery recreates the exact local JSONL bytes automatically. This avoids uploading the full accumulated journal at every save. Human-readable progress summaries, CSV reports, figures, and manifests remain directly available. The ZIP contains the canonical complete journals.

The printed verified commit and its manifest identify the saved physical count. `latest_verified_publication.json` is local transport metadata; it is reconstructed from the pinned commit on recovery, avoiding the stale-receipt ambiguity in V5.

### Main outputs

| Output | Meaning |
|---|---|
| `manifest.json`, `summary.json` | Execution status, actual counts, completion reason, and campaign conclusions |
| `progress.json`, `figures/progress_*.png` | Interpretable checkpoint progress |
| `scientific_and_design_history.csv`, `discovery_decisions.csv` | Hypothesis priorities and how they shaped selection |
| `functional_parameter_history.csv` | All ten functional parameters and conditional credible intervals |
| `calibration_parameter_history.csv` | Calibration and discrepancy evolution |
| `parameter_resolution_history.csv` | Effective sample size, boundary mass, and resolution warnings |
| `heldout_metrics.csv`, `adequacy.json` | Frozen predictive evaluation and conclusion screen |
| `timing.jsonl` after restoration | Per-generation fitting, search, observation, and posterior-update times |
| `candidate_pools/`, `traces/`, `parameter_posteriors/` | Complete candidate and numerical provenance |

## Earlier work

The executed V5 notebook is archived at [Exploratiory/v5_epsilon_mixture](Exploratiory/v5_epsilon_mixture/). Existing V5 results and source stay at their original paths. V6 starts a new scientific run; use the matching archived notebook for V5 checkpoints.

[Implementation verification](validation_v6/) records the tests and local physical validation performed for this release. It distinguishes real PyBaMM execution from synthetic fixtures and exporter mock tests.

