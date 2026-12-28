# V7 · Active hypothesis and parameter discovery

**[Open V7 in Colab — LIGHT is selected](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v7.ipynb)**

V7 selects charging waveforms to learn both **which damage hypothesis is better supported** and **which numerical parameters within each hypothesis are supported**. It uses the same four functional families, genetic waveform algebra, joint deep kernel learning (DKL), and sole epsilon-mixture design policy as V6.

The complete implementation is ordinary, visible Python code in the notebook. There are no packaged source payloads, generated source modules, or project-source downloads. The separate `active_v7/` development directory is for maintenance and testing; the notebook runs without it.

## Run

1. Open the Colab link above. Start with **LIGHT**.
2. Add a Colab secret named `GITHUB_TOKEN` with this repository's **Contents: read and write** permission, and allow the notebook to access it.
3. Select **Runtime → Run all**. A CPU runtime is sufficient.
4. The last cells show figures, tables, a verified GitHub results link, and a portable ZIP.

The top cell has two controls: `RUN_PROFILE` and optional `RESUME_CHECKPOINT`. All scientific settings are visible in the `make_config` function; there is no policy-selection menu.

## Four profiles

| Profile | Execution budget | Seeds | Adaptive generations per family/seed | Initial attempts per seed | Reserved test attempts per seed | Maximum planned physical attempts |
|---|---:|---:|---:|---:|---:|---:|
| **LIGHT — default** | 30 min | 1 | 8 | 16 | 16 | 64 |
| MEDIUM | 2 h | 3 | 20 | 32 | 48 | 480 |
| FULL | 12 h | 3 | 120 | 32 | 48 | 1,680 |
| HEAVY | 24 h | 3 | 240 | 32 | 48 | 3,120 |

Every profile covers Hold, Ramp, Lagrange, and Fourier. Initial and reserved observations are physically simulated once per seed and shared by exact identity across its four campaigns. Each adaptive generation selects one waveform and then updates all four hypotheses. Failed attempts consume the budget.

Generation counts are caps, not guaranteed completions. The campaign rotates across seeds and waveform families and stops active exploration early to reserve 15% of its execution budget (at least five minutes) for frozen validation, reporting, and saving. Setup and preflight are additional. The time boundary is cooperative; an indivisible slow calculation or network request can overrun it. HEAVY can resume across Colab sessions. All profiles retain the same 1,024-node scientific parameter posterior; LIGHT reduces search and experiment counts, not the hypothesis set.

## What changes scientifically

V6 updated internal parameters after observing a waveform, but selected the next waveform using information about **hypothesis identity alone**. V7 explicitly rewards learning structural parameters during selection.

Let `p_h` be the scientific family posterior, `w_h(theta)` its conditional structural-parameter posterior, and

\[
q_h=(1-\epsilon)p_h+\epsilon/4=0.8p_h+0.05.
\]

The genetic algorithm ranks a waveform and its prescheduled readout with

\[
A(u,T)=P(\mathrm{eligible}\mid u,T)\,\mathbb{E}_{F\sim\mathrm{DKL}}
\left[I_q(H;Y\mid F)+\lambda\sum_h q_h I(\theta_h;Y\mid H=h,F)\right],
\qquad \lambda=0.25.
\]

- **Hypothesis term:** the expected information that the damage outcome provides about which family is appropriate.
- **Parameter term:** the expected information about a family's structural parameters conditional on that family. Its calibration slope and discrepancy distribution are integrated out in both predictive densities.
- **Eligibility factor:** the existing probability that the scheduled physical probe will satisfy the evidence contract.

Both terms are in nats. The default `search.parameter_information_weight = 0.25` is an explicit initial tradeoff, not a fraction of experiments and not an empirically optimized constant. At weight zero, the score reduces to the V6 hypothesis-information objective for the same bank, candidates, and random draws. At weight one, the unclipped exact quantities obey the information chain rule for the joint family/parameter target. Finite Monte Carlo estimates and posterior compression are recorded separately.

The parameter term can stay informative after family predictions become indistinguishable or one scientific family posterior becomes dominant. The design mixture keeps all four families in consideration. Scientific probabilities and parameter weights are updated from the actual eligible observation with their ordinary likelihoods; the design mixture never replaces the scientific posterior.

There is one waveform evaluation per adaptive generation. No paired physical comparisons, separate parameter-only campaign, or additional optimization objective is introduced. Charging speed and deposition fronts remain descriptive outputs, not the selection reward.

## Parameters and numerical approximation

The ten structural parameters are unchanged:

| Family | Learned structural parameters |
|---|---|
| C042 | Amplitude, onset voltage, zero voltage |
| C008 | Amplitude and three ordered voltage roots |
| Charge-gated current exposure | Charge threshold in Ah |
| Causal voltage memory | Onset voltage and memory time in seconds |

All declared prior bounds, prior distributions, normalizations, four equal initial family weights, calibration priors, and the damage-response definition remain as in V6. Every eligible observation updates all four families using all **1,024 scrambled-Sobol prior nodes per family**. Eight posterior representatives per family approximate prospective acquisition, keeping the DKL output dimension and computational budget manageable. V7 applies a fixed, reproducible permutation before systematic posterior resampling, avoiding an interaction between regularly spaced resampling positions and Sobol node order that could cluster the former representatives. Selected indices still identify the original full-grid nodes and align exactly with the DKL outputs. Duplicate representatives refer to the same structural state; they do not create additional parameter entropy.

The design target is the joint structural vector within a family, not ten independently optimized marginal variances. Parameter correlations and calibration confounding can leave individual intervals broad. The positive calibration slope and discrepancy are learned in inference but are nuisance parameters for the structural-information reward.

Fixed-grid effective sample size, boundary mass, and dominant-node weight remain visible. V7 does not interpret low grid ESS, a lower-bound pileup, or a flat grid median as proof of convergence. The existing memory-time prior still starts at 15 seconds; evidence pressing against that limit should motivate a separately justified prior/domain revision or numerical refinement, rather than a convergence claim.

The representative-order correction removes a specific sampling defect; eight representatives still do not exactly reproduce the full posterior predictive mixture. Independent oracle checks found remaining information-score compression error, distinct from Monte Carlo error. Candidate ranking was stable in a small synthetic comparison of eight and sixteen representatives, which is not a guarantee for physical campaign posteriors. The detailed checks are in [`validation_v7/independent_information_review.json`](validation_v7/independent_information_review.json). Longer physical runs alone do not remove this numerical approximation.

## Timing contrasts

V7 adds **30 and 60 seconds** to the existing readout choices of 150, 300, 450, and 600 seconds. The minimum waveform segment changes from 60 to **30 seconds** while retaining eight segments and the fixed 600-second scheduled horizon. Electrical trace output uses **one-second sampling**, and exact readout times are explicitly requested from the solver. Two distinct early-time anchors replace two random initialization draws within the existing initial budget.

These choices expose earlier charge-threshold and memory transients. They make informative designs available without asserting that every short experiment will be informative. The full scheduled waveform is still simulated; the full-probe eligibility contract is unchanged. A later physical termination can therefore make an earlier readout ineligible, and shorter readouts alone do not shorten the physical simulation to the readout.

A fresh reserved test stream is declared before learning (`reserved_design_seed_offset = 907007`). It retains the four physical-regime assessment strata, and all campaign forecasts are frozen before opening any reserved outcomes. This assessment is scoped to that declared test distribution. It is not comprehensive validation of every waveform or very short transient in the expanded design domain.

## What happens at each generation

1. Fit each family's structural-parameter posterior and relative scientific evidence from its unique eligible observations.
2. Construct eight posterior representatives for design and fit the joint DKL electrical-response model using the causal command prefix.
3. Generate candidates with the existing exact waveform algebra, mutations, crossover, and immigrants.
4. Forecast correlated functionals, compute both information components, and rank their eligibility-weighted sum.
5. Independently rerank the finalists with more Monte Carlo samples, save the prospective decision, and simulate the selected waveform.
6. Save the observed trace and parameter-feature sidecars; update the full scientific posterior; save the generation's parameter and hypothesis histories.

Held-out outcomes never enter these updates. Shared observations are deduplicated by physical waveform and observed prefix identity. A resumed pending decision is replayed as saved rather than reselected using later state.

## Plots and audit data

The notebook shows the usual hypothesis probabilities, design weights, selected waveforms, predictive checks, and physical fronts, plus:

- Hypothesis information, the weighted parameter contribution, and combined acquisition versus generation; unweighted parameter information is saved alongside them in CSV.
- Per-family contributions to the parameter-information term.
- Each structural parameter's mean, median, and conditional 95% interval through adaptive generations.
- A separate prior → initialization → final parameter comparison, so early learning is visible without flattening the adaptive zoom.
- Grid-resolution and boundary diagnostics.

Candidate pools and selected decisions retain the information components, raw Monte Carlo terms, clipping corrections, random seeds, posterior representatives, scientific and design weights, and eligibility forecasts. Saved contributions are estimates of prospective information; they are not measured causal shares of damage or guaranteed realized learning.

## Saving and recovery

New runs save under **`4 Hypothesis Based Discovery/results_v7/<run_id>`**. Every physical observation and posterior update is written locally. Incremental GitHub publication runs approximately every five minutes at safe boundaries and at major phase boundaries. The console prints the verified immutable commit and results URL. If publication cannot be verified after bounded retries, the run pauses with its local data preserved.

After a runtime reset, reopen the same V7 notebook revision, paste the last printed **verified results URL** into `RESUME_CHECKPOINT`, and Run all. Recovery verifies the executed implementation, profile, scientific configuration, environment, traces, parameter sidecars, and frozen forecasts. A saved profile is retained. New code or scientific settings require a fresh run.

V6's executed notebook is preserved under [`Exploratiory/v6_hypothesis_information/`](Exploratiory/v6_hypothesis_information/). Its existing results and source paths remain unchanged. Continue a V6 checkpoint with the matching archived V6 notebook; V7 rejects a V6 checkpoint rather than silently changing its acquisition.

## Interpretation

LIGHT is a workflow check. Review whether both acquisition terms are present, selection and posterior histories are saved, the new timing choices are feasible, and parameter-resolution warnings are visible before choosing MEDIUM. A stronger parameter-learning reward does not establish that all ten parameters are identifiable, that the DKL uncertainty is calibrated, or that any candidate family is physically adequate. Those are outcomes to assess from the new run's predictive and numerical diagnostics.
