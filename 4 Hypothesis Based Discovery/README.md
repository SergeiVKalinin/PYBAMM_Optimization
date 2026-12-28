# 4 · Hypothesis Based Discovery

## Active notebook: V7

**[Open V7 in Colab — LIGHT is selected](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v7.ipynb)**

[Notebook](Active_Hypothesis_GA_DKL_v7.ipynb) · [Run guide](README_Active_Hypothesis_V7.md) · [Development source](active_v7/src/) · [Validation](validation_v7/)

V7 selects waveforms to learn both which damage hypothesis is supported and which numerical parameters inside each hypothesis are supported. It combines the existing exact waveform algebra, genetic algorithm, joint deep kernel learning, and epsilon-mixture design weights. Its acquisition is **hypothesis information + 0.25 × structural-parameter information**, averaged over DKL forecasts and weighted by physical eligibility.

The four families remain C042, C008, charge-gated exposure, and causal voltage memory. Every unique eligible observation updates all four scientific family probabilities and their internal parameter posteriors. Scientific weights remain distinct from the design mixture `q = 0.8 p + 0.05`.

The notebook is self-contained with ordinary, visible Python code cells. It does not load external project modules or execute packaged source strings. Add the Colab secret `GITHUB_TOKEN` with repository Contents read/write permission, grant notebook access, choose the profile, and select **Runtime → Run all**.

| Profile | Study execution budget | Seeds | Adaptive generations per family/seed | Maximum planned physical attempts |
|---|---:|---:|---:|---:|
| **LIGHT — default** | 30 min | 1 | 8 | 64 |
| MEDIUM | 2 h | 3 | 20 | 480 |
| FULL | 12 h | 3 | 120 | 1,680 |
| HEAVY | 24 h | 3 | 240 | 3,120 |

All four waveform grammars are included. Generation counts are caps. The study reserves time for frozen validation and publication, and can finish earlier. Installation/preflight are additional; very slow individual calculations or network activity can overrun the cooperative time boundary. HEAVY is resumable across runtime sessions.

### New in V7

- Explicit information reward for structural parameters, with calibration slope and discrepancy marginalized as nuisance quantities.
- Separate saved hypothesis, parameter, and weighted-combined acquisition components and per-family contributions.
- Corrected posterior-representative sampling so regular resampling positions cannot alias the Sobol grid's original order.
- Readouts at 30 and 60 seconds in addition to 150, 300, 450, and 600 seconds; 30-second minimum segments and one-second electrical sampling.
- Two early-time anchors inside the existing initialization budget.
- Parameter means, medians, and uncertainty bands through generations, plus a separate prior → initialization → final comparison.
- A fresh reserved test stream; the existing four-regime assessment and frozen-outcome protocol are retained.

The scientific priors and 1,024-node posterior grids are unchanged. Eight posterior representatives per family keep prospective scoring tractable. Parameter information is an approximation on that support; grid ESS, boundary mass, predictive adequacy, and search-seed differences remain essential diagnostics.

Results are written under `results_v7/<run_id>/`. Local saving occurs after every evaluation/update; verified incremental GitHub checkpoints occur approximately every five minutes at safe boundaries and at major phase boundaries. Paste a verified results URL into `RESUME_CHECKPOINT` to recover through the same notebook revision. See the [run guide](README_Active_Hypothesis_V7.md#saving-and-recovery).

LIGHT checks the workflow and diagnostics. It cannot by itself establish convergence, identifiability, or a correct physical damage law. The new acquisition makes parameter-sensitive experiments valuable without assuming they will resolve every uncertainty.

## Archived notebooks and existing results

- **[Executed V6 notebook](Exploratiory/v6_hypothesis_information/Active_Hypothesis_GA_DKL_v6.ipynb)** · [V6 Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v6_hypothesis_information/Active_Hypothesis_GA_DKL_v6.ipynb) · [V6 results](results_v6/) · [V6 source](active_v6/) · [Historical guide](README_Active_Hypothesis_V6.md).
- [Executed V5 notebook](Exploratiory/v5_epsilon_mixture/Active_Hypothesis_GA_DKL_v5.ipynb) · [V5 results](results_v5/) · [V5 source](active_v5/) · [Historical guide](README_Active_Hypothesis_V5.md).
- [V4 three-policy archive](Exploratiory/v4_three_policy_benchmark/) · [V4 results](results_v4/) · [V4 source](active_v4/).
- [V3 fixed-functional-parameter archive](Exploratiory/v3_fixed_functional_parameters/).
- [Historical V2 notebook](Active_Hypothesis_GA_DKL_v2.ipynb) · [V2 recovery notebook](Active_Hypothesis_GA_DKL_v2_Resume_FULL.ipynb).
- [Other exploratory notebooks](Exploratiory/).

V6's code, saved outputs, and metadata are preserved in its archive. Existing results retain their original paths. V7 starts a fresh study; earlier checkpoints use their matching archived source.

[Project overview](../README.md)
