# 4 · Hypothesis Based Discovery

## Active notebook: V6

**[Open V6 in Colab — LIGHT is selected](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v6.ipynb)**

[Notebook](Active_Hypothesis_GA_DKL_v6.ipynb) · [Run guide](README_Active_Hypothesis_V6.md) · [Development source](active_v6/src/) · [Validation](validation_v6/)

V6 combines a genetic algorithm, joint deep kernel learning, and epsilon-mixture experimental design. The objective is to distinguish four damage hypotheses. Each eligible observation updates the hypothesis probabilities and the numerical parameters inside every functional. The workflow uses Hold, Ramp, Lagrange, and Fourier waveforms with current or voltage control.

The notebook has two controls: `RUN_PROFILE` and an optional `RESUME_CHECKPOINT`. Add the Colab secret `GITHUB_TOKEN` with repository Contents read/write permission, grant notebook access, and choose **Runtime → Run all**.

The entire implementation is visible as ordinary Python code cells in the notebook. It executes without loading custom project modules. The separate development source is provided for maintenance and tests.

| Profile | Study time budget | Seeds | Adaptive generations per family/seed | Planned physical attempts |
|---|---:|---:|---:|---:|
| **LIGHT — default** | 30 min | 1 | 8 | 64 |
| MEDIUM | 2 h | 3 | 20 | 480 |
| FULL | 12 h | 3 | 120 | 1,680 |
| HEAVY | 24 h | 3 | 240 | 3,120 |

Generation counts are caps. The run finishes at the cap or stops adaptive discovery at the elapsed-time boundary, reserving time for frozen held-out evaluation, reporting, and saving. A fast machine can finish earlier. Installation and setup are additional; the budget is a cooperative execution limit, not a guarantee against a slow individual solve or network request. HEAVY can continue across sessions from a verified checkpoint.

### What changed

- Cached deterministic waveform algebra, bounds, encodings, and identities.
- One active epsilon-mixture acquisition calculation; independent finalist reranking remains.
- Smaller GA search populations, with identical scientific inference settings across profiles.
- Round-robin advancement across families and seeds.
- Full 1,024-node parameter inference in every mode; eight posterior representatives per hypothesis for candidate ranking.
- Incremental GitHub updates, compressed journal chunks, bounded retries, and visible verified checkpoints.
- Progress plots and complete parameter-evolution reports.

Results are written under `results_v6/<run_id>/`. Every checkpoint preserves the actual data and exact source. If a remote save cannot be verified after retries, the notebook pauses with its local data preserved. Paste the last verified results URL into `RESUME_CHECKPOINT` to recover in a fresh runtime. [Recovery and output details](README_Active_Hypothesis_V6.md#saving-and-recovery).

### Scientific interpretation

The hypotheses are C042, C008, charge-gated exposure, and causal voltage memory. Their ten internal numerical parameters, calibration slopes, and discrepancy distributions are learned. Design weights are `q = 0.8 p + 0.05`; scientific probabilities remain separate. Hypotheses use only measured voltage, current, and causal electrical history.

Reserved test outcomes never update a hypothesis or DKL model. LIGHT verifies the connected workflow. Its model winner is not sufficient evidence of a physical law. Larger studies report held-out predictive adequacy, parameter-grid effective sample size, boundary mass, and differences between search seeds.

## Archived notebooks and existing results

- **[Executed V5 notebook](Exploratiory/v5_epsilon_mixture/Active_Hypothesis_GA_DKL_v5.ipynb)** · [V5 Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v5_epsilon_mixture/Active_Hypothesis_GA_DKL_v5.ipynb) · [V5 results](results_v5/) · [V5 source](active_v5/) · [Historical V5 guide](README_Active_Hypothesis_V5.md).
- [V4 three-policy archive](Exploratiory/v4_three_policy_benchmark/) · [V4 results](results_v4/) · [V4 source](active_v4/).
- [V3 fixed-functional-parameter archive](Exploratiory/v3_fixed_functional_parameters/).
- [Historical V2 notebook](Active_Hypothesis_GA_DKL_v2.ipynb) · [V2 recovery notebook](Active_Hypothesis_GA_DKL_v2_Resume_FULL.ipynb).
- [Other exploratory notebooks](Exploratiory/).

V5's code cells, saved execution outputs, and metadata are preserved in its archived notebook. Its first documentation badge points to the relocated file. Existing result directories remain at their original paths. V6 starts a fresh study; earlier checkpoints continue through their matching archived source.

[Project overview](../README.md)
