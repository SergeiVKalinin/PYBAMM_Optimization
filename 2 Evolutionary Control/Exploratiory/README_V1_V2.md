# 2 Evolutionary Control

## Active notebook

[Evolutionary_Grammar_Search.ipynb](Evolutionary_Grammar_Search.ipynb) is a self-contained mixed-current/voltage charging experiment with four fixed grammar families.

[Open in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/2%20Evolutionary%20Control/Evolutionary_Grammar_Search.ipynb)

Select `RUN_PROFILE = "LIGHT"` or `"FULL"` in the first code cell and **Run all** in a fresh Python 3.11–3.13 runtime. No previous notebook, dataset, or numerical results are loaded. The complete implementation is embedded in readable code cells; temporary Python modules are created from those cells at execution time. The tested environment is Python 3.12, PyBaMM 26.3.0, pybammsolvers 0.6.0, CasADi 3.7.2 and CPU Torch 2.7.1. Actual installed versions are exported with each run.

## Four fixed grammars

Every segment uses either current control or voltage control. Endpoints of adjacent segments are independent, and the **complete battery state** carries through control changes.

| Campaign grammar | Segment representation | Defaults |
|---|---|---|
| Holds | Constant level | One level per segment |
| Ramps | Independent start and end values | Two endpoint values |
| Lagrange | Linear combination of interpolation basis functions at fixed Chebyshev–Lobatto nodes | Degree 3, four nodal coefficients |
| Fourier | Independent endpoint ramp plus sine and shifted-cosine terms that vanish at both endpoints | Two harmonics, six coefficients |

The Fourier waveform is

\[
u(\tau)=a_0+(a_1-a_0)\tau+\sum_{k=1}^{H}\left[b_k\sin(2\pi k\tau)+c_k(\cos(2\pi k\tau)-1)\right].
\]

This removes the equal-start/end restriction of a periodic Fourier series. All four families admit constant special cases, allowing physically identical initial protocols in every campaign. There is **no grammar expansion or cross-family mutation**.

Evolution changes levels, endpoints, coefficients and durations; inserts/deletes, splits/merges and reorders segments; changes control mode using an explicit unit mapping; and performs sequence crossover. Only adjacent segments with the same control mode can be merged. Approximation errors from projection into the fixed family are recorded. There is no pointwise waveform clipping to hide polynomial or Fourier overshoot.

## Physical experiment and stopping rule

- DFN model with the OKane2022 parameter set.
- Isothermal 298.15 K, with no temperature optimization.
- Partially reversible lithium plating; constant SEI. SEI growth, particle cracking, loss of active material and porosity evolution are disabled and explicitly listed in the mechanism registry.
- Default initial/target stored-charge states: 0.20 and 0.80, configurable in the first cell.
- The stored-charge proxy is calibrated using the negative-electrode volume-average concentration at the fresh-cell initial and target states. It is not a universal full-cell SOC measurement.
- A root-located event stops at the target. Time-to-target is finite only for target-reaching outcomes. Native model events can stop a run earlier; partial trajectories and available measurements are preserved.
- Negative current charges the cell, following PyBaMM's sign convention.
- Sampling bounds default to −15 to 0 A and 3.4 to 4.2 V. Native voltage cutoffs are 2.5/4.21 V. A 15 A diagnostic current threshold and 3.4–4.2 V diagnostic window are flags, not waveform rejection rules.

Damage statistics are cumulative positive local **net deposition**, peak active plated-lithium inventory, added dead-lithium inventory, and active-inventory time integral. All four are plating-related; this model does not measure every degradation mechanism or predict cycle life. Inventory balance, state continuity, command tracking, peak current/voltage, charge throughput and available auxiliary variables are also stored. Numerical failures are not labeled as measured damage.

## Search and evaluation budget

The default comparison is four grammars × Random, GA, and DKL-GA, with a common simulated initial library. Each generation produces 96 unique eligible candidates and evaluates six. DKL-GA uses four highest UCB scores (`beta=1`) and two uniformly random remaining candidates. DKL jointly trains a neural feature encoder and an exact RBF Gaussian process. Every segment is encoded explicitly, preserving short segments and boundaries.

| Preset | Shared initial evaluations | Generations/campaign | Selected/campaign | Maximum candidate simulator calls/seed | Mesh points | Output period |
|---|---:|---:|---:|---:|---:|---:|
| LIGHT | 12 | 2 | 12 new | 156 | 12 | 5 s |
| FULL | 24 | 20 | 120 new | 1,464 | 20 | 2 s |

There are two additional calibration calls. Exact deterministic cache hits can reduce the actual simulator-call count, including shared controls across seeds. Logical campaign rows, physical calls, cache hits and proposal counts are separately reported. Primary method comparisons use equal logical evaluation budgets; shared-cache wall times depend on campaign ordering.

The target-reaching scalar reward is `-time_min/180 - log1p(gross_mAh/50)`, configurable in the resolved settings. Incomplete-charge and numerical-failure penalties are −10 and −20 respectively, with an additional normalized SOC shortfall. These algorithmic penalties are stored separately from physical time and damage. The hypervolume reference is independently fixed at 180 min and 100 mAh. DKL uncertainty is conditional on its fitted encoder and hyperparameters.

LIGHT is an execution and qualitative check. FULL uses a larger budget and finer resolution. Compare methods within the same profile and use independent seeds for scientific conclusions. The observed Pareto fronts under one scalar preference are not exhaustive fronts or proofs of global optimality.

## Outputs and GitHub publication

Each execution creates a unique `results/<run_id>/` directory with:

- Configuration, environment, exact embedded source and hashes, calibration, mechanism registry and manifest.
- Every candidate proposal, prediction, uncertainty, acquisition value and selection reason.
- Every evaluation, including incomplete/failed attempts, and compressed full/partial traces.
- Separate physical evaluation and logical campaign-history tables.
- Pareto fronts, progress, outcome distributions, candidate-pool histograms and latent PCA plots.
- Representative protocols with **blue current-control** and **green voltage-control** backgrounds.
- Automatic `report.md`, a portable ZIP, and latest checkpoint recovery data. Automatic continuation from a checkpoint is not implemented in this version.

In Colab, add a secret named **`GITHUB_TOKEN`**, restricted to this repository with **Contents: read and write**, and allow this notebook to access it. In local Jupyter, provide the token through the environment. Do not put a token into notebook code.

`GITHUB_MODE="auto"` publishes when a credential is available and otherwise keeps a complete local result bundle. `"required"` verifies a small manifest commit before the campaign and stops if publication is unavailable. `"off"` performs local execution only. The default destination is:

`SergeiVKalinin/PYBAMM_Optimization/2 Evolutionary Control/results/<run_id>/`

The exporter preserves the current repository tree, makes a non-forced commit, retries concurrent branch updates and verifies the committed manifest. Failed optional uploads preserve local results; the final retry cell can publish them without another simulation campaign. A ChatGPT GitHub connection is separate from a Colab runtime credential.

## Executing from a command line

The optional [run_notebook.py](run_notebook.py) runner captures all notebook output cells:

```bash
python -m pip install nbclient nbformat ipykernel
python run_notebook.py --profile LIGHT
```

In environments that prohibit local Jupyter sockets, `--engine ipython` executes the cells in a fresh IPython process and captures the rich outputs. The execution engine is explicitly recorded. In ordinary Colab/Jupyter, use Run all directly.

## Recorded verification

The [results index](results/README.md) links to the executed LIGHT campaign, its complete numerical results and validation evidence. Physical checks cover all four mixed-control representations, state continuity, target-event stopping, partial failure retention, and a single current hold versus an equivalent split hold. Separate four-protocol checks verify the FULL numerical settings; they are not a FULL optimization campaign.

## Archived starting points

- [Hybrid_GA_DKL_Four_Pareto_Fronts_v2_30_generations.ipynb](Exploratiory/Hybrid_GA_DKL_Four_Pareto_Fronts_v2_30_generations.ipynb)
- [Hybrid_GA_DKL_Four_Pareto_Fronts_v1.ipynb](Exploratiory/Hybrid_GA_DKL_Four_Pareto_Fronts_v1.ipynb)

[Return to the project overview](../README.md)
