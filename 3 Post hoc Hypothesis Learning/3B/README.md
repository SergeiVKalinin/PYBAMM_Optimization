# ShapeNet v15 · Pareto screening and joint refitting

[Open in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/ShapeNet_v15_Pareto_Refit.ipynb) · [Notebook](ShapeNet_v15_Pareto_Refit.ipynb) · [Archived v14 and v15 notebooks](Exploratory/Before_Pareto_Refit/) · [Earlier releases](Exploratory/Before_v14/)

For a first evaluation, select **Light** and choose **Runtime → Run all**. Section **8A** compares the original and refitted error–complexity fronts. The original diagnostics remain available.

For each target, training cohort and held-out campaign, the new analysis keeps the entire validation front and any equation whose error is within 10% of the best error at equal or lower complexity. It groups structurally equivalent equations and jointly refits the filter parameters and readout coefficients using only fitting data. It then rebuilds the front, applies the same band and reports held-out errors. The 10% band spans the full front, including both endpoints.

The verified ZIP includes `front_refit/` with the plots, original and reduced equation sets, refit history and replayable laws. Keep `FRONT_BAND = 0.10` for the default screen. This setting is independent of the physical waveform front and the knee indicator.

## What do dominated experiments teach us?

ShapeNet learns from 13,384 completed PyBaMM charges. Each waveform contains 512 paired voltage and current samples. The study compares **two discovery cohorts** using the same three held-out campaigns.

- **Pareto** uses only nondominated waveforms for training, early stopping and model selection.
- **All** uses every eligible waveform in the corresponding development partitions.

Both sets of locked models predict every waveform in the held-out campaign. On-front, off-front and current-reversal errors are evaluation breakdowns. Dominated experiments completed the charge. Aborted trials are outside this archive.

Each cohort gets separate neural and symbolic fits for **D1** (gross lithium deposition, mAh), **D3** (irreversible loss recorded as dead lithium, mAh) and **T** (charging time, s). Residual plated lithium **D2** enters the inventory checks. Neither the normalized-clock time model nor its controls receive duration. The primary time model learns a correction to a constant-charge estimate. The six neural normalization controls predict seconds directly.

## Choose one shared front

Minimize elapsed time and the selected deposition target within each campaign, pooling the waveform families. Keep ties at nondominated points. The table describes the pinned data before splitting or quarantining duplicate histories.

| Campaign | Completed | Time and D1 | Time and D3 | On both fronts |
|---|---:|---:|---:|---:|
| 42 | 4,409 | 84 | 95 | 4 |
| 12345 | 4,480 | 74 | 97 | 4 |
| 67890 | 4,495 | 73 | 103 | 6 |
| **Total** | **13,384** | **231** | **295** | **14** |

`FRONT_OBJECTIVE='D1'` is the default. Set it to `'D3'` to repeat the two-cohort study with a different front. The selected subset stays the same across all three prediction targets within a run. All 2,687 histories containing a negative current bin lie outside the default front. Differences in prediction reflect the combined effect of sample size, range and diversity. The experiment cannot separate those effects.

## Run

Select **Light**, **Medium**, **Full** or **Heavy** in the first control cell and use **Runtime → Run all**. Light is the default. The notebook installs PySR and uses checksum-verified data at pinned revisions. It needs no source files from the previous 3B folder. Use a persistent `RESULTS_PARENT` for longer runs and keep the same settings to resume. Optional public GitHub saving is disabled by default.

| Mode | Initial filters | Target penalties | Restarts | Updates per fit | PySR runs per bank |
|---|---:|---:|---:|---:|---:|
| Light | 64 | 3 | 1 | 140 | 1 |
| Medium | 128 | 5 | 2 | 320 | 1 |
| Full | 256 | 7 | 3 | 540 | 2 |
| Heavy | 512 | 9 | 5 | 800 | 3 |

The MLP, gates and filter parameters learn together from the first optimizer step. The objective combines prediction error, response diversity and scheduled sparsity. Softplus sharpness is trainable by default. The broad filter dictionary replaces descriptor mutation. PySR searches over 17 readout operators on the learned sparse banks. The six additional neural controls compare physical coordinates, global summaries, normalized current, normalized voltage, both normalized signals and the combination of shape and summaries.

## Read the results

- `tables/cohort_comparison.csv` gives paired errors and 95% waveform-group bootstrap intervals for continuous ShapeNet, ShapeNet retrained after pruning and PySR. A positive gain means All had lower error. Intervals condition on fitted models.
- `tables/law_pairs.csv` matches expressions, variable definitions, costs and template overlap across cohorts for each endpoint and campaign. The `Pareto/` and `All/` directories contain the complete expression trees and replayable JSON laws.
- `tables/cohort_ranking.csv` compares the actual D1 and D3 of three selected protocols against each endpoint's oracle under the observed charging deadline.
- `tables/cohort_normalization_summary.csv`, `cohort_attribution.csv`, `cohort_lag_controls.csv` and `cohort_low_exposure.csv` document representation and physical checks. These are retrospective diagnostics. A new physical intervention requires new simulator or experimental labels.
- Each cohort's `tables/trajectory_index.csv` identifies the exact optimizer states in the shared `trajectories/` directory. The archive includes checkpoints, parameter paths, selected steps, configuration and file hashes.

The original [v14 and v15 notebooks](Exploratory/Before_Pareto_Refit/) are archived. Their [v14](results_v14/) and [v15](results_v15/) results remain in place. Older notebooks, source, data and results are preserved under [Exploratory/Before_v14](Exploratory/Before_v14/). The [previous 3B layout](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/ffa9eb1dfc0029e91ed88a6a9a94626ebfd0c2df/3%20Post%20hoc%20Hypothesis%20Learning/3B) is available at its original revision.
