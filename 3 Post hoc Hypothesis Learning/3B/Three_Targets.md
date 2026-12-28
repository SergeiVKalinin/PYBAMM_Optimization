# Three ShapeNet objectives for battery charging

[Open in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/Exploratory/ShapeNet_Three_Targets.ipynb) · [Notebook](Exploratory/ShapeNet_Three_Targets.ipynb) · [Pilot archive](results_three_targets/pilot_three_light_light_771_pilot01/) · [Previous study](Exploratory/Evolutionary_ShapeNet_v2.ipynb)

## Project principle

Keep **quantitative damage prediction** and **identification of favorable waveforms** separate. A monotone bias can leave every rank intact. Small average error can still conceal mistakes among the best few candidates. Report both tasks independently in subsequent waveform studies. A third objective, **charging time**, has its own information boundary.

| Objective | Model | Primary check |
|---|---|---|
| D | Estimate simulated gross lithium deposition in mAh from the realized waveform | Compare RMSE and bias overall and in the restricted electrical window |
| R | Learn an ordering with pairwise comparisons from fitting rows | Compare direct ranking against sorting by predicted D. Report lowest-ten recovery and excess mAh per held-out campaign |
| T | Estimate total minutes from 20% to 80% SOC using only the first ten minutes | Compare MAE with a training-median forecast. Check interval coverage and deadline violations |

The early models receive only the recorded voltage and charging-positive current for 600 seconds. These inputs have a common five-second grid and contain no terminal timestamp, final SOC, true duration or protocol metadata. Final time and the full-window flag can define a retrospective candidate set. They cannot filter an early decision. The early joint model and three early specialists allow that distinction to be tested.

## Expression complexity and accuracy in Light

[All 13,384 histories](results_three_targets/three_light_light_771_run01/pareto_v1/fronts.png) · [315 histories in the electrical window](results_three_targets/three_light_light_771_run01/pareto_v1/window.png) · [Numerical fronts](results_three_targets/three_light_light_771_run01/pareto_v1/fronts.csv) · [Exact formulas by budget](results_three_targets/three_light_light_771_run01/pareto_v1/selections.csv)

Section 8 of the notebook compares 2,201 candidate fits across 45 refitted banks and nine 24-filter specialists. Each expression pays for the distinct descriptors it actually uses, their numerical parameters, the symbolic operations and the coefficients. See [scoring conventions](results_three_targets/three_light_light_771_run01/pareto_v1/settings.json). The bars on the plots split the average cost into descriptor and regressor contributions.

| Objective | Points on full-cohort front | Budget at lowest validation RMSE | Held-out RMSE at that budget |
|---|---:|---:|---:|
| D · accumulated deposition | 16 | 72 | 36.65 mAh |
| R · waveform ranking | 4 | 11 | 3.03 percentile points |
| T · time to 80% SOC | 16 | 52 | 16.86 min |

In each rotation, choose the lowest validation RMSE within each complexity cap. Pool squared errors by row count across the three held-out campaigns. The test curve can rise when the validation curve falls. R compares average tied ranks divided by the number of cases in each campaign and domain. The [shortlist metrics](results_three_targets/three_light_light_771_run01/pareto_v1/shortlist.csv) give a separate check on recovery of the best waveforms.

Every ranking rotation selects a single moving-threshold integral at budget 11 on the full cohort. The fitted voltage intercepts range from 4.034 to 4.049 V and the current exponents from 1.89 to 1.92. These are parameters of a predictive model. Evidence for a physical onset would require an independent experiment.

[All candidates](results_three_targets/three_light_light_771_run01/pareto_v1/candidates.csv) · [Individual fronts](results_three_targets/three_light_light_771_run01/pareto_v1/front_by_seed.csv) · [Archive guide](results_three_targets/three_light_light_771_run01/pareto_v1/method.json) · [Checkpoint manifest](results_three_targets/three_light_light_771_run01/pareto_v1/progress.json)

Each new run checkpoints the numerical input matrix and equations for every bank. Each validation front is frozen before its test predictions are computed. The separate `pareto_v1` directory preserves the parent run's original GA fronts, metrics and training history.

## Two-generation pilot

This pilot ran the three test rotations, 21 base models, 144 candidate banks and 45 refits on 13,384 target-reaching simulations. Its two generations include initialization. It tests the implementation and supplies preliminary results. It does not measure a full timed preset. GitHub publishing followed the local pilot. Future Colab runs checkpoint progressively.

| Question | Preliminary result |
|---|---|
| Absolute damage | The completed-waveform specialist returned 42.25 mAh RMSE. Its eight epochs give it a smaller training budget than the earlier 30-epoch reference. |
| Choosing waveforms | Within the 315-history window, sorting by the fitted damage model recovered 20 of 30 lowest-deposition histories. The dedicated neural ranker recovered 25 and the compact ranking formulas recovered 28. A fixed 4.10 V exposure also recovered 28. |
| Forecasting duration | The single-task early model returned 8.70 minutes MAE against 13.49 for the median control. The nominal 90% intervals covered 90.1% of cases and averaged 36.8 minutes wide. |
| Early decisions | Filtering by estimated time and sorting by the early specialist ranker missed a 75-minute deadline in 10 of 30 selections. Using the upper interval endpoint reduced this to 1 of 30 in the same retrospective comparison. |

![Pilot performance by objective](results_three_targets/pilot_three_light_light_771_pilot01/scorecards.png)

The fixed exposure is a strong control. The evidence does not yet establish an advantage of the evolved formulas over it. Only successful simulations are present. This study neither measures failure to reach the target nor validates real-cell aging. A prospective test requires fresh campaigns.

## Running and resuming

Set MODE to light, medium, full or heavy, targeting 30 minutes, 2 hours, 8 hours or 24 hours. Each includes all rotations. The number of generations is calculated from the first three populations and saved. Leave PILOT off. Light uses signed, linear, hinge and sparse additive candidates. The larger modes add PySR by default. INTENSITY independently chooses 5% pruning and 10% fusion or 20% pruning and 30% fusion.

Use the Colab secret **GITHUB_TOKEN** with repository Contents read and write access. Run all cells. The default controls reopen the completed Light study under [results_three_targets](results_three_targets/). Reuse the same controls and RUN_LABEL to recover verified checkpoints. Change RUN_LABEL for a fresh comparison. No Drive mount is used.

## Audit trail

- [Settings](results_three_targets/pilot_three_light_light_771_pilot01/settings.json), [file manifest](results_three_targets/pilot_three_light_light_771_pilot01/progress.json), [splits](results_three_targets/pilot_three_light_light_771_pilot01/partitions.csv) and [budget](results_three_targets/pilot_three_light_light_771_pilot01/budget.json)
- [Regression and time errors](results_three_targets/pilot_three_light_light_771_pilot01/errors.csv), [ranking](results_three_targets/pilot_three_light_light_771_pilot01/ranking_summary.csv), [early decisions](results_three_targets/pilot_three_light_light_771_pilot01/early_decisions.csv) and [held-out predictions](results_three_targets/pilot_three_light_light_771_pilot01/heldout.csv)
- [Descriptor parameters](results_three_targets/pilot_three_light_light_771_pilot01/features.csv), [selection fronts](results_three_targets/pilot_three_light_light_771_pilot01/fronts.csv), [symbolic formulas](results_three_targets/pilot_three_light_light_771_pilot01/equations.csv) and [first ranking generation](results_three_targets/pilot_three_light_light_771_pilot01/fold_67890/R/restart_00/generation_000.json)

The three prefix600 shards in data form one checksum-verified NPZ. The notebook includes the exact builder from 96 pinned campaign archives. Only samples up to the ten-minute cutoff are used for interpolation. The last pre-cutoff observation is held to the boundary where needed. The maximum hold was 2.005 seconds.
