# Three ShapeNet objectives for battery charging

[Open in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/ShapeNet_Three_Targets.ipynb) · [Notebook](ShapeNet_Three_Targets.ipynb) · [Pilot archive](results_three_targets/pilot_three_light_light_771_pilot01/) · [Previous study](Evolutionary_ShapeNet_v2.ipynb)

## Project principle

Keep **quantitative damage prediction** and **identification of favorable waveforms** separate. A monotone bias can leave every rank intact. Small average error can still conceal mistakes among the best few candidates. Report both tasks independently in subsequent waveform studies. A third objective, **charging time**, has its own information boundary.

| Objective | Model | Primary check |
|---|---|---|
| D | Estimate simulated gross lithium deposition in mAh from the realized waveform | Compare RMSE and bias overall and in the restricted electrical window |
| R | Learn an ordering with pairwise comparisons from fitting rows | Compare direct ranking against sorting by predicted D. Report lowest-ten recovery and excess mAh per held-out campaign |
| T | Estimate total minutes from 20% to 80% SOC using only the first ten minutes | Compare MAE with a training-median forecast. Check interval coverage and deadline violations |

The early models receive only the recorded voltage and charging-positive current for 600 seconds. These inputs have a common five-second grid and contain no terminal timestamp, final SOC, true duration or protocol metadata. Final time and the full-window flag can define a retrospective candidate set. They cannot filter an early decision. The early joint model and three early specialists allow that distinction to be tested.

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

Set MODE to light, medium, full or heavy, targeting 30 minutes, 2 hours, 8 hours or 24 hours. Each includes all rotations. The number of generations is calculated from the first three populations and saved. Leave PILOT off. Light uses signed, linear and hinge candidates. The larger modes add PySR by default. INTENSITY independently chooses 5% pruning and 10% fusion or 20% pruning and 30% fusion.

Use the Colab secret **GITHUB_TOKEN** with repository Contents read and write access. Run all cells. The notebook writes to a new directory under [results_three_targets](results_three_targets/). Reuse the same controls and RUN_LABEL to recover verified checkpoints. Change RUN_LABEL for a fresh comparison. No Drive mount is used.

## Audit trail

- [Settings](results_three_targets/pilot_three_light_light_771_pilot01/settings.json), [file manifest](results_three_targets/pilot_three_light_light_771_pilot01/progress.json), [splits](results_three_targets/pilot_three_light_light_771_pilot01/partitions.csv) and [budget](results_three_targets/pilot_three_light_light_771_pilot01/budget.json)
- [Regression and time errors](results_three_targets/pilot_three_light_light_771_pilot01/errors.csv), [ranking](results_three_targets/pilot_three_light_light_771_pilot01/ranking_summary.csv), [early decisions](results_three_targets/pilot_three_light_light_771_pilot01/early_decisions.csv) and [held-out predictions](results_three_targets/pilot_three_light_light_771_pilot01/heldout.csv)
- [Descriptor parameters](results_three_targets/pilot_three_light_light_771_pilot01/features.csv), [selection fronts](results_three_targets/pilot_three_light_light_771_pilot01/fronts.csv), [symbolic formulas](results_three_targets/pilot_three_light_light_771_pilot01/equations.csv) and [first ranking generation](results_three_targets/pilot_three_light_light_771_pilot01/fold_67890/R/restart_00/generation_000.json)

The three prefix600 shards in data form one checksum-verified NPZ. The notebook includes the exact builder from 96 pinned campaign archives. Only samples up to the ten-minute cutoff are used for interpolation. The last pre-cutoff observation is held to the boundary where needed. The maximum hold was 2.005 seconds.
