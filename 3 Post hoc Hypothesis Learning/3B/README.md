# 3B · Evolutionary ShapeNet

[Open the new notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/Evolutionary_ShapeNet_v2.ipynb) · [View notebook](Evolutionary_ShapeNet_v2.ipynb) · [Previous notebook and results](Exploratory/)

The notebook learns analytical descriptors of a voltage and current history, evolves compact descriptor banks, and fits symbolic hypotheses for the simulated gross lithium deposition endpoint. The ten-filter tutorial is already executed. Run the remaining experiment with the controls in the first code cell.

## Run it

1. Select `MODE` and `PRUNING_INTENSITY` independently. The default is Light with light compression. To compare the two compression intensities, leave the run size, base seed, label and correlation threshold unchanged.
2. For a long Colab run, choose a GPU and enable `SAVE_TO_DRIVE`. The default stores results in the current runtime. Drive persistence uses `MyDrive/PyBaMM_3B_v2/runs`. No GitHub token is needed.
3. Run all cells. If the session disconnects, reopen with the original settings and the same storage. Progress is recorded every four offspring, at generation and refit boundaries, and after every PySR target. The initial pretraining block repeats if interrupted before its checkpoint. Use a fresh `RUN_LABEL` for an independent run.
4. Keep `RUN_PYSR` enabled for equations. You can disable it for an initial neural comparison and enable it later with the same label. Each symbolic search uses Julia and may need several minutes of compilation. The optional final cell can package the run as a ZIP.

| Run size | Initial filters | Population | Generations | Restarts | Bank size | Joint updates per child | Refitting epochs | Total candidate fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Light | 24 | 16 | 7 | 2 | 1–6 | 110 | 18 | 672 |
| Full | 128 | 64 | 20 | 5 | 1–12 | 200 | 60 | 19,200 |
| Heavy | 128 | 64 | 100 | 5 | 1–12 | 200 | 60 | 96,000 |

All counts include generation zero and three held-out seed rotations. The only budget change between Full and Heavy is the generation count. The Light search adds joint optimization of each new child's analytical parameters to the earlier screening design. The 40-step readout warm-up precedes the stated joint updates. Heavy can require multiple sessions. Use the first restart's measured cost to estimate runtime on your hardware.

## Pruning and fusion

| Requested operation | Light intensity | Heavy intensity |
|---|---:|---:|
| Cluster pruning | 5% | 20% |
| Same-family fusion | 10% | 30% |
| Addition | 10% | 5.882% |
| Deletion | 10% | 5.882% |
| Replacement | 10% | 5.882% |
| Crossover | 15% | 8.824% |
| Duplication and divergence | 15% | 8.824% |
| Numerical mutation | 10% | 5.882% |
| Structural mutation | 10% | 5.882% |
| Immigration | 5% | 2.941% |

The other eight probabilities equal their relative weights times the remaining mass divided by 85. The code normalizes before sampling. Printed percentages are rounded. The controls specify the probability of requesting each move for an offspring after initialization, not the fraction of genes that must be removed.

- **Pruning** collapses each complete-link cluster for which every pair has absolute training-set Pearson correlation at least `PRUNE_CORR`, initially 0.99. A representative is retained and refined. The original parent still competes with the new child. Exact duplicate genes collapse automatically.
- **Fusion** averages compatible parameters within a family. Time constants use their geometric mean. If no eligible within-bank pair exists, blending across parents can preserve bank size. Infeasible moves generate an immigrant. Requested, realized and surviving operations are logged separately.
- **Inheritance** carries fitted analytical parameters into offspring. Each new bank receives a fresh MLP. NSGA-II survival uses discovery holdout RMSE, descriptor count and a weighted expression cost. Quadratic ridge error is a separate diagnostic. The expression grammar is bounded to the 14 or 18 implemented families.

## What to inspect

The tutorial follows the ten descriptors over 30 epochs. It shows prediction errors, response curves, parameter changes and correlations. Evolutionary dashboards show error, complexity, family frequencies, diversity, effective rank, cost, genealogy, requests and survival. The candidate inspector compares inherited and fitted parameter values. The output tables record the change relative to the first parent, including the low-deposition window when available.

Each rotation uses one seed for discovery, one for validation and one for testing. The lowest inner-error candidate per size across restarts receives a joint refit. Validation selects the smallest size within 2% of the best validation RMSE. Both this bank and a one-gene alternative are frozen before fitting direct and distilled [PySR](https://arxiv.org/abs/2305.01582) equations. The single-fold tutorial curves are internal training diagnostics. Only `metrics.csv` and `heldout.csv` give the final held-out comparisons after a run.

## Data and reproducibility

The [40.9 MB cache](data/) contains eleven checksum-verified parts of one ZIP with `inputs/waveforms.npz` and `inputs/groups.csv`. It reproduces the 13,384 completed histories in the public [original campaign snapshot](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/9f4d56da8d8d0bc3bf0f69578693a50a0b4948c1/2%20Evolutionary%20Control). Time, realized terminal voltage and charging-positive current are the only predictor inputs. Protocol information is used for bookkeeping, never as a predictor. The outcome is a simulator proxy. Transfer to experimental cells remains untested.

Colab fetches [versioned Python modules](src/) and verifies their hashes. A local copy can run from this directory with `requirements.txt` and a Jupyter kernel. To rebuild from 96 original bundles, choose `REBUILD_RAW` with an empty input cache, or supply the previous Type C archive using `TYPE_C_ZIP`.

To run the CPU tests from this directory, use `PYTHONPATH=src python -m unittest discover -s tests -v`. These cover the budgets, operation probabilities, gene inheritance, pruning, fusion, selection, gradients and recovery from a partial generation.
