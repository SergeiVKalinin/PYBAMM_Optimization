# 3B · Learning a damage hypothesis from charging waveforms

[Open the executed notebook](Temporal_ShapeNet_3B.ipynb) · [Run in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/Exploratory/Temporal_ShapeNet_3B.ipynb) · [Metrics](results/metrics.csv) · [Selected equations](results/symbol_selected.csv) · [One-input equations](results/single_bank/symbol_selected.csv)

We trained a bank of analytical waveform descriptors, evolved small subsets, refitted the selected filters with a new MLP, then froze them and fitted PySR expressions. The only predictor inputs are time, terminal voltage and charging-positive current. The scalar label is **simulated gross lithium deposition in mAh** through the end of the charge. It is a proxy for damage. No assumptions about irreversibility or cycle life are required.

## What worked

The 24-filter network gave the best predictive accuracy. Learning descriptor parameters reduced pooled RMSE by 4.3% and improved all three test rotations. The GA reduced pooled RMSE by 5.5% against a random search with the same number of screened networks, winning two rotations. Compression to five or six filters increased error by 25.6% relative to the full trainable bank.

| Model | Inputs | RMSE (mAh) | MAE (mAh) | Window RMSE (mAh) |
|---|---:|---:|---:|---:|
| Fixed filters and ridge | 24 | 32.45 | 17.28 | 7.88 |
| Fixed filters and MLP | 24 | 21.07 | 6.63 | 2.51 |
| **Trainable filters and MLP** | **24** | **20.16** | **6.45** | **2.05** |
| Random subset and MLP | 4–6 | 26.79 | 11.43 | 11.07 |
| Genetic subset and MLP | 5–6 | 25.32 | 10.65 | 6.33 |
| PySR fitted to deposition | 2–4 used | 36.84 | 24.22 | 19.77 |
| PySR fitted to the compact MLP | 2 used | 37.82 | 21.67 | 17.92 |
| One exposure and MLP | 1 | 30.77 | 11.55 | 8.72 |
| One exposure and PySR fitted to deposition | 1 | 32.69 | 15.29 | 7.79 |
| One exposure and PySR fitted to its MLP | 1 | 34.03 | 16.12 | 4.48 |

The scores pool held-out predictions across 13,384 histories from three optimization seeds. Each rotation reserves a full seed for validation and a different full seed for testing. The 315-history diagnostic window uses the campaign's native electrical limits of 3.4–4.2 V and absolute current up to 15 A. The discovery seed's within-window mean alone yields 5.14 mAh RMSE in that window. Both the GA network and the direct symbolic fits have negative window R². The full learned network reaches 0.823 there.

![Predictive error across models and the restricted window](figures/01_scores.png)

## One recurring hypothesis

The three compact banks differ. All retain a current-dependent voltage threshold. When restricted to one descriptor, the GA retained the same initial filter each time. In this exploratory comparison, direct PySR on the single exposure beat direct PySR on the larger selected bank in every rotation. With $v=V/(1\,\mathrm{V})$, $j=I/(5\,\mathrm{A})$, $s=t/(3600\,\mathrm{s})$, and $S(z)=\log(1+\exp(65z))/65$, the exposure is

$$
x=\int_0^{T/(3600\,\mathrm{s})}S(v-u-aj)\,\max(j,0)^p\,ds.
$$

| Held-out seed | Intercept (V) | Shift (mV/A) | Power | Direct one-input PySR RMSE (mAh) |
|---:|---:|---:|---:|---:|
| 67890 | 4.0663 | 8.37 | 1.757 | 32.87 |
| 42 | 4.0622 | 8.49 | 1.743 | 33.85 |
| 12345 | 4.0552 | 8.86 | 1.730 | 31.31 |

For example, the model tested on seed 42 gives the following result in mAh, rounded for display.

$$
\widehat D=\max(0,\ 1132.566x+122.994\lvert3.74193x-0.514545\rvert-37.974).
$$

Its nonzero intercept at zero exposure limits its use at low deposition. Different initial conditions moved fitted thresholds toward 4.00 and 4.25 V. The 4.06 V result is conditional on the starting bank. Neither the fitted voltage nor its current dependence establishes a physical onset or an internal resistance.

![Two simulated charges and their cumulative exposure](figures/05_histories.png)

[Training and validation curves](figures/02_selection.png) · [Held-out parity plots](figures/03_parity.png) · [Thresholds and response curves](figures/04_threshold.png) · [Descriptor parameters](results/descriptors.csv) · [Validation fronts](results/fronts.csv)

## Run or inspect the study

Run the [notebook](Temporal_ShapeNet_3B.ipynb) from top to bottom. It reads the source files from this directory or fetches verified copies in Colab. The notebook writes to a separate directory per mode. The included outputs are an executed replay of the completed study.

| Mode | Network and search budget | Data requirements |
|---|---|---|
| `replay` | Verify 110 score rows and all 12 equations, redraw five figures | About 6 MB of archived outputs, no Julia |
| `light` | 1 test seed, 5 epochs, 24 screens per policy, 1 PySR start | Full cohort, abbreviated training |
| `study` | 3 test seeds, 30 epochs, 224 screens per policy and seed, 3 PySR starts | Budget used for the reported results |
| `full` | 3 test seeds, 80 epochs, 2,880 screens per policy and seed, longer symbolic search | Larger optional experiment |

Training reuses the [pinned campaign outputs](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/9f4d56da8d8d0bc3bf0f69578693a50a0b4948c1/2%20Evolutionary%20Control). The loader accepts validated `inputs/`, a local `Type_C_Analysis.zip`, or 96 checked public bundles totaling about 2.60 GB. It keeps distinct completed histories after initialization. Each native waveform is integrated into 512 equal-time bins. Binning can attenuate narrow peaks. Protocol metadata is used only for grouping and diagnostics. The model has no access to simulator state or instantaneous deposition rates.

The study used Python 3.12, CPU PyTorch, PySR 2.7.3, Julia 1.13.5 and SymbolicRegression.jl 2.7.2. The first PySR call may install Julia and compile packages. Exact floating-point trajectories and symbolic search results can vary by environment. Use archived outputs for exact study values.

### Local replay

From this directory, with NumPy, pandas and Matplotlib installed, run the commands below. They leave the published CSV files untouched.

```bash
python -m zipfile -e study.zip replay
python -m zipfile -e banks.zip replay
python verify.py replay/results
python plots.py replay/results replay/figures
python illustrate.py replay/results replay/figures examples
```

[study.zip](study.zip) includes per-history held-out predictions, neural weights in JSON, training histories, both search logs, sensitivities and competing equations. [banks.zip](banks.zip) contains six frozen tables with fit, validation and test labels. PySR alone can be repeated by passing the extracted `replay/results` and `replay/results/single_bank` folders separately to `symbol.py` with `--folder` and `--mode study`. Use a fresh extraction for new searches.

### Predict from a waveform

After local replay, install PyTorch and scikit-learn for neural inference. This example uses the held-out rotation for seed 42. Time must increase strictly. Positive current means charging. Negate the native PyBaMM current when supplying raw simulator data. The provided example CSVs already use charging-positive current.

```python
import pandas as pd
from predict_3b import predict

trace = pd.read_csv("examples/direct_DKL-GA_42_g001_p092.csv", float_precision="round_trip")
out = predict(trace.t_s, trace.voltage_V, trace.charge_current_A,
              test_seed=42, folder="replay/results")
print(out["learned_mlp"], out["ga"], out["one_pysr"])
# Approximately 193.54, 192.83, 212.11 mAh. Simulated deposition was 223.57 mAh.
```

### Retrain locally

Install the dependencies in `requirements.txt`. From this directory, the following Bash commands reproduce the study workflow. The alternative light run in the notebook exercises the same stages.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
python -c 'from data_3b import ensure_inputs; ensure_inputs()'
for fold in 0 1 2; do
    python run3b.py --mode study --fold "$fold" --folder new_study
done
python single.py new_study study
for fold in 0 1 2; do
    python sensitivity.py "$fold" study new_study
done
python symbol.py --mode study --folder new_study
python symbol.py --mode study --folder new_study/single_bank
python evaluate.py new_study study
python verify.py new_study --neural
python plots.py new_study new_figures
```

## Scope and intellectual context

The filters are initialized analytical families. Backpropagation learns their numerical parameters and the MLP weights. The genetic algorithm searches subsets of the 24 filters. Only PySR searches expression trees. No common bank is refitted using all three test groups. The one-descriptor and initialization checks are exploratory. Strictly prospective confirmation would require independent histories. The archive contains simulated waveforms generated during optimization, with shared physics and related histories. Transfer to real cells or a different simulator setting remains untested.

The approach draws on [Raghavan and Kalinin's evolutionary spatial descriptors](https://arxiv.org/abs/2611.06811) and [ShapeNets](https://arxiv.org/abs/2612.32238). [MAGNETS](https://arxiv.org/abs/2512.03578) and [BuckiNet](https://doi.org/10.1038/s43588-022-00355-5) provide the background for learned time aggregation and dimensional consistency. We use fixed reference scales and internal controls. [PySR](https://arxiv.org/abs/2305.01582) supplies the final symbolic search.
