# 3B · ShapeNet for damage prediction and distinct waveform selection

[Run version 5 in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/ShapeNet_Two_Targets_v5.ipynb) · [View the code](ShapeNet_Two_Targets_v5.ipynb) · [v4 paper, notebook and runs](Exploratory/v4/) · [Earlier notebooks](Exploratory/) · [Three-target study](Three_Targets.md)

Use a CPU runtime and **Runtime → Run all**. The default Light run uses a 75-minute limit and light pruning. The notebook loads about 42 MB of verified data from an immutable repository revision. The full implementation is in ordinary Python cells.

- **D** estimates gross lithium deposition on 13,384 successful simulated charges. The primary metric is holdout RMSE in mAh.
- **R** chooses low-deposition candidates that reach 80% SOC by `CAP_MINUTES`. The primary metric is exact expected first-pick regret over uniform subsets of 128 histories. For comparison, `sampled_128_mAh` reports the v4 estimate over 64 pools. Full-list decisions and shorter deadlines are evaluated separately.

### New in v5

All four presets include six ordered features measuring reversal before or after elevated voltage, reversal before or after charging, reverse-current persistence, and charging at high voltage after reversal. The memory uses only previous bins. Compare the original 24-filter control with the new 24-filter control on the same starts and data splits. The two differ in six slots.

The batch selector keeps the top-scoring eligible waveform and skips later traces that match an earlier choice within **1 mV** and **10 mA** in every aligned bin and **1 second** in total duration. Change the three tolerances in the first cell if needed. Experimental diversity here means separating nearly identical electrical trajectories. No damage label or protocol name is used to make the shortlist.

The two branches have independent filter banks, populations, readouts and symbolic hypotheses. Each compares frozen and adaptive refits. The two Pareto fronts charge both the descriptors and the symbolic readout. Filtering uses realized time to 80% SOC. This is a retrospective analysis of the electrical response.

| Preset | Filters | Max D / R | Population × generations × restarts | Total screens | Child refinements |
|---|---:|---:|---:|---:|---:|
| Light | 24 | 4 / 2 | 8 × 3 × 1 | 144 | 18 |
| Medium | 32 | 6 / 3 | 12 × 8 × 1 | 576 | 96 |
| Full | 48 | 8 / 4 | 16 × 12 × 2 | 2,304 | 432 |
| Heavy | 64 | 10 / 5 | 20 × 20 × 3 | 7,200 | 1,440 |

The unchanged session budgets are 30 minutes, 2 hours, 8 hours and 24 hours. Actual duration depends on the runtime and search. The totals include both objectives and all three held-out rotations. Light uses built-in symbolic regression. Larger presets also support time-limited PySR.

### Checkpoints and results

Enable **GITHUB_TOKEN** for this notebook in Colab Secrets with Contents read/write for this repository. Each stage saves locally and synchronizes to `3B/results_two_targets/<run>/` when enabled. If a transfer fails, keep the runtime alive and call `sync_pending()`. Set `SAVE_GITHUB=False` for local-only output. No Google Drive mount is needed. Reuse the settings and label to resume. Change `RUN_LABEL` for a new run.

Start with `summary.csv`, `reversal_errors.csv`, `pareto.png` and `shortlists.csv`. The latter contains the distinct recommendations. Compare `raw_shortlists.csv`, `diversity_summary.csv`, `skipped_duplicates.csv` and `diversity.png` to see which entries were replaced and why. The JSON checkpoints retain the genome history, model states, selection results and fitted equations. The older studies and their result directories remain available below.

---

## Archived study · Evolutionary ShapeNet v2

[Run the notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/Exploratory/Evolutionary_ShapeNet_v2.ipynb) · [View notebook](Exploratory/Evolutionary_ShapeNet_v2.ipynb) · [Previous notebook and results](Exploratory/)

The notebook learns analytical descriptors of a voltage and current history, evolves compact descriptor banks, and fits symbolic hypotheses for the simulated gross lithium deposition endpoint. The ten-filter tutorial is already executed. Run the remaining experiment with the controls in the first code cell.

### Run it

**The default Medium experiment targets about two hours.** At 4.08 seconds per candidate the 1,280-candidate search takes about 87 minutes. This leaves approximately 33 minutes for setup, training the initial bank, 12 refits, PySR and uploads. Actual time depends on hardware and Julia startup. The notebook completes its declared budget even if it takes longer.

1. Enable access to `GITHUB_TOKEN` in Colab Secrets for this notebook. It needs Contents read/write for `SergeiVKalinin/PYBAMM_Optimization`. Do not paste the token into a cell. Locally, the same environment variable works.
2. Leave `MODE="medium"` and `SAVE_TO_GITHUB=True`. Set `PRUNING_INTENSITY` independently. Google Drive is off. Run all cells. A verified GitHub commit precedes training and the notebook prints the results link.
3. Check `3B/results_v2/<mode>_<intensity>_<seed>_<label>/progress.json` in this public repository for the last successful save. Local backups update every four children. GitHub receives completed generations, models, plots and tables. Saved symbolic targets are picked up while PySR runs. An upload error is surfaced and local files remain intact.
4. To resume after a disconnect, open the notebook with the same controls and run label. Missing completed files are restored and verified. To run from scratch, use a new `RUN_LABEL` and turn off `REUSE_FIRST_FULL_RESTART`. Use a separate label for concurrent runs.
5. The initial pretraining block repeats if interrupted before it finishes. `RUN_PYSR=False` allows an initial neural-only comparison. The optional ZIP export is for local use.

| Run size | Initial filters | Population | Generations | Restarts | Bank size | Joint updates per child | Refitting epochs | Total candidate fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Light | 24 | 16 | 7 | 2 | 1–6 | 110 | 18 | 672 |
| **Medium** | **128** | **64** | **20** | **1** | **1–12** | **200** | **30** | **1,280** |
| Full | 128 | 64 | 20 | 5 | 1–12 | 200 | 60 | 19,200 |
| Heavy | 128 | 64 | 100 | 5 | 1–12 | 200 | 60 | 96,000 |

All counts include generation zero. Medium retains the 60-epoch initial training and the entire first restart of Full. It uses one rotation, with seed 42 for discovery, 12345 for validation and 67890 for testing. The result cannot establish repeatability across seeds. Medium uses two PySR starts of 40 iterations per target. The other three presets retain three rotations. The only budget change between Full and Heavy is the generation count. The Light search adds joint optimization of each new child's analytical parameters to the earlier screening design. The 40-step readout warm-up precedes the stated joint updates. Heavy can require multiple sessions. Use the first restart's measured cost to estimate runtime on your hardware.

### Preserve an earlier Full run

The [console log supplied for the first Full restart](results/full_67890_restart01_log/) contains the 13 reported training checkpoints and 20 generations. Recovering the trained model from an older session requires its original files.

If you can run the updated notebook on the original runtime, Medium automatically checks for the matching first Full restart. It copies only validated completed generations from the first restart of the original Full configuration. It preserves the original directory. Only use this feature when you want to reuse that search.

**If the older notebook is open and you are about to switch runtimes**, keep the old runtime connected. Run this optional cell there before leaving. The original setup cell must already have defined `root`, `cfg`, `RUN_LABEL` and `ex`. It saves the completed Full files to GitHub and stages the compatible search as a resumable Medium run. Use the same label and intensity when opening the updated notebook. The cell cannot transfer an update to a different, already executing kernel.

```python
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
import types

rev = "0542b9afbddf46634001657157f5744b0eec7ce6"
base = f"https://raw.githubusercontent.com/SergeiVKalinin/PYBAMM_Optimization/{rev}/3%20Post%20hoc%20Hypothesis%20Learning/3B/src/"

def checked_module(filename, checksum):
    with urlopen(base + filename, timeout=90) as stream:
        source = stream.read()
    if sha256(source).hexdigest() != checksum:
        raise ValueError("Source verification failed")
    mod = types.ModuleType(filename[:-3])
    exec(compile(source, filename, "exec"), mod.__dict__)
    return mod

assert cfg["mode"] == "full"
sync = checked_module("results_github.py", "99b4c02a0f812bdb1de58e87dfabeee7cebf32419bc819c5663f08f25e357f79")
reuse = checked_module("reuse.py", "9b62c7db74665c599d9d30743cbadf00b5d565205310b670d4dc1fa19ba6ade0")
print(sync.save_existing(root))
short = dict(cfg, mode="medium", restarts=1, epochs=30, revision=rev)
dest = ex.prepare(Path(root).parent / Path(root).name.replace("full_", "medium_", 1), short)
store = sync.GitHubRun(dest).begin()
print(reuse.reuse_full(dest, short, RUN_LABEL))
store.save("recovered first Full restart")
print(store.remote_url)
```

### Pruning and fusion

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

### What to inspect

The tutorial follows the ten descriptors over 30 epochs. It shows prediction errors, response curves, parameter changes and correlations. Evolutionary dashboards show error, complexity, family frequencies, diversity, effective rank, cost, genealogy, requests and survival. The candidate inspector compares inherited and fitted parameter values. The output tables record the change relative to the first parent, including the low-deposition window when available.

Each rotation uses one seed for discovery, one for validation and one for testing. The lowest inner-error candidate per size across restarts receives a joint refit. Validation selects the smallest size within 2% of the best validation RMSE. Both this bank and a one-gene alternative are frozen before fitting direct and distilled [PySR](https://arxiv.org/abs/2305.01582) equations. The single-fold tutorial curves are internal training diagnostics. Only `metrics.csv` and `heldout.csv` give the final held-out comparisons after a run.

### Data and reproducibility

The [40.9 MB cache](data/) contains eleven checksum-verified parts of one ZIP with `inputs/waveforms.npz` and `inputs/groups.csv`. It reproduces the 13,384 completed histories in the public [original campaign snapshot](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/9f4d56da8d8d0bc3bf0f69578693a50a0b4948c1/2%20Evolutionary%20Control). Time, realized terminal voltage and charging-positive current are the only predictor inputs. Protocol information is used for bookkeeping, never as a predictor. The outcome is a simulator proxy. Transfer to experimental cells remains untested.

Colab fetches [versioned Python modules](src/) and verifies their hashes. A local copy can run from this directory with `requirements.txt` and a Jupyter kernel. To rebuild from 96 original bundles, choose `REBUILD_RAW` with an empty input cache, or supply the previous Type C archive using `TYPE_C_ZIP`.

To run the CPU tests from this directory, use `PYTHONPATH=src python -m unittest discover -s tests -v`. These cover the budgets, operation probabilities, gene inheritance, pruning, fusion, selection, gradients recovery from a partial generation, Full checkpoint imports and simulated GitHub write conflicts.
