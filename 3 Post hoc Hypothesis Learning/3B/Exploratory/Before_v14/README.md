# ShapeNet 3B · Damage prediction and waveform selection

## Version 10 · Shape and scale

[Run v10 in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/ShapeNet_Shape_and_Scale_v10.ipynb) · [View v10 with Light results](ShapeNet_Shape_and_Scale_v10.ipynb) · [Archived v9](Exploratory/v9/ShapeNet_Three_Targets_v9.ipynb)

Compare FixedShapeNet and SparseShapeNet on global descriptors, unit-area signed current, standardized voltage and their combinations. The seven objectives cover gross deposition, residual plating, newly dead lithium, deposition per delivered Ah, the net stripping proxy, shortlist selection and charging time. The two time corrections learn excess charge before conversion to minutes.

Choose Light, Medium, Full or Heavy in the first cell. Run all cells in a fresh CPU runtime. Light includes all three campaign rotations. Checkpoints and a results ZIP are local by default. Public synchronization requires enabling the GitHub option and supplying a Colab secret. Larger profiles can span multiple sessions.

## Version 6 and earlier studies

[Run version 6 in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/3B/ShapeNet_Two_Targets_v6.ipynb) · [View the notebook](ShapeNet_Two_Targets_v6.ipynb) · [v5 notebook, results and analysis](Exploratory/v5/) · [v4 notebook, paper and results](Exploratory/v4/) · [Earlier notebooks](Exploratory/) · [Three-target study](Three_Targets.md)

Use a CPU runtime and **Runtime → Run all**. The defaults are Light, a 75-minute charging deadline and light pruning. All project code is in the notebook. The first run downloads about 42 MB of verified waveform data from a fixed GitHub revision.

## Two independent searches

- **D** predicts simulated gross lithium deposition on 13,384 successful charges. Measure RMSE in mAh across the held-out histories.
- **R** keeps charges that reach 80% SOC within the chosen deadline. Rank the eligible histories, take the first three distinct waveform groups and average the simulated deposition of those three in mAh. Lower is better. Use this rule for checkpoint selection, validation and testing. The neural training loss uses pairwise comparisons.

Each task has its own population, optimized filters, readout and symbolic Pareto front. The complexity of a formula includes its filters and readout. Current reversal and causal memory remain in the search library. Each task compares the two fixed 24-filter controls and matched frozen and adaptive refits.

## What changed in v6

Each optimization campaign (42, 12345 or 67890) is held out once. The other two contribute to fit, inner scoring and final validation in an approximate 70/15/15 split by waveform group. The default matching rule requires voltage within 1 mV and current within 10 mA in all 512 aligned bins, and total duration within one second. Transitive matches stay together. Development rows from a group present in the holdout are excluded. Each recommendation batch contains three different groups.

Every restart covers all library entries before repeating any. A short first screen compares a broad range of widths and filter parameters. Smaller later generations receive longer screens. In Light, each ranking search starts with eight single-filter banks and eight pairs. The table includes both objectives and all three campaigns in the screen and refinement totals.

| Mode | Library | Max D / R | Initial banks | Later rounds × new banks | Restarts | Early / later epochs | Screens | Joint refinements | Session limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Light | 24 | 4 / 2 | 16 | 2 × 4 | 1 | 10 / 25 | 144 | 18 | 30 min |
| Medium | 32 | 6 / 3 | 26 | 7 × 10 | 1 | 15 / 40 | 576 | 96 | 2 h |
| Full | 48 | 8 / 4 | 38 | 11 × 14 | 2 | 20 / 50 | 2,304 | 432 | 8 h |
| Heavy | 64 | 10 / 5 | 58 | 19 × 18 | 3 | 25 / 60 | 7,200 | 1,440 | 24 h |

Session limits are checked between stages. Actual runtime varies. Light uses the built-in symbolic search. Larger runs can also use PySR. The streamlining changes what R measures, so compare v5 and v6 choices on the same candidates before interpreting their scores.

## Save and resume

Enable the Colab secret **GITHUB_TOKEN** for this notebook with Contents read/write permission on this repository. Each completed stage saves locally and synchronizes to `3B/results_two_targets/v6_…/`. The notebook prints the exact link and save status. If uploads are pending, keep the runtime open and run `sync_pending()`. Set `SAVE_GITHUB=False` for local-only output. Google Drive is unnecessary. Resume with the same settings and run label. Use a different label for a fresh or concurrent run.

Start with `summary.csv`, `recommendations.csv`, `recommendations.png` and `pareto.png`. Review `split_counts.csv` and `coverage.csv` to verify the partitions and first-generation coverage. The study uses realized voltage and current histories from successful simulated charges. New, unevaluated commands require a way to estimate their responses and feasibility.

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
