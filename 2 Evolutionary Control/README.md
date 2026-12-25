# Evolutionary waveform control — V3

## Active notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/2%20Evolutionary%20Control/Evolutionary_Grammar_Search_V3.ipynb)

[**Evolutionary_Grammar_Search_V3.ipynb**](Evolutionary_Grammar_Search_V3.ipynb) is self-contained. Open directly in Google Colab using the badge, or in Jupyter. The default is FULL; select LIGHT for a shorter smoke run, and run all cells. It generates all proposals and initial anchors from scratch. The notebook uses the tested V2 DFN/OKane2022 isothermal plating model; results are computational, not experimentally validated charging prescriptions.

### What changed

- Variable-duration typed waveforms (hold, ramp, fixed-order Lagrange, endpoint-aware Fourier), no compulsory CV finishing stage. LIGHT uses cubic Lagrange and two Fourier harmonic pairs; FULL uses fifth-degree Lagrange (six coefficients) and four Fourier pairs (ten coefficients). Orders remain fixed within each campaign.
- At the calibrated 80% stored-charge event, remove later segments and exactly restrict the active one: duration-only for holds; new endpoints for ramps; re-node the polynomial for Lagrange; preserve coefficients and restrict phase for Fourier.
- GA primarily evolves the executed successful prefixes. Structural/parametric mutations and three crossover types are implemented; only newly proposed offspring are time-repaired. An executed sub-minimum terminal segment remains intact in the archive.
- Six independently evaluated methods: Random, DKL-Random, GA, DKL-GA, GFlowNet, DKL-GFlowNet. Direct GFlowNet needs no DKL. GFlowNet uses mixed discrete and continuous actions, exact replay and trajectory balance relative to an explicit reference policy. DKL uses pre-evaluation waveform features only, separate completion and conditional time/damage estimates, with documented fallbacks.
- Variable time-to-target vs four measured plating-risk fronts, with cumulative hypervolume, reward, completion, algorithm diagnostics and physical trajectories. All selected outcomes (including numerical failures and incomplete protocols) are retained; only target-reaching candidates enter Pareto fronts.

| Profile | Shared physical anchors/seed | Generations | New selected per generation | Candidate attempts/seed |
|---|---:|---:|---:|---:|
| LIGHT | 12 | 3 | 2 | 156 |
| FULL | 24 | 20 | 6 | 2,904 |

FULL is set to 20 generations and 2,904 physical attempts per seed; its higher-order representation does not introduce a complexity penalty or an evolvable order.

Calibration (2 solver calls) and optional smoke validation (up to 6 candidate calls) are additional; each candidate can consume several segment solver calls. No cross-campaign cache is used after the shared anchor design.

### Validation before publication

Tested in Python 3.12 with PyBaMM 26.3.0 / pybammsolvers 0.6.0 / CasADi 3.7.2 / PyTorch 2.7.1 CPU. The embedded tests passed:
- 200 random exact restrictions (maximum absolute raw command discrepancy 1.25e-14), 200 mutations, 200 crossover checks, 200 continuous construction replay roundtrips, and all explicit eligible operator types.
- All 24 grammar × method campaigns on dummy outcomes (not physical results); DKL and GFlowNet branches active where expected.
- Six real PyBaMM smoke candidates: successful target events in all four grammars (including nonconstant Fourier with restricted phase and discarded later segment); mixed-mode state transfer; incomplete-charge event. Re-decoded executed commands matched physical saved raw commands to floating-point tolerance.
- Original V3 reduced physical integration smoke generated numerical ledgers, Pareto plots, diagnostic figures and ZIP.
- Expanded FULL grammar: 200 exact restrictions (maximum raw command discrepancy 1.78e-14), 200 mutations and crossovers, exact action replay, all 24 synthetic algorithm/grammar campaigns, six real finer-mesh PyBaMM smoke cases including nonconstant high-order Lagrange and Fourier. FULL research has not been run for this revision.
- Generation analysis regression passed on the prior physical ledger (156 candidates; known cohort means reproduced) and a FULL-size 2,904-record synthetic fixture with all 20 generations, missing-success cohorts, 630 summary rows and 45 plots. Synthetic cases are not research results.

### Automatic generation-resolved analysis

In addition to existing Pareto and progress plots, each run saves charging-time and four damage violins, completion rates, proposed versus executed current/voltage segment counts and discrete segment-count distributions, fixed shape-coefficient totals, approximate effective Lagrange degree and active Fourier pairs, and complexity against charging time and each damage indicator. The figure directory includes pooled and grammar-specific comparisons across the six methods. Per-generation and per-waveform CSVs include the counts, mean/median/quantiles and sample sizes; multiple seeds also have per-seed metrics. The analysis is computed on new successful physical cohorts (not cumulative archives); failure/completion denominators include all selected attempts. Shared physical anchors are not counted multiple times as evaluations. The notebook shows a selected set of these figures, with all 45 figures saved for the default four grammar/six method configuration.

### Output and publication

Results are written to a unique local `results_v3/<run_id>/` directory. The previous V3 LIGHT result and its separate derived analysis were removed from the active branch; the revised notebook is in place, with no archive copy of V3. Older V1/V2 archives are unchanged.

1. In Colab's **Secrets** sidebar (key icon), add `GITHUB_TOKEN` with notebook access enabled. Create a GitHub fine-grained token for this repository with **Contents: Read and write**. Never put credentials in cells, URLs, or output.
2. Keep `GITHUB_MODE = "required"` (the default), and select LIGHT or FULL. A small test commit verifies write access before any physical simulator calls.
3. With `GITHUB_CHECKPOINT_EACH_GRAMMAR = True`, the notebook pushes a checkpoint after every completed grammar for each seed. At the end it pushes the full result tree to [results_v3](results_v3/) and verifies the committed manifest. Git transfers are batched and do not force-push.
4. The notebook displays a commit-specific link and publication receipt. If final publication fails, keep the runtime and use the retry cell; it can also upload an extracted saved ZIP. The download option exports a portable ZIP. A lost Colab runtime may lose work since the most recent successful checkpoint.

The active notebook includes grammar, physics, GFlowNet, search, generation analysis, reporting, export, orchestration and validation source in readable cells. Publication logic is additionally tested against a local bare Git repository, including preflight, checkpoint, final export, split-file cleanup, retry and preservation of unrelated paths. Actual Colab execution and GitHub token permissions must be verified in the user's runtime.

## Archived notebooks and results

The V1/V2 files and both results trees are preserved without changing their blobs or directory trees, under the existing [Exploratiory](Exploratiory/) spelling:

- [V1 notebook](Exploratiory/Evolutionary_Grammar_Search.ipynb)
- [V2 notebook](Exploratiory/Evolutionary_Grammar_Search_V2.ipynb)
- [V1 results2](Exploratiory/results2/)
- [V2 results_v2](Exploratiory/results_v2/)
- [Legacy README](Exploratiory/README_V1_V2.md) and [runner](Exploratiory/run_notebook.py)
- Previously archived hybrid GA/DKL notebooks remain in that folder.

Historic commit-pinned links are unchanged. Branch-relative paths in older notebooks/readers may need the new archive prefix. In particular, the post-hoc hypothesis reader currently has its own export-schema checks and discovery logic; adapting it to V3 and the moved archive is a separate task. Existing post-hoc and active-hypothesis modules were not changed.
