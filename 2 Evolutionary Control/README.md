# Evolutionary waveform control — V3

## Active notebook

[**Evolutionary_Grammar_Search_V3.ipynb**](Evolutionary_Grammar_Search_V3.ipynb) is self-contained. Open in Jupyter or Colab, set the first cell to LIGHT or FULL, and run all cells. It generates all proposals and initial anchors from scratch. The notebook uses the tested V2 DFN/OKane2022 isothermal plating model; results are computational, not experimentally validated charging prescriptions.

### What changed

- Variable-duration typed waveforms (hold, ramp, cubic Lagrange, endpoint-aware Fourier), no compulsory CV finishing stage.
- At the calibrated 80% stored-charge event, remove later segments and exactly restrict the active one: duration-only for holds; new endpoints for ramps; re-node the polynomial for Lagrange; preserve coefficients and restrict phase for Fourier.
- GA primarily evolves the executed successful prefixes. Structural/parametric mutations and three crossover types are implemented; only newly proposed offspring are time-repaired. An executed sub-minimum terminal segment remains intact in the archive.
- Six independently evaluated methods: Random, DKL-Random, GA, DKL-GA, GFlowNet, DKL-GFlowNet. Direct GFlowNet needs no DKL. GFlowNet uses mixed discrete and continuous actions, exact replay and trajectory balance relative to an explicit reference policy. DKL uses pre-evaluation waveform features only, separate completion and conditional time/damage estimates, with documented fallbacks.
- Variable time-to-target vs four measured plating-risk fronts, with cumulative hypervolume, reward, completion, algorithm diagnostics and physical trajectories. All selected outcomes (including numerical failures and incomplete protocols) are retained; only target-reaching candidates enter Pareto fronts.

| Profile | Shared physical anchors/seed | Generations | New selected per generation | Candidate attempts/seed |
|---|---:|---:|---:|---:|
| LIGHT | 12 | 3 | 2 | 156 |
| FULL | 24 | 20 | 6 | 2,904 |

Calibration (2 solver calls) and optional smoke validation (up to 6 candidate calls) are additional; each candidate can consume several segment solver calls. No cross-campaign cache is used after the shared anchor design.

### Validation before publication

Tested in Python 3.12 with PyBaMM 26.3.0 / pybammsolvers 0.6.0 / CasADi 3.7.2 / PyTorch 2.7.1 CPU. The embedded tests passed:
- 200 random exact restrictions (maximum absolute raw command discrepancy 1.25e-14), 200 mutations, 200 crossover checks, 200 continuous construction replay roundtrips, and all explicit eligible operator types.
- All 24 grammar × method campaigns on dummy outcomes (not physical results); DKL and GFlowNet branches active where expected.
- Six real PyBaMM smoke candidates: successful target events in all four grammars (including nonconstant Fourier with restricted phase and discarded later segment); mixed-mode state transfer; incomplete-charge event. Re-decoded executed commands matched physical saved raw commands to floating-point tolerance.
- A reduced six-method Fourier-only physical integration smoke with 12 candidate attempts generated numerical ledgers, Pareto plots, diagnostic figures and ZIP. Neither LIGHT nor FULL research campaign was run for this publication.

### Output and publication

Results are written to a unique local `results_v3/<run_id>/` directory. If a GitHub runtime secret `GITHUB_TOKEN` (Contents write) is configured, AUTO mode preflights and publishes to [results_v3](results_v3/). Otherwise the ZIP remains locally available. Use the notebook's retry cell for publication without reevaluation. The active notebook includes grammar, physics, GFlowNet, search, reporting, export, orchestration and validation source in readable cells.

## Archived notebooks and results

The former active files and both results trees are preserved without changing their blobs or directory trees, under the existing [Exploratiory](Exploratiory/) spelling:

- [V1 notebook](Exploratiory/Evolutionary_Grammar_Search.ipynb)
- [V2 notebook](Exploratiory/Evolutionary_Grammar_Search_V2.ipynb)
- [V1 results2](Exploratiory/results2/)
- [V2 results_v2](Exploratiory/results_v2/)
- [Legacy README](Exploratiory/README_V1_V2.md) and [runner](Exploratiory/run_notebook.py)
- Previously archived hybrid GA/DKL notebooks remain in that folder.

Historic commit-pinned links are unchanged. Branch-relative paths in older notebooks/readers may need the new archive prefix. In particular, the post-hoc hypothesis reader currently has its own export-schema checks and discovery logic; adapting it to V3 and the moved archive is a separate task. Existing post-hoc and active-hypothesis modules were not changed.
