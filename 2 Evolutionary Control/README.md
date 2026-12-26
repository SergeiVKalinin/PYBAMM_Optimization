# Evolutionary waveform control — direct-space search and grammar baselines

## Direct trajectory evolution V2: multiscale masked GFlowNet

[Open in Google Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/2%20Evolutionary%20Control/Direct_Trajectory_Evolution_V2.ipynb) · [Notebook](Direct_Trajectory_Evolution_V2.ipynb) · [V2 results](results_direct_v2/)

Eight matched-budget methods: Random, DKL-Random, GA, DKL-GA; GFlowNet and DKL-GFlowNet at lambda=0.5 (time and damage) and lambda=1 (time only). All physical evaluations terminate at 80% calibrated SOC or an earlier failure/horizon event. All four damage objectives are recorded for every successful charge. GFlowNet generates complete physical waveforms through grouped multiscale masks and reconstruction, not chronological point appending. The adaptive layout catalogue is finite and frozen per generation; the learned forward and uniform backward group policies use trajectory balance on measured proposals. The 30/40/30 global/local/large proposal mix is configurable. Retain ceil(20% of failed cohort) as eligible parents, while every physical outcome remains in the ledger. DKL is optional allocation rather than a GFlowNet dependency. Pareto galleries, failed-parent survival, reconstruction locations and TB diagnostics are automatic.

LIGHT: 80 physical evaluations; FULL: 1,024; HEAVY: three seeds, 40 generations, 6,048 evaluations. Original V1's LIGHT/FULL results and notebook are archived without changing their blobs/trees: [V1 notebook](Exploratiory/Direct_Trajectory_Evolution_V1.ipynb), [all V1 results](Exploratiory/results_direct_v1/), [LIGHT](Exploratiory/results_direct_v1/20261226T132402Z_direct_v1_light_42/), [FULL](Exploratiory/results_direct_v1/20261226T134905Z_direct_v1_full_9c3ace/).

Use the existing Colab GITHUB_TOKEN secret, select the profile and Run all. Completed campaign checkpoints and derived results are written to results_direct_v2. The V3/V4 grammar studies below remain unchanged.

---

# Evolutionary waveform control — V4 and preserved V3

## New: V4 physically diverse initialization

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/2%20Evolutionary%20Control/Evolutionary_Grammar_Search_V4.ipynb)

[**Evolutionary_Grammar_Search_V4.ipynb**](Evolutionary_Grammar_Search_V4.ipynb) is a separate, self-contained notebook. V3's executed notebook and recoverable data remain unchanged. The only scientific search change is initialization: twelve waveform archetypes include early/late steep increases and decreases, constants, pulses, tapers, alternating peaks, and mixed control. FULL and HEAVY have both initial control modes per archetype. Reference ramps are shared exactly by ramp, Lagrange and Fourier; holds receive independently simulated staircase approximations, with normalized error recorded. Every algorithm within each grammar receives the same physical anchors. The original initialization remains selectable using `INITIALIZATION_STRATEGY = "legacy"`.

| Profile | Seeds | Generations | Anchors per campaign | Physical attempts (diverse) | Physical attempts (legacy) |
|---|---:|---:|---:|---:|---:|
| LIGHT | 1 | 3 | 12 | 168 | 156 |
| FULL | 1 | 20 | 24 | 2,928 | 2,904 |
| HEAVY | 3 | 40 | 24 | 17,424 | 17,352 |

HEAVY is the default. All six methods, objectives, bounds, physical resolution, orders, termination, candidate pools, and generation/statistical/physical analyses are retained. New outputs include initialization gallery, individual physical anchor metrics and archetype summaries. No prior Pareto archive is imported.

### Recovery and publication
Use the existing Colab `GITHUB_TOKEN` secret. Results go to [results_v4](results_v4/); each completed anchor group and campaign has a verified, incremental recovery bundle. If the kernel is lost, save the run ID and set `RESUME_RUN_ID` in a fresh runtime, with identical notebook revision and settings. Completed campaigns are recovered from GitHub and skipped; the unfinished campaign starts over. Final analysis is uploaded in bounded batches; raw trace/proposal ledgers are preserved in checksum-indexed bundles. The consolidated full ZIP remains local. The default required mode stops on a checkpoint failure. This is not mid-generation resumption.

V4 local validation: all three profiles passed 200 algebra restriction, mutation, crossover and action roundtrip checks per profile; exact initial reference conversions were below 3.3e-15 RMSE. A local bare-Git test used synthetic physics, interrupted after two campaigns, restored them, finished eight campaigns (40 dummy physical records), generated reports and verified the final manifest. All candidate IDs, protocols and rewards matched the uninterrupted Random/GA reference. V4 has not been run using actual PyBaMM or neural training in this environment; the notebook's embedded real and synthetic validation cells run in Colab before research execution.

---

## Preserved V3 baseline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/2%20Evolutionary%20Control/Evolutionary_Grammar_Search_V3.ipynb)

[**Evolutionary_Grammar_Search_V3.ipynb**](Evolutionary_Grammar_Search_V3.ipynb) is self-contained. Open directly in Google Colab using the badge, or in Jupyter. The default is HEAVY (three independent seeds); select FULL for the original benchmark or LIGHT for a short smoke run, then Run all. It generates all proposals and initial anchors from scratch. The notebook uses the tested V2 DFN/OKane2022 isothermal plating model; results are computational, not experimentally validated charging prescriptions.

### What changed

- Variable-duration typed waveforms (hold, ramp, fixed-order Lagrange, endpoint-aware Fourier), no compulsory CV finishing stage. LIGHT uses cubic Lagrange and two Fourier harmonic pairs; FULL uses fifth-degree Lagrange (six coefficients) and four Fourier pairs (ten coefficients); HEAVY uses degree 7 (eight node values) and six Fourier pairs (14 coefficients). Orders remain fixed within each campaign.
- At the calibrated 80% stored-charge event, remove later segments and exactly restrict the active one: duration-only for holds; new endpoints for ramps; re-node the polynomial for Lagrange; preserve coefficients and restrict phase for Fourier.
- GA primarily evolves the executed successful prefixes. Structural/parametric mutations and three crossover types are implemented; only newly proposed offspring are time-repaired. An executed sub-minimum terminal segment remains intact in the archive.
- Six independently evaluated methods: Random, DKL-Random, GA, DKL-GA, GFlowNet, DKL-GFlowNet. Direct GFlowNet needs no DKL. GFlowNet uses mixed discrete and continuous actions, exact replay and trajectory balance relative to an explicit reference policy. DKL uses pre-evaluation waveform features only, separate completion and conditional time/damage estimates, with documented fallbacks.
- Variable time-to-target vs four measured plating-risk fronts, with cumulative hypervolume, reward, completion, algorithm diagnostics and physical trajectories. All selected outcomes (including numerical failures and incomplete protocols) are retained; only target-reaching candidates enter Pareto fronts.

| Profile | Seeds | Generations | Maximum segments | Lagrange degree | Fourier pairs | Selected/generation | Total candidate attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| LIGHT | 1 | 3 | 8 | 3 | 2 | 2 | 156 |
| FULL | 1 | 20 | 8 | 5 | 4 | 6 | 2,904 |
| HEAVY | 3 | 40 | 12 | 7 | 6 | 6 | 17,352 |

HEAVY uses seeds 42, 12345, and 67890, 24 shared anchors per seed and 96 proposals per generation. There are 72 grammar × method × seed campaigns, 17,280 newly selected physical attempts and 276,480 logged proposals. LIGHT and FULL retain their optimization settings. HEAVY shares FULL physical resolution, acquisition/training settings, cap, horizon and objective. No complexity penalty or evolving coefficient order is imposed. The previous completed FULL run is preserved.

On the completed FULL run's timing, straightforward evaluation-count scaling is approximately **15.6 h** before accounting for extra complexity and training costs. Allow longer, several GB of local disk plus Git/ZIP working space, and a suitable session lifetime. HEAVY streams proposals to disk while retaining the complete archive; snapshot publication at grammar boundaries is not automatic optimizer resumption.

Calibration (2 solver calls) and optional smoke validation (up to 6 candidate calls) are additional; each candidate can consume several segment solver calls. No cross-campaign cache is used after the shared anchor design.

### Validation before publication

Tested in Python 3.12 with PyBaMM 26.3.0 / pybammsolvers 0.6.0 / CasADi 3.7.2 / PyTorch 2.7.1 CPU. The embedded tests passed:
- 200 random exact restrictions (maximum absolute raw command discrepancy 1.25e-14), 200 mutations, 200 crossover checks, 200 continuous construction replay roundtrips, and all explicit eligible operator types.
- All 24 grammar × method campaigns on dummy outcomes (not physical results); DKL and GFlowNet branches active where expected.
- Six real PyBaMM smoke candidates: successful target events in all four grammars (including nonconstant Fourier with restricted phase and discarded later segment); mixed-mode state transfer; incomplete-charge event. Re-decoded executed commands matched physical saved raw commands to floating-point tolerance.
- Original V3 reduced physical integration smoke generated numerical ledgers, Pareto plots, diagnostic figures and ZIP.
- Expanded FULL grammar: 200 exact restrictions (maximum raw command discrepancy 1.78e-14), 200 mutations and crossovers, exact action replay, all 24 synthetic algorithm/grammar campaigns, six real finer-mesh PyBaMM smoke cases including nonconstant high-order Lagrange and Fourier. The preceding FULL research run has completed and is preserved in results_v3.
- Generation analysis regression passed on the prior physical ledger (156 candidates; known cohort means reproduced) and a FULL-size 2,904-record synthetic fixture with all 20 generations, missing-success cohorts, 630 summary rows and 45 plots. Synthetic cases are not research results.

- HEAVY (3.2.0): 200 exact restrictions (maximum error 2.31e-14), 200 random mutations/crossovers and continuous-action replay checks, all 24 synthetic algorithm/grammar branches, six real high-order smoke cases, plus a three-seed 72-campaign reduced synthetic reporting fixture (312 dummy physical rows, 1,152 proposals; all 45 original generation figures and 23 extended-analysis figures, 17 extended tables). A separate reduced real PyBaMM end-to-end HEAVY-configured test completed 16 physical attempts (10 reached target), generated the final archive and extended analysis, and retained numerical failures as outcomes. These are validation, not a completed HEAVY scientific run.

### Automatic generation-resolved analysis

In addition to existing Pareto and progress plots, each run saves charging-time and four damage violins, completion rates, proposed versus executed current/voltage segment counts and discrete segment-count distributions, fixed shape-coefficient totals, approximate effective Lagrange degree and active Fourier pairs, and complexity against charging time and each damage indicator. The figure directory includes pooled and grammar-specific comparisons across the six methods. Per-generation and per-waveform CSVs include the counts, mean/median/quantiles and sample sizes; all profiles have per-seed metrics. The analysis is computed on new successful physical cohorts (not cumulative archives); failure/completion denominators include all selected attempts. Shared physical anchors are not counted multiple times as evaluations. The notebook shows a selected set of these figures, with all 45 figures saved for the default four grammar/six method configuration.

### Extended statistical and physical analysis (3.2.0)

Every run now additionally exports:
- Seed-generation benchmark and aggregate statistics, individual seed curves with observed ranges, sample SD, early/late seed windows, within-seed method contrasts, cumulative hypervolume versus generation and full campaign wall time, and prequential DKL error by seed/generation.
- Observed minimum damage at fixed time budgets and fraction of seeds attaining each budget; separate retrospective diagnostic-window subset. All original Pareto fronts remain unchanged.
- Proposed/executed complexity for the front versus other successful candidates, active-order trajectories and all original generation distributions.
- Measured peak/RMS currents, peak/min voltage, integrated times beyond the diagnostic limits, charge throughput/net charge, energy in/out, time in current/voltage control, sampled waveform total variation, mode-resolved gross plating, net negative plating-rate proxy, and correlation/redundancy among the original damage indicators. Partial trace metrics are preserved, but conditional summary plots use successful waveforms only; no new current or voltage limit is enforced.

All new tables and figures are generated before final manifest and GitHub publication; see `extended_analysis.json` for precise definitions. With three seeds, uncertainty is descriptive, not statistical significance. HEAVY simultaneously changes capacity and budget, so FULL versus HEAVY is not a one-variable ablation.

### Output and publication

Results are written to a unique local `results_v3/<run_id>/` directory. The notebook is modified in place, with the completed FULL run preserved in the results tree. Older V1/V2 archives are unchanged.

1. In Colab's **Secrets** sidebar (key icon), add `GITHUB_TOKEN` with notebook access enabled. Create a GitHub fine-grained token for this repository with **Contents: Read and write**. Never put credentials in cells, URLs, or output.
2. Keep `GITHUB_MODE = "required"` (the default), and select LIGHT, FULL or HEAVY. A small test commit verifies write access before any physical simulator calls.
3. With `GITHUB_CHECKPOINT_EACH_GRAMMAR = True`, the notebook pushes a checkpoint after every completed grammar for each seed. At the end it pushes the full result tree to [results_v3](results_v3/) and verifies the committed manifest. Git transfers are batched and do not force-push.
4. The notebook displays a commit-specific link and publication receipt. If final publication fails, keep the runtime and use the retry cell; it can also upload an extracted saved ZIP. The download option exports a portable ZIP. A lost Colab runtime may lose work since the most recent successful checkpoint.

The active notebook includes grammar, physics and additional physical diagnostics, GFlowNet, search, generation analysis, reporting, extended analysis, export, orchestration and validation source in readable cells. Publication logic is additionally tested against a local bare Git repository, including preflight, checkpoint, final export, split-file cleanup, retry and preservation of unrelated paths. Actual Colab execution and GitHub token permissions must be verified in the user's runtime.

## Archived notebooks and results

The V1/V2 files and both results trees are preserved without changing their blobs or directory trees, under the existing [Exploratiory](Exploratiory/) spelling:

- [V1 notebook](Exploratiory/Evolutionary_Grammar_Search.ipynb)
- [V2 notebook](Exploratiory/Evolutionary_Grammar_Search_V2.ipynb)
- [V1 results2](Exploratiory/results2/)
- [V2 results_v2](Exploratiory/results_v2/)
- [Legacy README](Exploratiory/README_V1_V2.md) and [runner](Exploratiory/run_notebook.py)
- Previously archived hybrid GA/DKL notebooks remain in that folder.

Historic commit-pinned links are unchanged. Branch-relative paths in older notebooks/readers may need the new archive prefix. In particular, the post-hoc hypothesis reader currently has its own export-schema checks and discovery logic; adapting it to V3 and the moved archive is a separate task. Existing post-hoc and active-hypothesis modules were not changed.
