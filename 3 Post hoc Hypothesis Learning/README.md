# 3 Post hoc Hypothesis Learning

## Active notebook: learn from the existing evolutionary results

[Evolutionary_Archive_Hypothesis_Learning.ipynb](Evolutionary_Archive_Hypothesis_Learning.ipynb) reads the results saved by [Evolutionary_Grammar_Search.ipynb](../2%20Evolutionary%20Control/Evolutionary_Grammar_Search.ipynb). It does not generate another optimization campaign or run PyBaMM.

[Open in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/3%20Post%20hoc%20Hypothesis%20Learning/Evolutionary_Archive_Hypothesis_Learning.ipynb)

Select **Run all**. The default source is the newest run in **2 Evolutionary Control/results***, including results2. The GitHub branch is resolved to one immutable commit before files are read. Set RUN_ID to a particular run ID or its full repository path when needed.

The producer publishes its configuration and manifest at startup and its measurements at final publication. If the newest run is still marked started, this notebook returns **awaiting_data**, saves an explanatory report, and fits no hypotheses. It does not silently analyze an older completed run. Rerun after the producer's final upload, or select its completed local directory or ZIP with DATA_SOURCE and LOCAL_PATH.

The notebook is self-contained: its reviewed Python implementation is embedded in readable cells. It requires NumPy, pandas and Matplotlib. It does not install PyBaMM, Torch, JAX, CasADi or Julia.

## Analysis

| Method | Inputs/search | Fitted comparison |
|---|---|---|
| Mean | Training endpoint mean | Prediction baseline |
| Duration | Observed charging duration | Damage baseline |
| Exposure ridge | Duration plus eight ordinary exposure descriptors | Baseline for incremental temporal information |
| Descriptor ridge | Duration plus all 16 electrical descriptors | Flexible linear descriptor baseline |
| A: declared functionals | 43 threshold, dose, SOC-placement, memory and edge terms | Duration plus one selected term, or duration-only |
| B: scalar equations | 44 scalar descriptors, squares and products | Duration plus one selected algebraic term, or duration-only |
| C: temporal functionals | 88 expressions from a finite grammar with depth at most two | Exposure baseline plus one selected temporal term, or the exposure baseline alone |
| Charging time | 15 descriptors of the planned commands | Mean, command ridge, and a selected compact one-term equation |

A/B/C select candidates using inner grouped validation. A does **not** report Bayesian probabilities of physical truth. B and C are explicit bounded searches; this version does not run PySR or unrestricted symbolic evolution. All feature scaling and missing-value imputation use training observations only. Exact coefficients and training imputation values are exported.

For C, terms already in the linear span of the training exposure baseline are ineligible. This prevents a duplicate dose feature from appearing to help simply by changing the effective ridge penalty. Improvement beyond exposure remains a predictive association; it does not by itself establish a causal ordering mechanism.

The primary target is **integrated positive local net deposition**, in mAh. Secondary damage targets are peak plated-lithium inventory, dead-lithium increase and the active-inventory time integral. These match the producer's isothermal, partially reversible-plating model. SEI growth, cracking, active-material loss, thermal interventions and cycle life are outside this archive's scope.

Charging-time models use only features available from the planned program. Realized duration, electrical-trace summaries, rewards and damage channels are excluded from their inputs. Planned tails that were not reached can still occur in command descriptors; they are not treated as physically executed.

## Archive handling and evaluation

- The measurement authority is **evaluations.jsonl**, with evaluations.csv supported as a fallback.
- Campaign-history rows provide grammar/method membership; their repeated shared controls are not counted as new measurements.
- Exact physical-program aliases and conservative native executed-command equivalents are grouped transitively and reduced to deterministic representatives.
- Shared initial controls are marked shared, rather than being misclassified as hold-specific evidence.
- Negative current charges, matching the producer. Quadrature uses positive-width within-segment intervals and preserves one-sided control boundaries.
- Source-manifest sizes and SHA256 checksums are verified. Identity conflicts or corrupt artifacts stop the analysis; missing/invalid scientific traces receive explicit exclusion records.
- The main cohort includes all target-reaching protocols. Diagnostic current/voltage flags are reported separately, not silently used as feasibility rules.
- Incomplete/failed attempts are retained in the source audit, but their partial damage does not become a common-service endpoint.
- With at least three independent run/seed groups, outer evaluation holds out those groups. Otherwise it holds out waveform grammars. Shared controls remain training-only for grammar splits; equivalent groups are purged from training.
- Inner groups choose the candidate expressions. There is no random-row validation fallback. Insufficient folds, constant endpoints and unavailable predictor groups are explicitly reported.

With a single FULL seed, this provides grammar-transfer evaluation within the sampled optimization population. It does not manufacture independent seed replicates or a separately sampled physical test library. Fold variability and expression-selection frequencies are descriptive.

## Outputs

Every analysis writes its own directory under OUTPUT_ROOT (default: posthoc_results), separate from the source archive, and a ZIP bundle.

Principal outputs:

- **report.md**: readable numerical summary and interpretation limits.
- **hypothesis_cards.csv**: selected equations, families, coefficient directions and validation folds.
- **metrics.csv**, **metrics_by_fold.csv**, **heldout_predictions.csv**: physical-unit prediction scores and individual predictions.
- **paired_comparisons.csv**: error improvement on the same held-out observations, including C versus the exposure baseline.
- **fitted_models.csv**, **coefficients.csv**, **frozen_models.json**: exact fitted fold models.
- **candidate_scores.csv**, **family_selection.csv**, **selection_stability.csv**: how expressions were selected.
- **feature_catalog.csv**, **feature_grammar.json**, **feature_redundancy.csv**: declared feature meanings, units and redundancy diagnostics.
- **analysis_dataset.csv**, **cohort_exclusions.csv**, **duplicate_map.csv**, **split_membership.csv**, **fold_coverage.csv**: cohort and split audit.
- **operation_contrasts.csv**: observed parent-child differences. Compound edits and crossover are not isolated causal effects.
- **source_snapshot.json**, configuration, environment, analysis-source files and hashes.
- Figures for archive coverage, held-out error, observed versus predicted deposition, and incremental temporal prediction.

The ZIP contains analysis products and the exact analysis implementation. It identifies the original source by run/commit rather than copying the full simulation archive. It is produced locally; this reader does not write back to or overwrite Evolutionary Control results. Set DOWNLOAD_ZIP in Colab to download it.

## Local execution and maintenance

The same implementation can be called from a repository checkout:

    python "3 Post hoc Hypothesis Learning/posthoc_analysis.py" --source github

For an existing local run:

    python "3 Post hoc Hypothesis Learning/posthoc_analysis.py" --source local --local-path "/path/to/completed/run"

For a producer ZIP, use --source zip and --local-path. An explicit --run-id selects a GitHub run; --ref can pin an earlier source commit. A source run is read-only. Partial local archives require --allow-partial and retain their incomplete producer status.

To rebuild the notebook after changing the modules:

    python "3 Post hoc Hypothesis Learning/build_notebook.py"

To run the focused tests:

    python -m unittest discover -s "3 Post hoc Hypothesis Learning/tests" -p "test_*.py" -v

Tests use clearly labelled synthetic fixtures and never invoke PyBaMM. They verify archive identity/integrity, cache and shared-control handling, native boundary quadrature, charge sign, memory order sensitivity, target leakage protection, grouped selection, and replay of saved coefficients. Synthetic metrics are software checks and are not battery findings.

## Archived starting points

The earlier implementations remain in Exploratiory:

- [ABC_Trajectory_Functional_Discovery_v1.ipynb](Exploratiory/ABC_Trajectory_Functional_Discovery_v1.ipynb)
- [ABC_Trajectory_Functional_Discovery_v2.ipynb](Exploratiory/ABC_Trajectory_Functional_Discovery_v2.ipynb)
- [exploration/ABC_Trajectory_Functional_Discovery_v1.ipynb](Exploratiory/exploration/ABC_Trajectory_Functional_Discovery_v1.ipynb)

The main v1 and nested exploration/v1 are distinct historical versions. They include broader electrothermal/PySR work but are not the data-loading entry point for the new four-grammar evolutionary archive.

[Return to the project overview](../README.md)
