# LIGHT: how hypothesis preference shaped exploration

The saved run supports a step-by-step explanation of both the changing beliefs and the chosen waveforms. **C008 already had 99.9961% of the relative model weight before the first adaptive experiment.** The four adaptive observations reinforced that preference. The genetic algorithm selected each new waveform using expected information about model identity, multiplied by its predicted probability of completing the scheduled probe and producing an eligible response. All four rounds used the **global** information objective; no manual switch of hypothesis focus occurred.

This report audits the completed `hold_seed42_information` LIGHT campaign. It uses 12 predeclared initial programs, four adaptive programs, and four held-out programs. Seven initial programs and all four adaptive programs contributed scientific evidence. The held-out programs were excluded from fitting and selection. No new physical simulations were run for this analysis.

## 1. Beliefs before and after each adaptive experiment

![LIGHT posterior path](figures/LIGHT_posterior_path.png)

The top panel shows all four model weights on a logarithmic scale. The lower panel makes the decreasing residual weight outside C008 visible. The initial batch was predeclared: intermediate initial weights are a retrospective decomposition in journal order and did not select the initial programs.

| Adaptive round | C008 weight before selection | C008 weight after observation | Other three models' combined weight after observation |
|---|---:|---:|---:|
| 1 | 0.9999607486 | 0.9999933242 | 6.6758 × 10⁻⁶ |
| 2 | 0.9999933242 | 0.9999985041 | 1.4959 × 10⁻⁶ |
| 3 | 0.9999985041 | 0.9999997499 | 2.5009 × 10⁻⁷ |
| 4 | 0.9999997499 | 0.9999999348 | 6.5187 × 10⁻⁸ |

The scientific candidates are the four calibrated cumulative functionals `c042`, `c008`, `charge_gated`, and `memory`. These weights measure support within that model bank, conditional on the priors, calibration, and discrepancy assumptions. They are not failure probabilities or proof that the frozen C008 equation is the physical mechanism.

Evidence: [verified per-observation posterior history](posterior/eligible_update_history.csv), [adaptive step details](posterior/adaptive_step_details.csv), and [posterior reconstruction checks](posterior/verification.json).

## 2. The acquisition decision at each step

For a candidate waveform and planned readout, the response DKL forecasts the four cumulative features. The hypothesis bank evaluates how much the possible observed damage would be expected to distinguish the models. The implemented score is

\[
A(a)=\widehat P(\text{completed and eligible}\mid a,D)\,
\widehat I(H;Y\mid a,D).
\]

The current hypothesis weights enter the information calculation through the predictive mixture and the expected change in beliefs. A large C008 weight does not create a direct reward for large C008 damage. It makes the remaining disagreement between C008 and its alternatives the relevant uncertainty. The GA also uses the acquisition ranking to select parents during evolution; the prospective decision is therefore more than post-hoc fitting of a fixed random dataset.

| Round | Candidates scored / available for new evaluation | Planned readout | Expected information (nats) | Predicted validity | Selected acquisition score (nats) | Rank by information alone | Rank by validity alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 204 / 190 | 600 s | 2.518806 × 10⁻⁴ | 0.783805 | 1.974253 × 10⁻⁴ | 34 | 44 |
| 2 | 205 / 189 | 300 s | 5.692363 × 10⁻⁵ | 0.800050 | 4.554174 × 10⁻⁵ | 50 | 32 |
| 3 | 206 / 189 | 600 s | 6.653593 × 10⁻⁶ | 0.822790 | 5.474511 × 10⁻⁶ | 68 | 37 |
| 4 | 207 / 187 | 600 s | 1.738302 × 10⁻⁶ | 0.929475 | 1.615708 × 10⁻⁶ | 43 | 10 |

Each selected candidate ranks **first by the combined acquisition score** among candidates available for a new evaluation. The information-only ranks show why the validity model matters: the run did not simply select the largest information estimate. Availability here means passing the new-program/new-prefix exclusion rules; it is not a guarantee that an untested candidate would complete physically. All programs were scheduled for 600 seconds, including the round-2 program with its earlier 300-second damage readout.

The selected operators were, in order, deletion plus readout mutation, crossover plus a level mutation, duration mutation, and deletion. These are logged genetic operations. They do not by themselves establish that a particular hypothesis caused an individual gene change.

Evidence: [complete candidate score comparisons](acquisition/candidate_score_comparisons.csv), [reconstructed acquisition audit](acquisition/acquisition_audit.json), and the [frozen LIGHT run archive](../validation_v2/LIGHT_validation_results.zip), containing `proposals.jsonl` and `source_code/ah_search.py`.

## 3. The realized exploration path

![LIGHT physical exploration path](figures/LIGHT_realized_voltage_charge_path.png)

| Round | Maximum voltage to readout | Net charge to readout | Observed gross plating response | Realized C008 feature |
|---|---:|---:|---:|---:|
| 1 | 3.872055 V | 0.751035 Ah | 3.517138 mAh | 3.504351 mAh |
| 2 | 3.887098 V | 0.525696 Ah | 2.670190 mAh | 2.828681 mAh |
| 3 | 3.869694 V | 0.747246 Ah | 3.476889 mAh | 3.494819 mAh |
| 4 | 3.783095 V | 0.525583 Ah | 1.751396 mAh | 1.910979 mAh |

All four adaptive prefixes lie below the approximately 3.9845 V onset in the frozen C042 functional, the 4.0 V onset of the memory input, and the 1.5 Ah charge gate. Accordingly, all three competing realized features are zero, while C008 is positive. Positive observed gross plating in that region favors C008 within the specified calibration model. The other models still have nonzero discrepancy uncertainty, so their predictive distributions are not point masses at zero.

Rounds 1 and 3 are closely related waveforms and occupy nearly the same physical region. This is concentrated exploration of the residual disagreement after initialization. It does not establish that this campaign is more efficient than random selection or that it comprehensively explored all waveform mechanisms.

Evidence: [adaptive observations](posterior/adaptive_step_details.csv), [trace-based visual audit](visual/visual_review.json), and `source_code/ah_features.py` in the [frozen LIGHT run archive](../validation_v2/LIGHT_validation_results.zip).

## 4. Does changing hypothesis preference change the selected waveform?

Yes, in a controlled **same-pool scoring comparison**. For each round, the analysis retained the recorded candidate pool, data available before that round, DKL forecast, validity model, and each model's fitted conditional response distribution. It replaced only the belief weights used in acquisition with one quarter for each hypothesis. The original LIGHT Monte Carlo settings and scoring seeds were retained.

![LIGHT same-pool belief counterfactual](figures/LIGHT_same_pool_belief_counterfactual.png)

Candidate suffixes below identify the full candidate IDs in the machine-readable audit. For example, round-1 `p00169` means `hold_seed42_r001_p00169`.

| Round | Logged winner → equal-weight winner | Readout change | Logged winner's rank under equal weights | Equal-weight winner's rank under actual weights |
|---|---|---:|---:|---:|
| 1 | p00169 → p00201 | 600 → 450 s | 5 | 6 |
| 2 | p00198 → p00198 | 300 → 300 s | 1 | 1 |
| 3 | p00129 → p00173 | 600 → 150 s | 3 | 37 |
| 4 | p00170 → p00170 | 600 → 600 s | 1 | 1 |

The following scores are expected information multiplied by predicted validity. Comparisons are meaningful **within a belief-weight column and round**; equal weights give much more prior model uncertainty, so their absolute information scale is much larger.

| Round | Candidate being scored | Score under actual beliefs (nats) | Score under equal beliefs (nats) |
|---|---|---:|---:|
| 1 | Logged winner p00169 | 0.000197425312 | 0.156295225439 |
| 1 | Equal-weight winner p00201 | 0.000192782079 | 0.163703947356 |
| 2 | Common winner p00198 | 0.000045541740 | 0.194388693416 |
| 3 | Logged winner p00129 | 0.000005474511 | 0.339526117167 |
| 3 | Equal-weight winner p00173 | 0.000004178771 | 0.354527165637 |
| 4 | Common winner p00170 | 0.000001615708 | 0.284744494208 |

This shows that model beliefs affect candidate rankings and would change the best member of the recorded pool in rounds 1 and 3. **It does not reconstruct the full campaign that equal weights would have produced.** Different weights during evolution would change selected parents, offspring, and later data. The counterfactual winners were not executed for this analysis, so no alternative physical outcomes or discovery speed are claimed.

The audit also includes one-versus-rest focus objectives for each hypothesis, with the actual scientific weights left intact. These are distinct attention objectives, not additive contributions to global information. In round 4, charge-gated focus falls below the configured information threshold and the ranking uses the validity-times-novelty coverage tie-break. Small Monte Carlo estimates should not be interpreted as exact mutual information or exact additive attribution.

## 5. What was reproduced, and what remains uncertain

The original trained neural weights and response draws were not separately checkpointed. The frozen source, chronological training records, and saved seeds were sufficient to refit each round's response DKL deterministically. Replayed feature means, feature standard deviations, validity estimates, hypothesis weights, expected information, and acquisition scores match all **822 logged candidates**: exactly in round 1, and with a maximum absolute discrepancy of **1.41 × 10⁻¹⁴** across the checked fields in rounds 2–4. Each refit used only initial and earlier adaptive records, never the current response, later responses, or held-out data.

The counterfactual calculations use the original LIGHT approximation: four response-feature draws and approximately 48 stratified mixture draws, with at least four draws for each non-negligible hypothesis. Changing weights also changes the per-model sample allocation according to the original algorithm. Consequently, the replay verifies the implemented decision estimates; it does not remove their Monte Carlo uncertainty or validate the DKL calibration. The alternative rankings have not been certified by a separate Monte Carlo convergence study.

The relative preference for C008 should remain separate from model adequacy. The saved LIGHT report has only four eligible held-out observations, below the required eight, and its C008 transformed held-out RMSE is approximately 0.569, above the configured 0.5 screen. These results support inspecting and improving the experiment-selection strategy, rather than declaring C008 correct from its posterior weight alone. See `adequacy.json`, `summary.json`, and `config.json` in the [frozen LIGHT run archive](../validation_v2/LIGHT_validation_results.zip).

## Files and reproduction

- [acquisition_audit.json](acquisition/acquisition_audit.json): round-by-round replay checks, selections, full candidate programs, and all conditional scenarios.
- [candidate_score_comparisons.csv](acquisition/candidate_score_comparisons.csv): original and alternative scores/ranks for every recorded candidate.
- `acquisition/replayed_forecasts_round001.npz` through `acquisition/replayed_forecasts_round004.npz`: recovered feature forecast draws, moments, validity, and candidate IDs; these are predictions, not new observations.
- [analyze_acquisition.py](acquisition/analyze_acquisition.py): deterministic score replay using the frozen source and journals.
- [make_path_figures.py](acquisition/make_path_figures.py): figures derived from the verified audit and posterior tables.
- Figure files are provided as PNG for previews, SVG for editing, and PDF for sharing.

### Reproduce the acquisition audit

The authoritative frozen run is distributed as [validation_v2/LIGHT_validation_results.zip](../validation_v2/LIGHT_validation_results.zip). Extract it so the repository contains `4 Hypothesis Based Discovery/validation_v2/LIGHT_validation_results/config.json` and the neighboring journals and `source_code/` directory. The ZIP already includes the `LIGHT_validation_results/` top-level directory.

From the repository root:

```bash
python -m zipfile -e "4 Hypothesis Based Discovery/validation_v2/LIGHT_validation_results.zip" "4 Hypothesis Based Discovery/validation_v2"
python "4 Hypothesis Based Discovery/path_analysis_v2/acquisition/analyze_acquisition.py"
```

The replay script defaults to the extracted sibling `validation_v2/LIGHT_validation_results` directory. For another location, pass it explicitly:

```bash
python "4 Hypothesis Based Discovery/path_analysis_v2/acquisition/analyze_acquisition.py" --run-dir "/absolute/path/to/LIGHT_validation_results"
```

The script writes refreshed audit tables and recovered forecasts into `path_analysis_v2/acquisition/`. It refits the DKL from saved observations and scores recorded candidates; it does not run physical experiments. Use an environment matching [replay_environment.json](acquisition/replay_environment.json) for the closest numerical reproduction. Replay requires NumPy, SciPy, and PyTorch; the figures additionally require pandas and Matplotlib. The [frozen source hashes](acquisition/frozen_source_hashes.json) identify the original implementation.

### Regenerate the figures

The supplied tables are enough to regenerate the figures without extracting the physical run or replaying the DKL:

```bash
python "4 Hypothesis Based Discovery/path_analysis_v2/acquisition/make_path_figures.py"
```

The figure script reads `posterior/` and `acquisition/` and writes PNG, SVG, and PDF files to `figures/`. It locates these directories relative to its own file, so the command can be run from any working directory.
