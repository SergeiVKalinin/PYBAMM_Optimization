# Active Hypothesis Discovery: FULL-run technical report

PyBaMM • Genetic algorithms and joint deep kernel learning • December 25, 2026

C008 wins the relative comparison; the experiment does not yet establish an adequate damage law.

The archived FULL run has completed all 80 adaptive rounds and all 16 reserved tests. Its final manifest was written at 10:32 a.m. Eastern Standard Time on December 25, 2026. This report audits the completed result, including the previously interrupted and recovered campaign, at a fixed repository revision.[^1]

Principal findings

| Question | Finding |
| --- | --- |
| Which hypothesis wins? | Recalibrated C008; final odds over C042 are about 9.20 × 10²⁹:1. |
| Is the winner adequate? | No candidate passes the declared screen. C008 held-out log-response RMSE is 0.5216; the limit is 0.5000. |
| How was exploration selected? | Rounds 1–3: expected hypothesis information. Rounds 4–80: predicted validity × latent novelty. |
| Did prediction improve? | C008 reserved-set RMSE rose from 0.4267 after initialization to 0.5216 after the complete campaign. |
| What did the physical probes achieve? | Maximum SOC proxy was 54.70%. No program reached the 80% target. |
| What Pareto front can be shown? | Final SOC versus full 600 s deposition: 26 learning-set points; 35 when reserved tests are included. |

The distinction between relative preference and adequacy is central. A Bayesian model bank must allocate its probability among the candidates supplied to it, even when all candidates are incomplete. Here C008 is the strongest explanation within the declared bank, but its systematic errors and the early exhaustion of discrimination argue for revising the next experiment before repeating the same FULL campaign.[^2][^3]

The study objective remains identification of the waveform–damage relationship. The charging and Pareto results are useful physical diagnostics; they do not replace hypothesis identification with a damage-minimization objective.

## 1. Scope, completion, and provenance

The audited campaign is hold_seed42_information, run 20261224T211646Z_active_v2_full_42fbff, at repository commit 1aa4b7a102237d5d121dd067207307e2dbc7c5aa. It executes one hold grammar, seed 42, and the information policy. Other supported grammars and policies were not compared.[^4]

Table 1. Scientific evaluation budget

| Stage | Evaluations | Eligible | Excluded | Use |
| --- | --- | --- | --- | --- |
| Initialization | 32 | 18 | 14 | Fit hypotheses and surrogate |
| Adaptive rounds | 80 | 60 | 20 | Sequentially update learning |
| Reserved tests | 16 | 16 | 0 | Evaluate frozen final fits |
| Total | 128 | 94 | 34 | 78 learning + 16 test observations |

The run records 67,160 proposal scores. Those are inexpensive candidate assessments in the evolutionary search, not 67,160 electrochemical simulations. There were 128 candidate simulator calls and four calibration calls across two startup sessions. The accumulated recorded computation time is 1,718.38 s, or 28.64 min; this is not the wall-clock interval from the original prior-day start to final publication.[^5]

### Recovery and version interpretation

The earlier round-3 duration error is historical. The final manifest declares completion, and a source-migration receipt documents the recovery. The stored scientific configuration retains notebook_version 2.0.0, while the executed source snapshot contains the 2.0.1 repair. The migration changed duration/recovery handling rather than the scientific feature definitions or acquisition objective. The report therefore follows the executed source hashes and final journals, rather than treating a retained failure.json as the current status.[^6]

### What was independently checked

The audit verified 243 downloaded archive objects against their pinned Git blob identities and sizes. It reconstructed all 82 saved posterior states, checked all 80 presimulation selections, and reconciled all 121 traces referenced by the final journal with their physical summaries. Four additional trace files not referenced by the final records were excluded from scientific calculations. No electrochemical simulation was rerun.

The complete 124 MB proposal journal was not downloaded or rescored. The proposal count comes from the manifest; the selected-decision audit uses the actual prospective plans, frozen code, and recorded outcomes.

## 2. Physical experiment and meaning of damage

The evaluator uses PyBaMM 26.3.0 with the Doyle–Fuller–Newman model and OKane2022 parameters, isothermal at 298.15 K. Partially reversible lithium plating is enabled; SEI growth, particle cracking, loss of active material, and porosity evolution are disabled. The target is therefore a simulated plating response under this restricted physical model, rather than an observed probability of cell failure or a model of every degradation mechanism.[^7][^8]

Each waveform begins from the same fresh reference state. Within a waveform, the full solution state passes from one control segment to the next. The FULL mesh uses 20 points in each configured spatial coordinate, relative tolerance 10⁻⁶, absolute tolerance 10⁻⁸, and a regular 2 s output interval supplemented by scheduled readouts.[^9][^10]

### Gross deposition is the primary response

$$
D_\mathrm{gross}(t_o)=\frac{A_\mathrm{elec}}{3.6}\int_0^{t_o}\sum_j\Delta x_j\,[-j_{\mathrm{pl},j}(t)]_+\,dt\quad[\mathrm{mAh}]
$$

Here [u]₊ denotes max(u, 0), and jpl is the volumetric plating interfacial current density. The evaluator takes the depositing contribution locally before spatial integration. Gross deposition accumulates deposition activity; later stripping does not subtract it. Signed net plating, active metallic-lithium inventory, and dead-lithium increase are stored separately. They answer different physical questions.

For the highest-SOC probe I003, gross deposition is 34.0955 mAh, while the dead-lithium increase is only 0.0109924 mAh. Calling both quantities irreversible capacity loss would be incorrect. Throughout the report, “damage” refers to the explicitly named deposition or inventory metric.

### SOC is a calibrated concentration proxy

$$
S(t)=0.20+0.60\,\frac{\overline c_n(t)-c_0}{c_{80}-c_0}
$$

The references are c₀ = 6,811.7592 and c₈₀ = 24,243.3737 mol m⁻³, with OCV references 3.485510 and 4.038731 V. Plotted SOC percentages use this negative-electrode concentration calibration. They are not an independently validated nominal-capacity SOC definition under arbitrary aging conditions.[^11]

## 3. The actual hypothesis bank: C042 and C008

The prospective bank contains C042, C008, charge-gated exposure, and voltage-memory dose. The original broad peak/dose/time-weighted summaries remain retrospective controls in the code; they are not the four candidates assigned posterior probabilities in this FULL run. Each active hypothesis is a mathematical functional of realized voltage and current through the prescheduled readout. Grammar identity and genetic ancestry do not enter its scientific definition.[^12]

### C042: thresholded voltage–current deposition rate

$$
r_{042}(V,I)=|I|\left[4.497970-\frac{17.922326}{V}\right]_+\left|4.2559376-\frac{17.958200}{V}\right|
$$

C042 has a voltage onset at approximately 3.98454 V. Below that onset the entire rate is zero, whatever the current magnitude. Above it, the voltage factors and absolute current determine the instantaneous prediction. Consequently, observed positive gross deposition below the onset is a direct challenge to this zero-intercept structural model.

### C008: squared nonlinear voltage–current rate

$$
\begin{aligned}r_{008}(V,I)=\big[&0.0602197(-I)(V-6.0706974)\\&\times(2V-6.6716771)(V-4.0286224)\big]^2\end{aligned}
$$

C008 has a different voltage dependence and a squared current dependence. It can predict positive deposition in regions where C042 is exactly zero. Both printed rate expressions are invariant to reversing the current sign; that symmetry is a falsifiable property of the formulas, not an assumed symmetry of electrochemistry.

$$
F_h(t_o)=\frac{1000}{3600}\int_0^{t_o}r_h(V(t),I(t))\,dt,\qquad h\in\{042,008\}
$$

The rates are interpreted in amperes using numerical V/A inputs and the manuscript's dimensional fitted coefficients. Their integrals are in mAh. These formulas are the frozen rate structures, but the primary Bayesian comparison subsequently learns a positive calibration slope on a transformed response. “C008 wins” therefore means that its recalibrated cumulative descriptor wins this specified comparison.

## 4. Charge-gated and memory hypotheses

### Charge-gated exposure

$$
\begin{aligned}J(t)&=\frac{[-I(t)]_+}{5\,\mathrm{A}},\qquad Q(t)=\frac{1}{3600}\int_0^t-I(s)\,ds\quad[\mathrm{Ah}],\\F_Q(t_o)&=\int_0^{t_o}J(t)^2\,\mathbf{1}\{Q(t)>1.5\,\mathrm{Ah}\}\,\frac{dt}{3600}.\end{aligned}
$$

This candidate proposes that damaging current exposure begins only after a net supplied-charge gate. Reverse current reduces Q; it is not silently discarded from the charge balance. The exposure itself counts only charging current. The implementation resolves current zeroes and charge-gate crossings within each piecewise-linear observed-current interval, limiting sampling artifacts at the threshold.[^13]

### Voltage-memory dose

$$
\begin{aligned}x(t)&=\left[\frac{V(t)-4.0\,\mathrm{V}}{0.2\,\mathrm{V}}\right]_+,\\240\,\mathrm{s}\,\dot M(t)&=x(t)-M(t),\quad M(0)=0,\\F_M(t_o)&=\int_0^{t_o}x(t)M(t)\,\frac{dt}{3600}.\end{aligned}
$$

Memory persists across segment boundaries. This functional distinguishes a sustained elevated-voltage exposure from a brief recent excursion at the same instantaneous voltage. The 240 s relaxation time is fixed in this campaign; it is not inferred. An instantaneous control functional, F₁ = ∫x² dt/3600, is evaluated separately to assess whether the chosen memory term adds predictive value.

### Why the candidates can disagree

At voltages below the C042 and memory onsets and before the charge gate, C042, charge-gated exposure, and memory all predict zero mean damage under the declared zero-intercept link. C008 can remain positive. Conversely, above-threshold voltage histories, large supplied-charge histories, and reordered exposures can change the candidate scores differently. The first three adaptive observations fell in the first situation: all had positive C008 features and zero features for the three competitors.

Such a test discriminates the particular mathematical alternatives supplied to the bank. It does not establish that no other threshold, baseline term, combined mechanism, or memory timescale could explain the same data. This distinction becomes important when interpreting the final probability concentration.

## 5. Calibration and Bayesian model selection

Each candidate is a one-feature, zero-intercept, positive-slope regression in log-transformed space. For gross deposition D at the scheduled readout, the model is:[^14][^15]

$$
\begin{aligned}y_i&=\log\!\left(1+\frac{D_i}{1\,\mathrm{mAh}}\right),\qquad X_{ih}=\log(1+F_{ih}/s_h),\\y_i&=\beta_hX_{ih}+\epsilon_{ih},\qquad \epsilon_{ih}\mid\sigma_h^2\sim\mathcal{N}(0,\sigma_h^2),\quad\beta_h>0.\end{aligned}
$$

The feature scales are 1 mAh for C042 and C008, and 0.1 in the respective recorded dose units for the charge and memory features. All four models begin with probability 0.25. The common prior is:

$$
\sigma_h^2\sim\mathrm{IG}(2.5,0.25),\qquad \beta_h\mid\sigma_h^2\sim\mathcal{N}(0,4\sigma_h^2)\ \text{conditioned on }\beta_h>0.
$$

The Gaussian likelihood is integrated over slope and discrepancy variance against the positive-slope normal–inverse-gamma prior, including the truncation correction. The model bank then normalizes the integrated evidences:

$$
p(h\mid\mathcal{D})=\frac{\pi_h\,p(\mathcal{D}\mid h)}{\sum_k\pi_k\,p(\mathcal{D}\mid k)}.
$$

Each update fits the unique eligible training set from the fixed prior, avoiding recursive double counting. One scheduled observation contributes one likelihood term per physical program. Diagnostic prefixes are not treated as independent repetitions. Held-out outcomes never enter these updates.

Table 2. Final calibration parameters; intervals are 95% posterior credible intervals

| Model | Final mean slope | 95% interval |
| --- | --- | --- |
| C042 | 1.2407 | [0.9618, 1.5196] |
| C008 | 1.1665 | [1.0831, 1.2498] |
| Charge gated | 3.5234 | [0.6052, 6.7291] |
| Memory | 4.7230 | [1.3376, 8.1904] |

The discrepancy distribution represents mismatch between approximate formulas and deterministic simulator outputs; it is not experimentally measured cell-to-cell noise. Model probability, predictive uncertainty, and probability of successful probe completion are different quantities. None is a measured probability that a real cell will be damaged.

## 6. Waveform algebra and genetic search

A genome contains one to eight typed holds. Each segment specifies current or voltage control, a level, and a duration. Current commands lie in [−15, 0] A and voltage commands in [3.4, 4.2] V. Each duration is at least 30 s, and normalization preserves a total 600 s horizon. The additional readout gene takes values 150, 300, 450, or 600 s.[^16]

Negative current denotes charging. Under voltage control, the realized current depends on the evolving cell state and can exceed 15 A in magnitude or become positive. The separate physical response guard permits at most 30 A absolute current and restricts terminal voltage to 3.4–4.2 V. These response limits and current-command limits must not be conflated.

### One adaptive round

The search rescores archived programs under the current posterior and surrogate, generates a fresh population of 128 admissible candidates, and evolves five generations of up to 128 unique offspring each. Size-three tournaments choose parents. Elitist survival retains the best 128 parent/offspring candidates. Only one resulting program is evaluated physically in that round.

Table 3. Genetic mechanisms

| Mechanism | Executed setting or behavior |
| --- | --- |
| Immigration | 0.15 probability per offspring-generation attempt |
| Crossover | 0.35 probability outside the immigrant branch; join parent prefix and suffix |
| Mutation | 0.90 default probability; structural and parameter mutations |
| Readout redraw | Additional 0.25 probability; can redraw the same value |
| Level mutation | Gaussian perturbation, standard deviation 10% of control range |
| Duration mutation | Multiplicative exp(N(0, 0.3²)), then horizon projection |
| Structural edits | Insert, delete, split, merge, reorder, or change control mode |

Splitting preserves the represented hold. Merging same-mode pieces projects back into the chosen grammar and records its approximation error. Continuously checked command admissibility is separate from the sampled representation supplied to the neural model. Operator labels record ancestry, not proof that every labeled mutation changed a value.

### Identity, reuse, and causal prefixes

Command identities merge analytically equivalent adjacent pieces. A separate prefix identity prevents counting the same observed history twice merely by changing an unobserved future suffix. Previously observed commands can supply genetic parents, but cannot create new independent evidence by duplication. Reserved test prefixes are excluded from selection. These checks concern command equivalence, rather than equality of the four scientific descriptors.[^17]

## 7. How joint deep kernel learning was realized

The surrogate forecasts the four electrical-history features before the physical response is known. It samples the prescribed command prefix at 128 points, representing mode and normalized level, and appends the readout divided by 600 s. The resulting 385 inputs pass through a jointly trained 385 → 32 → 4 tanh encoder. No command after the observation time enters this response encoder.[^18]

The four log(1 + feature) outputs are standardized on the current training set. An exact matrix-normal Gaussian process uses an RBF row covariance and a learned positive-definite output correlation matrix. Its neural encoder, kernel, noise, and output correlation are fitted together by marginal likelihood. This follows the general learned-feature-plus-GP principle of deep kernel learning, with the specific implementation described here.[^19]

$$
K_{ij}=\sigma_f^2\exp\!\left[-\frac{\|z_i-z_j\|^2}{2\ell^2}\right]+\sigma_n^2\delta_{ij},\qquad z_i=f_\theta(a_i).
$$

Each saved fit performs 80 Adam steps at learning rate 0.015, with weight decay 10⁻⁵, gradient-norm clipping at 20, and retention of the best likelihood state. The code uses CPU float64 tensors. A CUDA-enabled PyTorch installation does not imply this implementation ran on a GPU. The 80 recorded round fits total 34.17 s, with median 0.324 s.

### Response uncertainty and completion probability

The conditional response GP uses eligible observations only: 78 at the final fit. A regularized Bayesian logistic validity model uses all 112 initial/adaptive outcomes, including 34 excluded probes. Its inputs combine 12 command summaries with a full-horizon latent representation. A Laplace approximation and 24-point Gauss–Hermite quadrature produce the estimated completion probability.

Candidates receive correlated draws of the four features, including response noise; forecasts are transformed back from log space and constrained to nonnegative cumulative scores. A numerically integrated, known charge-gated feature replaces only that output for admissible all-current charging commands. Voltage-dependent outputs remain forecast quantities even under current control.

The predictive distribution preserves within-candidate feature correlation, but does not integrate neural-weight or kernel-hyperparameter uncertainty. Its interval calibration therefore has to be tested empirically; an expressive encoder and a GP likelihood alone do not guarantee calibrated uncertainty in unexplored waveform regimes.

## 8. Acquisition, prioritization, and the fallback

Before each physical evaluation, the current posterior weights the hypotheses in a predictive mixture. Candidate features are sampled from the joint DKL forecast, and the expected change in knowledge of the hypothesis identity is estimated over possible outcomes. This expected information is multiplied by the probability that the full probe will be valid:[^20][^21]

$$
A(a)=\widehat P(\mathrm{valid}\mid a,\mathcal{D})\;\mathbb{E}_{F\sim q_\mathrm{DKL}}\!\left[I(H;Y\mid F,\mathcal{D})\right].
$$

The search uses eight correlated feature draws per candidate and approximately 96 stratified predictive-mixture draws, with at least four draws for each non-negligible hypothesis. Common random draws reduce noise in candidate ranking. The selected program, its prescheduled readout, model state, and acquisition components are saved before the simulator is called.

### The numerical thresholds materially shape behavior

Table 4. Declared acquisition cutoffs

| Condition | Implemented consequence |
| --- | --- |
| Acquisition ≤ 10⁻⁷ nats | Information rank component becomes zero; rank by predicted validity × nearest-observed latent distance. |
| Estimated information < 10⁻¹² | Set the estimate to zero. |
| Model entropy ≤ 10⁻¹⁴ nats | Return zero information directly. |
| Mixture-source probability ≤ 10⁻¹⁵ | Skip that source component during information sampling. |

All 80 decisions used global hypothesis focus. The run did not manually favor C008 at some rounds and C042 at others. Hypothesis preference shaped the search through the predictive mixture and resulting information score until that score fell below the selection threshold; thereafter latent coverage and validity shaped the selection.

### What this means scientifically

When the model bank assigns almost all probability to C008, its own expected information about the remaining model identity is necessarily very small. A zero acquisition at that point does not establish that every waveform produces the same physical information, or that a missing hypothesis could not be distinguished. It says that the declared closed bank and its current probabilities offer little remaining information under the implemented tolerances.

The workflow places model inference inside the sequential experiment loop. Its limitation in this run is that the useful relative-discrimination phase ended almost immediately, while the campaign continued to its fixed 80-round budget.

## 9. How hypothesis support evolved

![Figure 1](figures/posterior_evidence_path.png)

Figure 1. Reconstructed hypothesis probabilities against the number of eligible learning observations. The logarithmic probability view reveals changes hidden when C008 is printed as 1.000. The initial batch was fixed in advance; its intermediate updates shown here are retrospective diagnostics, not decisions that changed initialization.[^22]

Initialization supplied 99.9995324% of the total decrease in model entropy. The overwhelming preference for C008 therefore preceded the evolutionary experiment-selection phase. All 82 archived posterior states were reproduced exactly in log evidence.

## 10. Relative winner and contrary evidence

Table 5. Relative model support[^23]

| Model | After initialization | Final probability | Final log evidence |
| --- | --- | --- | --- |
| C042 | 4.11964 × 10⁻⁷ | 1.08637 × 10⁻³⁰ | −119.1655 |
| C008 | 0.99999958744 | 1.0 (rounded) | −50.1708 |
| Charge gated | 2.27952 × 10⁻¹⁰ | 8.22276 × 10⁻⁴¹ | −142.4699 |
| Memory | 3.68293 × 10⁻¹⁰ | 3.36574 × 10⁻⁴⁰ | −141.0606 |

C008 exceeded 95% weight after the second eligible initial observation, 99.673% after the third, and 99.9999587% after initialization. Its initial odds over C042 were 2.43 million:1. The final log Bayes factor is 68.99471, or approximately 9.20 × 10²⁹:1.

The displayed final value 1.0 is rounded; combined alternative mass is 1.08637 × 10⁻³⁰. These probabilities express support within the four supplied models, their priors, and their discrepancy likelihood.

### The evidence was not uniformly confirmatory

Ten eligible observations reduced the odds of C008 against C042. Seven occurred in adaptive rounds 17, 30, 39, 49, 51, 52, and 71. The strongest adaptive contrary update was round 51, which reduced the C008:C042 log odds by 2.37052. The bank therefore responded to contrary evidence, although the accumulated earlier support was too large for these observations to reverse the leader.

### What was tested successfully

Table 6. Positive measured features, using a 10⁻¹² numerical threshold[^24]

| Eligible stage | C042 > 0 | C008 > 0 | Charge > 0 | Memory > 0 |
| --- | --- | --- | --- | --- |
| Initial, n = 18 | 4 | 18 | 1 | 4 |
| Information rounds 1–3, n = 3 | 0 | 3 | 0 | 0 |
| Coverage rounds 4–80, n = 57 | 15 | 57 | 0 | 12 |
| Reserved tests, n = 16 | 10 | 16 | 4 | 10 |

Zero-gate cases challenge the declared zero-intercept model, but only one of 78 learning observations activates its gate. Positive-gate behavior, alternative gate locations, and gate-plus-baseline models remain poorly tested.

## 11. The actual acquisition path

![Figure 2](figures/full_acquisition_timeline.png)

Figure 2. Saved acquisition, predicted validity, eligibility, and scheduled readout for every adaptive round. Rounds 1–3 use expected hypothesis information. All 77 subsequent rounds use the configured validity–coverage fallback. Exactly zero recorded information from round 17 onward is plotted at a display floor. Crosses denote excluded probes, not damage observations.[^25]

## 12. How the selected waveforms changed

![Figure 3](figures/full_command_evolution.png)

Figure 3. Prescribed current and voltage commands for all 80 selected genomes. These maps show the complete planned programs, including suffixes that may not have been physically executed after a failure. They document evolving command diversity under the selection policy; they do not establish that all displayed segments contributed evidence.[^26]

Selected programs included 74 mixed-control, three current-only, and three voltage-only waveforms. They averaged 4.66 segments. Readouts of 150/300/450/600 s occurred 13/17/24/26 times. Sixty selected proposals originated in the final two genetic generations.

## 13. Held-out adequacy: the winner still fails

The final scientific assessment uses 16 programs reserved before learning, with four programs in each of four waveform regimes. Their observations are excluded from hypothesis fitting, DKL fitting, and validity fitting. The primary damage-law test conditions on their measured electrical features; it does not include error in forecasting those features before execution.[^27]

Table 7. Frozen final models on the reserved tests

| Model | Log-response RMSE | 90% coverage | Mean log predictive density |
| --- | --- | --- | --- |
| C042 | 1.02145 | 14/16 = 87.5% | −1.46339 |
| C008 | 0.52156 | 13/16 = 81.25% | −0.79869 |
| Charge gated | 1.76780 | 16/16 = 100% | −2.06724 |
| Memory | 1.72203 | 14/16 = 87.5% | −2.04005 |

RMSE is measured in y = log(1 + D/1 mAh), so these numbers are not mAh. Larger log predictive density is better. The recorded screen requires at least eight eligible reserved observations, at least 75% coverage of central 90% intervals, RMSE no greater than 0.5, leading model probability at least 95%, and transformed training-response range at least 0.01.

C008 passes the probability, sample-count, coverage, and response-range criteria, but exceeds the RMSE limit by 0.02156, or 4.31% of the permitted value. The declared result is none_adequate_by_prespecified_predictive_screen. This is a failure of that declared screen; it is not a claim that 0.5216 is universally unacceptable for every possible downstream use.[^28][^29]

### Why high coverage alone is insufficient

The charge-gated model covers all 16 outcomes but has poor point accuracy and broad intervals. The Gaussian discrepancy model also assigns some probability to negative transformed damage. Mean predictive mass below zero is approximately 0.91% for C008, 23.08% for C042, 40.47% for charge gated, and 41.60% for memory. Coverage obtained partly from broad, physically imperfect uncertainty is not equivalent to a precise explanatory law.

The 16 reserved programs form a deliberate stratified stress test, not a random uniform sample of the entire grammar and not replicated independent cells. Their regime-specific errors are more useful for planning the next campaign than a universal generalization claim from a single aggregate score.

## 14. Predictions versus observed damage

![Figure 4](figures/heldout_model_comparison.png)

Figure 4. Observed and predicted transformed damage for the 16 reserved programs, conditional on the measured waveform features. Symbols identify the four regimes; bars are central 90% integrated predictive intervals. The same saved Monte Carlo seed reproduces the archived coverage. The broad intervals of the weaker candidates should be read together with their errors and below-zero probability.[^30]

## 15. Did additional exploration improve prediction?

![Figure 5](figures/c008_heldout_learning_curve.png)

Figure 5. Retrospective reserved-set scoring of successive training prefixes. Each state uses only the eligible data available by that round; the reserved outcomes never guide fitting or acquisition. The aggregate test error rises despite increasing relative support for C008. The horizontal threshold is the prespecified final adequacy limit.[^31][^32]

C008 RMSE rises from 0.42673 after initialization to 0.49160 at round 3 and 0.52156 at round 80, a 22.2% increase from the initial fit. Mean log predictive density declines from −0.59514 to −0.79869. This documents the outcome of this campaign; a matched baseline would be needed to attribute the deterioration to a particular selection policy.

## 16. Where C008 is systematically wrong

![Figure 6](figures/c008_residuals_by_regime.png)

Figure 6. Individual C008 residuals separated by the four reserved waveform regimes. Residuals use observed minus predicted log response; group means and coverage are in Table 8. All three interval misses are in the high-current/voltage-tail regime: heldout003, heldout007, and heldout015.[^33]

Table 8. C008 regime diagnostics

| Reserved regime (n = 4 each) | Mean residual | RMSE | Coverage |
| --- | --- | --- | --- |
| Current steps | −0.30252 | 0.30980 | 4/4 |
| Current then voltage | +0.45075 | 0.45418 | 4/4 |
| Pulse and rest | +0.31068 | 0.33746 | 4/4 |
| High current / voltage tail | +0.80706 | 0.81974 | 1/4 |

The high-current/tail group averages 27.2766 mAh gross deposition. Its consistent underprediction motivates testing missing baseline, interactions, or state dependence. It does not identify one missing microscopic mechanism from these four test waveforms.

## 17. Surrogate uncertainty and feasibility

There are two distinct predictive tests: whether a proposed command produces the forecast electrical feature, and whether the measured feature explains deposition. The first governs acquisition quality; the second governs the scientific hypothesis. A strong result in one does not rescue a weak result in the other.

Table 9. Prospective DKL feature prediction on completed reserved programs[^34]

| Forecast feature | RMSE in feature units | 90% coverage | Interpretation |
| --- | --- | --- | --- |
| C042 | 5.2378 mAh | 6/16 = 37.5% | Poor nominal interval coverage |
| C008 | 3.7874 mAh | 2/16 = 12.5% | Strongly undercovered |
| Charge gated | 0.01277 dose units | 12/16 = 75% | Includes 8 analytically known cases |
| Memory | 0.01119 dose units | 16/16 = 100% | Small sample; coverage alone insufficient |

For charge-gated exposure, the eight cases requiring an actual forecast have only 4/8 coverage and RMSE 0.01806; the other eight have a known all-current feature. Combining the two subsets conceals that difference. The C008 and C042 undercoverage directly limits confidence in the calculated information ranking before the physical experiment is run.

### Completion forecasts

Across the 80 selected adaptive probes, mean predicted validity is 0.8438 and actual eligibility is 60/80 = 0.75. These selections are adaptively chosen and are not a clean validation set. On the reserved set, all 16 probes complete, while mean predicted validity is 0.6656 and the Brier score is 0.1986. An all-success set cannot validate discrimination or calibration for failure cases.[^35]

### Consequences for the next implementation

The report supports testing or calibrating the full prospective response distribution, including out-of-regime cases, before interpreting small estimated information differences as reliable rankings. Useful checks include empirical coverage by waveform regime, comparison with a simple descriptor-GP baseline, and an explicit allowance for model discrepancy in unvisited regions.

Poor forecast calibration may affect search quality, but this single run does not isolate it as the cause of the selected path. Posterior concentration, fallback thresholds, the available grammar, and feasibility exclusions all act simultaneously. The saved round-by-round plans make those effects auditable, but a controlled comparison is still required.

## 18. Physical coverage of competing regimes

![Figure 7](figures/physical_exploration_and_feature_coverage.png)

Figure 7. Realized maximum voltage and net charge through each program's own scheduled readout, together with exact positive-functional counts. Threshold lines orient the coverage but do not replace trajectory integration. The first three adaptive choices are marked. No eligible adaptive probe activates the charge-gated functional.[^36]

## 19. Physical outcomes and excluded probes

Table 10. All physical metrics in this table use the complete 600 s horizon[^37]

| Eligible stage | Final SOC median [range] | Gross deposition median [range], mAh | Median dead-Li increase, µAh |
| --- | --- | --- | --- |
| Initial, n = 18 | 37.82% [18.28–54.70] | 6.5303 [0.03108–34.0955] | 1.5292 |
| Adaptive, n = 60 | 31.34% [16.83–44.69] | 3.1933 [0.07160–13.8123] | 0.7894 |
| Reserved, n = 16 | 40.92% [29.30–53.45] | 9.0495 [1.40687–29.1256] | 1.8218 |

The lower median deposition in the adaptive set accompanies a lower median achieved SOC. It is a property of the sampled waveforms, rather than evidence that the hypothesis-information objective optimized charging efficiency or damage. Two eligible programs finish below the initial 20% SOC reference.

### No target crossing

No candidate reached the 80% SOC proxy target, either in the final records or at any recorded time in the 121 referenced traces. The maximum was 54.70016% in initial probe I003. The largest adaptive endpoint was 44.68670% in R071. Time to 80% is therefore undefined for the reported candidates; an unreached target must not be represented as a successful 600 s charge.

### Why 34 attempts did not enter inference

Table 11. Final status distribution

| Final status | Count |
| --- | --- |
| Completed eligible probe | 94 |
| Physical event | 11 |
| Segment-initial model event | 8 |
| Numerical failure | 8 |
| Initial model event | 7 |

Eligibility requires admissibility, tracking, valid metrics, and completion of the whole prescribed probe. Eight excluded programs reached their earlier scheduled readout with a finite response but failed later: I008, I009, I010, I021, I024, R005, R012, and R070. They remain excluded under the declared full-probe contract. Consequently, the likelihood describes successful complete probes and does not directly characterize all attempted high-stress programs.

A numerical failure is not assigned an invented damage value. The failed outcomes inform completion prediction, while their partial trajectories are retained for feasibility diagnostics. A future censored-data design could use partial outcomes, but would require a separately specified observation model.

## 20. Pareto fronts at a common 600 s horizon

![Figure 8](figures/pareto_fronts_600s.png)

Figure 8. Observed Pareto fronts for final SOC versus gross deposition (upper panel) and dead-lithium increase (lower panel), using eligible complete 600 s probes. Initial, learning, and all-observation fronts are distinguished. Connecting lines organize discrete observations; intermediate protocols have not been simulated. The shaded low-SOC region includes discharging probes.[^38]

## 21. How the observed front developed

![Figure 9](figures/pareto_front_evolution_learning_only.png)

Figure 9. Learning-only gross-deposition/SOC fronts after initialization and through adaptive rounds 3, 20, 40, and 80. Reserved tests are excluded throughout. The lower panel separates initial and adaptive membership. Increasing front density documents additional observed trade-offs, not convergence to a globally optimal front.

The initial front contains 15 points; the final learning front contains 26, comprising 12 initial and 14 adaptive members. Adding the reserved tests produces a separate 35-point front: 12 initial, 12 adaptive, and 11 reserved. The reserved additions are validation coverage and must not be counted as adaptive discoveries.

## 22. Representative realized waveforms

![Figure 10](figures/representative_waveforms.png)

Figure 10. Actual current, terminal voltage, SOC proxy, and cumulative gross deposition for five representative programs. Negative current charges. Markers show the scheduled inference readout: 300 s for R080 and 600 s for the other examples. These are simulated response traces, unlike the planned-command map in Figure 3.[^39]

## 23. Reading the physical trade-offs correctly

The reported gross-deposition front maximizes final SOC and minimizes deposition at the common 600 s endpoint. A point dominates another only if it is at least as good on both criteria and strictly better on one. This is an empirical front over observed valid candidates; the acquisition was not optimizing these two objectives.

Table 12. Selected anchors on the all-observation gross-deposition front

| Probe | Final SOC | Gross at 600 s, mAh | Interpretation |
| --- | --- | --- | --- |
| I028 | 18.2775% | 0.031082 | Smallest deposition, but net discharge |
| R036 | 20.2012% | 0.071597 | Very little net charging |
| R019 | 24.3765% | 0.457691 | Low-deposition charging trade-off |
| R043 | 29.4410% | 1.399040 | Adaptive intermediate trade-off |
| R072 | 41.0962% | 8.597583 | Later adaptive front member |
| R071 | 44.6867% | 12.181459 | Highest adaptive SOC |
| H011 | 53.4497% | 29.125571 | Reserved high-SOC case |
| I003 | 54.7002% | 34.095498 | Highest overall SOC; initial batch |

I028 applies 3.45306 V for the entire probe, discharges approximately 0.08799 Ah, and ends below the initial SOC. Its low deposition does not make it an attractive charging protocol. Restricting the front to final SOC at least 20% leaves 34 points; R036 is its minimum-deposition endpoint. The separate dead-lithium front contains 41 points because irreversible-inventory increase and gross deposition order waveforms differently.

### Do not mix observation times

Thirty of 94 eligible programs have full-horizon gross deposition more than twice the deposition at their scheduled inference readout. R080 has 1.37216 mAh at 300 s but 6.80720 mAh at 600 s. Pairing its early deposition with its final 37.9252% SOC would materially distort the trade-off. The hypothesis analysis uses scheduled prefixes; the Pareto analysis uses full common-horizon outcomes.

### Representative programs

I003 uses −15 A for 60 s followed by 4.18 V for 540 s. R036 uses −1.72045 A for 77.8626 s followed by 3.47985 V for 522.137 s. R071 uses −7.30207 A, then −11.7334 A, then 4.00024 V. Exact durations and coefficients for every front member, including the unrounded programs behind these summaries, are supplied in the CSV/JSON audit package.

## 24. Frozen equations and the memory ablation

### Which equation wins depends on the stated comparison

The primary bank recalibrates a cumulative descriptor in log-response space. A separate diagnostic keeps the manuscript coefficients frozen and evaluates raw-mAh error. These are different questions, and they produce different rankings.[^40]

Table 13. Reserved-set performance without recalibration; log losses additionally computed from archived predictions

| Frozen equation | Raw mAh RMSE | Log-response RMSE |
| --- | --- | --- |
| C042 | 5.36339 | 1.05921 |
| C008 | 10.06169 | 0.74408 |
| Charge endpoint | 8.45652 | 0.95769 |
| Memory endpoint | 12.66665 | 1.33560 |

Frozen C042 is best under raw damage RMSE; frozen C008 is best under the log-response loss. Recalibration improves C008's log RMSE from 0.74408 to 0.52156. Its final slope is 1.16646 with 95% interval [1.08313, 1.24980], excluding the frozen value 1. Thus the Bayesian result is support for a recalibrated feature structure, not a blanket validation of the printed coefficients. The printed charge and memory endpoint regressions also differ from the primary causal cumulative candidates.

### The chosen memory term adds no demonstrated benefit

Table 14. Instantaneous versus memory dose[^41]

| Ablation model | Log-response RMSE | Mean log predictive density |
| --- | --- | --- |
| Instantaneous voltage dose F₁ | 1.52740 | −1.91343 |
| 240 s memory dose F₂ | 1.72203 | −2.04005 |

The paired mean F₂-minus-F₁ log score is −0.12662, favoring the instantaneous term. Their features correlate at 0.99463 over the 94 eligible programs. This dataset therefore offers little independent separation of these two specific descriptors, and no demonstrated predictive advantage from the fixed 240 s memory term. It does not rule out other memory timescales or representations.

The ablation's reported F₂ coverage is 75%, versus 87.5% in the main adequacy file. Its interval calculation uses 256 draws and a different seed, rather than the main assessment's 2,048 draws. The deterministic RMSE and predictive-density calculations agree. This difference is interval-sampling variability, not evidence of a different fitted memory law.

## 25. What the next discovery campaign should test

The completed run supports a working sequential implementation, but does not close the physical hypothesis question. The next campaign should use the evidence to make the discrimination problem harder and more informative, while retaining hypothesis identification as the objective.

### 1. Separate relative stopping from absolute adequacy

A saturated model posterior should trigger a declared transition: evaluate adequacy, stop relative model discrimination if the bank is adequate, or test/model missing structure if it is not. Continuing 77 nominal information rounds through a coverage fallback obscures that transition. The coverage stage can be useful, but should have its own stated scientific purpose and stopping rule.

### 2. Challenge the winning structure and revise the bank

Prioritize the high-current/voltage-tail underprediction, low-voltage deposition, and possible current-sign asymmetry. Candidate revisions could include an explicit background deposition term, a small C008-plus-threshold contribution, or a competing history-dependent interaction. Predeclare each mathematical functional, calibration flexibility, and prior before the next run so increased model flexibility is evaluated fairly.

### 3. Deliberately cover untested positive-gate regimes

Only one training observation crossed the charge gate. Design feasible waveforms and readout times that cover both sides of the gate and separate memory from instantaneous dose, rather than relying on latent novelty to reach those regimes incidentally. If balanced challenger exploration is desired, use a declared acquisition design distribution or allocation rule while retaining the scientific posterior unchanged.

### 4. Validate the prospective model used to choose experiments

C008 feature intervals covered only 2/16 reserved outcomes. Compare the learned surrogate with a simpler baseline, calibrate predictive intervals on a separate calibration set, and test performance by regime. The revised acquisition should remain robust to uncertainty about the response forecast rather than treat an undercovered forecast as precise knowledge.

### 5. Measure discovery efficiency with controls

Run the revised information policy, the existing coverage policy, and a stratified or random baseline at matched physical-evaluation budgets and across several search seeds. Track time to a prespecified adequate conclusion, predictive log score, error on a newly reserved test set, hypothesis-functional coverage, and exclusion rate. Multiple search seeds quantify search variability; they do not create independent battery-cell replicates.

The present reserved set has now been inspected and can inform development. A new untouched set is needed for the final assessment of a strategy redesigned from these findings. These are proposed next experiments, not results already established by this run.

## 26. Audit trail, reproducibility, and limits

### Reconstructed evidence and physical consistency

All 82 saved posterior states matched the reconstructed log evidences exactly. Presimulation log evidences and reserved predictive means also matched; the largest reconstructed probability difference was 1.11 × 10⁻¹⁶. The saved 2,048-draw seed reproduced the primary interval coverage. All 94 eligible physical-program and observed-prefix identities were unique.

All 121 journal-referenced traces exactly reproduced recorded final SOC, gross deposition, and elapsed time. Across eligible probes, maximum recorded segment-boundary jumps were 1.11 × 10⁻¹⁶ in SOC, 5.33 × 10⁻¹⁵ mAh in active metallic lithium, and 8.67 × 10⁻¹⁹ mAh in dead lithium. The maximum signed-inventory balance residual was 0.0106836 mAh. This supports state continuity, while preserving the distinction between numerical quadrature diagnostics and exact conservation.

The raw journal includes 35 tiny negative realized KL values, with minimum −3.76 × 10⁻¹⁶, caused by floating-point normalization near a unit posterior. The audit retained these raw values and separately calculated a stable, nonnegative version. Four unreferenced trace files for R032, R035, R066, and R078 were omitted without inventing an explanation of their origin.

### Reproducibility deliverables

The companion package contains the audited frozen data, source modules, source manifests, analysis scripts, machine-readable results, and figures. The 80-row step_decisions.csv records readout, selected score, reason, validity estimate, operators, and observed outcome. The inference tables preserve each evidence update and reserved prediction. The physical tables preserve all outcomes, exact waveform genes, and both learning-only and all-stage Pareto memberships.

The package omits the undownloaded large proposal population and unreferenced trace files. It reproduces the analyses in this report from archived results and does not run new electrochemical simulations. The report directory also provides an accessible Markdown copy, figure files, and the complete Word document.

### Scientific conclusion

C008 is the clear relative winner in the executed positive-slope, log-response comparison. Most of that preference was established in the fixed initial batch. The subsequent campaign broadened observed waveform and charging trade-offs, but supplied only three information-ranked selections, did not improve reserved-set prediction, and did not produce an adequate member of the current bank. The strongest next step is a revised, explicitly discriminating campaign that tests the observed failure regimes and evaluates discovery efficiency against matched controls.

## Source notes

[^1]: PyBaMM project, Final run manifest (December 25, 2026), commit 1aa4b7a10223. [Final run manifest](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/manifest.json)

[^2]: PyBaMM project, Final study summary (December 25, 2026), commit 1aa4b7a10223. [Final study summary](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/summary.json)

[^3]: PyBaMM project, Held-out predictive-adequacy assessment (December 25, 2026), commit 1aa4b7a10223. [Held-out predictive-adequacy assessment](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/adequacy.json)

[^4]: PyBaMM project, Prespecified FULL configuration (December 25, 2026), commit 1aa4b7a10223. [Prespecified FULL configuration](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/config.json)

[^5]: PyBaMM project, Final run manifest (December 25, 2026), commit 1aa4b7a10223. [Final run manifest](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/manifest.json)

[^6]: PyBaMM project, Source migration receipt (December 25, 2026), commit 1aa4b7a10223. [Source migration receipt](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_migration_receipt.json)

[^7]: PyBaMM project, Enabled physical mechanisms (December 25, 2026), commit 1aa4b7a10223. [Enabled physical mechanisms](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/mechanisms.json)

[^8]: PyBaMM project, Recorded execution environment (December 25, 2026), commit 1aa4b7a10223. [Recorded execution environment](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/environment.json)

[^9]: PyBaMM project, Prespecified FULL configuration (December 25, 2026), commit 1aa4b7a10223. [Prespecified FULL configuration](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/config.json)

[^10]: PyBaMM project, State-continuous physical evaluator (December 25, 2026), commit 1aa4b7a10223. [State-continuous physical evaluator](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_physics.py)

[^11]: PyBaMM project, Physical reference calibration (December 25, 2026), commit 1aa4b7a10223. [Physical reference calibration](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/calibration.json)

[^12]: PyBaMM project, Electrical waveform feature definitions (December 25, 2026), commit 1aa4b7a10223. [Electrical waveform feature definitions](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_features.py)

[^13]: PyBaMM project, Electrical waveform feature definitions (December 25, 2026), commit 1aa4b7a10223. [Electrical waveform feature definitions](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_features.py)

[^14]: PyBaMM project, Positive-slope Bayesian hypothesis inference (December 25, 2026), commit 1aa4b7a10223. [Positive-slope Bayesian hypothesis inference](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_hypotheses.py)

[^15]: PyBaMM project, Prespecified FULL configuration (December 25, 2026), commit 1aa4b7a10223. [Prespecified FULL configuration](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/config.json)

[^16]: PyBaMM project, Waveform algebra and genetic operators (December 25, 2026), commit 1aa4b7a10223. [Waveform algebra and genetic operators](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_grammar.py)

[^17]: PyBaMM project, Action identities and observation prefixes (December 25, 2026), commit 1aa4b7a10223. [Action identities and observation prefixes](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_actions.py)

[^18]: PyBaMM project, Joint DKL surrogate and evolutionary acquisition (December 25, 2026), commit 1aa4b7a10223. [Joint DKL surrogate and evolutionary acquisition](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_search.py)

[^19]: Andrew Gordon Wilson, Zhiting Hu, Ruslan Salakhutdinov, and Eric P. Xing, “Deep Kernel Learning,” Proceedings of the 19th International Conference on Artificial Intelligence and Statistics, PMLR 51 (2016): 370–378. [Deep Kernel Learning](https://proceedings.mlr.press/v51/wilson16.html)

[^20]: PyBaMM project, Joint DKL surrogate and evolutionary acquisition (December 25, 2026), commit 1aa4b7a10223. [Joint DKL surrogate and evolutionary acquisition](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/source_code/ah_search.py)

[^21]: PyBaMM project, Prospective experiment plans and selection scores (December 25, 2026), commit 1aa4b7a10223. [Prospective experiment plans and selection scores](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/planned_experiments.jsonl)

[^22]: PyBaMM project, Archived posterior history (December 25, 2026), commit 1aa4b7a10223. [Archived posterior history](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/posterior_history.jsonl)

[^23]: PyBaMM project, Archived posterior history (December 25, 2026), commit 1aa4b7a10223. [Archived posterior history](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/posterior_history.jsonl)

[^24]: PyBaMM project, Final physical evaluation journal (December 25, 2026), commit 1aa4b7a10223. [Final physical evaluation journal](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/evaluations.jsonl)

[^25]: PyBaMM project, Prospective experiment plans and selection scores (December 25, 2026), commit 1aa4b7a10223. [Prospective experiment plans and selection scores](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/planned_experiments.jsonl)

[^26]: PyBaMM project, Prospective experiment plans and selection scores (December 25, 2026), commit 1aa4b7a10223. [Prospective experiment plans and selection scores](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/planned_experiments.jsonl)

[^27]: PyBaMM project, Held-out predictive-adequacy assessment (December 25, 2026), commit 1aa4b7a10223. [Held-out predictive-adequacy assessment](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/adequacy.json)

[^28]: PyBaMM project, Final study summary (December 25, 2026), commit 1aa4b7a10223. [Final study summary](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/summary.json)

[^29]: PyBaMM project, Prespecified FULL configuration (December 25, 2026), commit 1aa4b7a10223. [Prespecified FULL configuration](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/config.json)

[^30]: PyBaMM project, Held-out predictive-adequacy assessment (December 25, 2026), commit 1aa4b7a10223. [Held-out predictive-adequacy assessment](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/adequacy.json)

[^31]: PyBaMM project, Archived posterior history (December 25, 2026), commit 1aa4b7a10223. [Archived posterior history](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/posterior_history.jsonl)

[^32]: PyBaMM project, Held-out predictive-adequacy assessment (December 25, 2026), commit 1aa4b7a10223. [Held-out predictive-adequacy assessment](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/adequacy.json)

[^33]: PyBaMM project, Held-out predictive-adequacy assessment (December 25, 2026), commit 1aa4b7a10223. [Held-out predictive-adequacy assessment](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/adequacy.json)

[^34]: PyBaMM project, Prospective DKL response metrics (December 25, 2026), commit 1aa4b7a10223. [Prospective DKL response metrics](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/dkl_response_metrics.csv)

[^35]: PyBaMM project, Held-out validity forecasts (December 25, 2026), commit 1aa4b7a10223. [Held-out validity forecasts](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/validity_metrics.json)

[^36]: PyBaMM project, Final physical evaluation journal (December 25, 2026), commit 1aa4b7a10223. [Final physical evaluation journal](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/evaluations.jsonl)

[^37]: PyBaMM project, Final physical evaluation journal (December 25, 2026), commit 1aa4b7a10223. [Final physical evaluation journal](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/evaluations.jsonl)

[^38]: PyBaMM project, Final physical evaluation journal (December 25, 2026), commit 1aa4b7a10223. [Final physical evaluation journal](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/evaluations.jsonl)

[^39]: PyBaMM project, Final physical evaluation journal (December 25, 2026), commit 1aa4b7a10223. [Final physical evaluation journal](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/evaluations.jsonl)

[^40]: PyBaMM project, Frozen manuscript-equation validation (December 25, 2026), commit 1aa4b7a10223. [Frozen manuscript-equation validation](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/frozen_equation_metrics.csv)

[^41]: PyBaMM project, Instantaneous-versus-memory ablation (December 25, 2026), commit 1aa4b7a10223. [Instantaneous-versus-memory ablation](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/1aa4b7a102237d5d121dd067207307e2dbc7c5aa/4%20Hypothesis%20Based%20Discovery/results_v2/20261224T211646Z_active_v2_full_42fbff/memory_ablation.json)
