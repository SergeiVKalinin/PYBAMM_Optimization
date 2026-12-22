# 1 VAE Exploration

## Active voltage-waveform study

**[VAE_Voltage_Grammar_Landscapes_v1.ipynb](VAE_Voltage_Grammar_Landscapes_v1.ipynb)** compares three broad voltage-waveform grammars with nine named families, learns separate 2D and 10D joint waveform–duration variational autoencoders, and evaluates generated protocols with a thermal PyBaMM model. The main figure has three grammar columns and two response rows: **time to a common charge target** and **accumulated positive net lithium plating at that target**.

[Open the active notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/1%20VAE%20Exploration/VAE_Voltage_Grammar_Landscapes_v1.ipynb)

The notebook is self-contained. Run all cells in order with `MODE = "light"` to check the complete workflow; change to `MODE = "full"` for the research budget. A future execution creates `results/<run_id>/` and saves outputs incrementally. This broader-library revision is unexecuted and generates a new run fingerprint. The earlier voltage/thermal/joint notebooks remain archived under `Exploratiory/` below.

### Dependency setup and the JAX import error

Use Python 3.10–3.13 with the notebook's pinned physical stack: PyBaMM 25.12.2, pybammsolvers 0.3.3, and CasADi 3.6.7. PyBaMM 25.12.2 can try to import JAX whenever it is installed, even though this notebook uses IDAKLU for battery simulations and Torch for VAE training. An incompatible preinstalled JAX can therefore raise `AttributeError: module 'jax.lib' has no attribute 'xla_bridge'`. The exact failure is documented in [PyBaMM issue #5381](https://github.com/pybamm-team/PyBaMM/issues/5381).

The first code cell now checks installed distribution versions **before importing PyBaMM or JAX**. If JAX or JAXLIB is already present, it selects the matching pair `jax==0.6.2` and `jaxlib==0.6.2`; a clean environment without either package does not need them. This pair is within [PyBaMM 25.12.2's declared JAX range](https://github.com/pybamm-team/PyBaMM/blob/v25.12.2/pyproject.toml), and [JAX 0.6.2 still exposes the API used by that PyBaMM release](https://github.com/jax-ml/jax/blob/jax-v0.6.2/jax/lib/xla_bridge.py). Optional JAX backend initialization defaults to CPU; Torch device selection is independent.

To repair a notebook session that has already shown this error, run this in a code cell:

```python
%pip install "jax==0.6.2" "jaxlib==0.6.2"
```

Then **restart the Colab session or Jupyter kernel** to remove the old modules from memory, and run the updated notebook from its first cell. The updated setup cell also installs needed versions and explicitly stops for a restart if it replaced an already loaded package. Repeating that cell without restarting does not bypass the stop. Package versions, including optional JAX/JAXLIB, are saved in the run manifest. This compatibility change has been checked against package metadata and source; the notebook has not been rerun after the change.

## Scientific question and fixed physical experiment

The experiment asks how the **initial waveform representation** changes the accessible charging-time/plating trade-off and the usefulness of a low-dimensional latent space. It compares global/stage trajectories, oscillatory programs, and localized/multiscale programs. All commands are open-loop voltage schedules. The cell model, initial state, ambient temperature, voltage bounds, charge endpoint, and completion rule are shared across grammars and dimensions within a run.

The model responds to the voltage command through current, internal concentrations, plating, and temperature. Current is not an additional controllable waveform. Reduced-voltage intervals can cause discharge; a voltage hold is not an open-circuit rest. No temperature waveform or feedback controller is optimized.

### Physical settings

| Quantity | Default | Meaning |
|---|---|---|
| Parameter set | `OKane2022` | PyBaMM cell/kinetic/thermal parameterization |
| Electrochemical model | LIGHT: SPMe; FULL: DFN | Light is a faster workflow check; full resolves electrode variation with DFN |
| Lithium-plating model | Partially reversible | Tracks reversible plated lithium and conversion to dead lithium |
| Thermal model | Lumped | Cell temperature evolves through the model's heat generation and heat transfer |
| Ambient and initial temperature | 298.15 K, 25 °C | Ambient stays fixed; cell temperature is not held constant |
| Initial nominal SOC | 20% | Fresh, identical initial model state for every candidate |
| Operational full-charge target | 99% nominal SOC proxy | First attainment of a common stored-charge threshold |
| Learned voltage interval | 3.4–4.2 V | Shared waveform-generation domain; not a post-simulation exclusion rule |
| Learned command duration | Joint mode: 30–360 min; fixed ablation: 180 min | 361 normalized-time knots, scaled by each decoded duration and applied by piecewise-linear interpolation |
| Common finishing stage | 3-min ramp to 4.2 V, then 4.2 V hold | Applied only if the target has not yet been attained |
| Maximum experiment time | 360 min | A computational observation cap, not an imputed charging time |
| Peak absolute current | Recorded in A | Diagnostic only; no current threshold excludes a completed protocol |
| Peak cell temperature | Recorded in K | Diagnostic only; no temperature threshold excludes a completed protocol |
| Returned voltage and tracking error | Recorded in V | Diagnostic only; no returned-voltage threshold excludes a completed protocol |

These numerical defaults define an exploration experiment, not a validated protocol for a particular commercial cell. The thermal model and plating options follow PyBaMM's [thermal-model documentation](https://docs.pybamm.org/en/v25.12.1/source/examples/notebooks/models/thermal-models.html) and [lithium-plating example](https://docs.pybamm.org/en/v25.12.1/source/examples/notebooks/models/lithium-plating.html). The implementation pins the tested physical solver stack to PyBaMM 25.12.2, pybammsolvers 0.3.3, and CasADi 3.6.7.

### What “time to full charge” means here

An exact 100% endpoint can depend on the SOC definition, taper criterion, and asymptotic approach to equilibrium. This study therefore declares a **configurable practical endpoint**, defaulting to 99% of the parameter set's nominal stored-charge range. It does not label a fixed-duration final SOC as charging time.

Let `c_n,0%` and `c_n,100%` be the negative-electrode concentrations obtained from PyBaMM's initial-state calibration at the parameter set's nominal voltage limits. The reported SOC proxy is

\[
\widehat{\mathrm{SOC}}(t)=
\frac{\overline{c}_n(t)-c_{n,0\%}}
{c_{n,100\%}-c_{n,0\%}}.
\]

The target concentration is independently obtained from the same initial-state calibration at `soc_target`. The terminal event is the first time the **volume-averaged negative-electrode concentration** reaches that threshold. The nominal calibration is performed before the runtime upper-voltage event margin is relaxed from 4.2 to 4.21 V; that solver margin does not redefine 100% SOC.

This measure is preferable to equating total supplied ampere-hours with stored charge when some current can go into side reactions. It remains a model-defined anode-inventory proxy. It is not a measured recoverable discharge capacity or a certification of both-electrode equilibrium. A separate final voltage/current taper qualification flag is recorded for inspection; it does not replace the charge event.

The waveform and finishing stage form **one continuous voltage-controlled simulation**. The cell's electrochemical, thermal, and plating states are not restarted at the candidate's program endpoint. If the target is attained during the learned waveform, the experiment ends immediately. Otherwise the common finisher continues if time remains before the shared cap, and its elapsed time and plating both count. Prefix and finisher time/damage contributions are recorded separately; observed partial contributions are distinguished from completed-target quantities. The scientific comparison is therefore between **learned waveform + shared completion policy** protocols. Setting `finish_policy="none"` instead tests completion within the waveform itself and changes the experiment; use a separate run.

### Completion and unresolved outcomes

| Outcome | Target time and target plating | Retained information |
|---|---|---|
| Target reached with a numerically successful solution and finite objectives | Finite; shown in response maps and time–plating trade-offs | Full scalar metrics and selected traces, including current, temperature, and voltage diagnostics |
| Time cap or waveform end reached before target | `NaN` / unresolved | Observed stop time, charge progress, partial plating, peaks |
| Physical model event stops before target | `NaN` / unresolved | Event reason and partial metrics when available |
| Numerical or metric failure | `NaN` / unresolved | Error/termination information and partial observations when available |

Every attempted candidate stays in the denominator. The time cap is never substituted for a completed charge time. Partial plating observed before an incomplete stop is never substituted for plating at full charge. Numerical failures and physically incomplete charging use separate statuses. Incomplete outcomes are not all statistically interchangeable: timeouts, physical stops, and numerical failures are reported separately.

There are **no post-hoc current, temperature, or voltage admissibility limits**. All numerically successful target-completed protocols with finite objectives enter the maps and trade-offs. Peak current, cell temperature, returned-voltage range, and command-tracking error remain available for interpretation without masking points. The model's intrinsic termination events and solver/metric failures remain distinct unresolved outcomes. The waveform-generation interval and maximum observation time continue to define the experiment.

### What the damage axis measures

The main damage proxy is accumulated **positive net plating charge** up to the charge endpoint:

\[
D_+(t_*)=\frac{A_{\mathrm{eff}}}{3.6}
\int_0^{t_*}\int_0^{L_n}
\max[-j_{\mathrm{pl,vol}}(x,t),0]\,dx\,dt
\quad [\mathrm{mAh}].
\]

Here PyBaMM's local volumetric net plating-current density has units A m⁻³; its negative sign corresponds to net deposition. The positive part is taken **locally before spatial integration**, so simultaneous deposition and stripping in different locations do not cancel. Later stripping does not subtract earlier net deposition from this proxy. Because the model exposes a net reaction, this is not the gross forward reaction rate.

The evaluator also saves peak plated inventory, final dead-lithium increase, plated-inventory exposure in mAh·min, final reversible inventory, and a signed plating/inventory balance residual. These help diagnose trajectories that share a cumulative value. The proxy does not include every degradation mechanism and is not equivalent to total capacity fade or cycle life. Damage accumulation is integrated on the requested output grid; representative convergence checks must refine output spacing as well as the spatial mesh and solver tolerances.

## How the initial waveforms are selected

The initial library is generated analytically **before any battery simulation**. Charging time, plating, target completion, current, and temperature do not select training examples. The revised prior contains nine named families, organized into three grammars, plus explicit within-grammar compositions and common references.

| Grammar key | Named families | Main genes |
|---|---|---|
| `stages` — global and stage programs | A1 nonlinear ramps; A2 multistage commands; A3 polynomial/spline envelopes | Curvature, transition timing, dwell fractions, level ordering, coefficients |
| `spectral` — oscillatory programs | B1 modulated oscillations; B2 chirps/beats; B3 finite-edge pulse trains | Amplitude envelopes, frequencies, phase, duty, rise/fall fractions |
| `events` — localized and multiscale programs | C1 localized events; C2 packets; C3 multiscale components | Event centers, widths, signs, relative amplitudes, packet carriers, scale allocation |

The full implementation and replayable genomes specify the exact branches and ranges. The vocabulary follows the virtual-process approach in [Valleti et al., Digital Discovery (2022)](https://doi.org/10.1039/D2DD00065B) and includes the modulated trajectories discussed in [Valleti et al., Machine Learning: Science and Technology (2024)](https://doi.org/10.1088/2632-2153/ad1a4f). These are voltage-command priors for a new experiment; their parameters are not imported as battery-optimal settings from the ferroelectric studies.

### Library counts

Each grammar uses exact retained-example quotas:

| Component within one grammar | Share | LIGHT | FULL |
|---|---:|---:|---:|
| First named family | 25% | 600 | 5,000 |
| Second named family | 25% | 600 | 5,000 |
| Third named family | 25% | 600 | 5,000 |
| Within-grammar compositions | 20% | 480 | 4,000 |
| Common constant/ramp references | 5% | 120 | 1,000 |
| **Retained examples per grammar** | **100%** | **2,400** | **20,000** |
| **Retained examples across three grammars** | | **7,200** | **60,000** |

Approximately 80% train the VAE, 10% select the checkpoint, and 10% are held out for final diagnostics: 1,920/240/240 per grammar in LIGHT and 16,000/2,000/2,000 in FULL when identity grouping permits exact sizes. The 2D and 10D models receive exactly the same library and split. Sample sizes count retained programs; a larger number of proposals may be drawn to satisfy bounds, avoid duplicates, or seek a descriptor stratum. Generator reports preserve those acceptance statistics.

### Factors of variation

Nine is the number of named families, not the number of continuous factors. A particular waveform has a factor count conditional on its discrete construction choices. The notebook displays and saves `grammar_factor_catalog.csv`; each genome and descriptor row records its own `factor_count`, `factor_count_without_duration`, nominal gene count, and discrete choices.

| Family / composition | Continuous factors, including duration | Formula |
|---|---:|---|
| A1_nonlinear_ramp | 6–7 | `5+T (exponential/power); 6+T (sigmoid)` |
| A2_multistage | 5–17 | `2K+T; K=2..8` |
| A3_polynomial_spline | 4–12 | `p+1+T (degree p=2..10); M+T (M=4..10 spline controls)` |
| B1_modulated_oscillation | 6–22 | `3K+2+b+T; K=1..6, b=0 or1` |
| B2_chirp_beats | 6–9 | `5+b+T (chirp); 7+b+T (beats), b=0 or1` |
| B3_pulse_train | 7–8 | `6+T (triangular); 7+T (plateau)` |
| C1_localized_events | 6–35 | `3K+2+aK+T; K=1..8, a=0 or1` |
| C2_packets | 8–27 | `5K+2+P+T; K=1..4, P=0..K` |
| C3_multiscale | 9–39 | `3K+2+T; K=2..12` |
| stages_composition | 7–27 | `d_shape,1+d_shape,2+3+T` |
| spectral_composition | 10–29 | `d_shape,1+d_shape,2+3+T` |
| events_composition | 12–72 | `d_shape,1+d_shape,2+3+T` |

Here `T` in the formulas means one variable-duration factor (or zero for the fixed-duration ablation), not the numerical duration in seconds. Reference constants have two factors including duration; reference linear ramps have three.

Counts include the two physical placement variables (mean voltage and dynamic RMS) for nonconstant shapes and one duration variable when `VARIABLE_DURATION=True`. Normalization can eliminate an arbitrary raw-shape offset and scale; those are not counted again as independent waveform factors. Fractions constrained to sum to one contribute one fewer degree of freedom than their array length. Fixed canonical anchors are not free genes. Family, component count, stage ordering, event kind, and composition identity remain discrete choices.

A constant-baseline chirp has six continuous parameters if baseline, amplitude, initial frequency, final frequency, phase, and duration vary. Adding an amplitude-envelope coefficient or baseline slope adds one. Mixtures and compositions can have substantially more parameters. The catalog reports generic continuous upper bounds for the implemented parameterizations; special parameter combinations, symmetries, or finite sampling can reduce the actual independent variation. These counts are not estimates of intrinsic manifold dimension.

### Realized variation and coverage

All waveforms use normalized time `u=t/T`. Their duration is stored separately and sampled over 30–360 minutes in the default joint experiment. The physical voltage interval remains 3.4–4.2 V. The generator targets realized mean and temporal RMS variation, with explicit records of requested and achieved coverage. It preserves asymmetric shapes; it does not impose symmetric excursions or clip peaks to fit the voltage interval.

Mean and RMS are coupled. For a bounded voltage command,

\[
\sigma_V^2\leq (\bar V-V_{\min})(V_{\max}-\bar V).
\]

Individual families can have a smaller feasible region. Conditional resampling and recorded fallback behavior handle unavailable requested cells; no claim of identical uniform measures across grammars is made. Coverage tables show achieved mean/RMS occupancy, factor counts, duration ranges, and family counts. The gallery selects dynamic examples by realized RMS within each named family, while compositions and references have a separate figure.

Minimum feature widths and pulse edges depend on normalized-knot resolution. The 361-knot command uses piecewise-linear interpolation; pulse duty, frequency, and edge duration are sampled jointly. Resolution rules define the representation and do not restore current or temperature screening limits.

Shape identities use canonical 0.1 mV bins; exact shape identities stay in the same data split even if duration changes. Program identities also include duration. Canonical deduplication is not a guarantee that no near neighbors exist. Genomes can be replayed, and all split assignments and descriptors are saved.

## Representation and physical comparisons

Each grammar has separate 2D and 10D VAEs using the same examples and splits. With `VARIABLE_DURATION=True`, the input consists of normalized physical voltage samples and normalized log-duration. Separate voltage and duration decoder heads use the **same latent vector**. Thus 2D and 10D describe total continuous latent dimensionality, not a shape code with an uncounted external time parameter. Set `VARIABLE_DURATION=False` for a fixed-duration 180-minute ablation; it receives its own manifest fingerprint.

The declared loss contains waveform MSE, centered-shape relative error, finite-difference reconstruction error, normalized log-duration error, and the summed KL divergence. Default weights are 1.0, 0.15, 0.05, 0.1, and final `beta=0.001`, respectively. The shape and finite-difference denominators use 20 mV and 5 mV floors. The difference term compares output edges with the original edges; it is not a penalty demanding that every waveform be smooth. Both latent dimensions share these weights, the optimizer, hidden widths, warmup, and early-stopping rule within a mode.

Saved diagnostics separate mean-voltage accuracy from centered temporal shape, RMS-amplitude retention, derivative error, spectral distortion, significant extrema, and duration error. They are reported per waveform and family. RMS-ratio metrics are undefined for near-flat signals and are accompanied by counts. Latent covariance eigenvalues, participation ratio, and entropy rank complement active-unit counts; several correlated coordinates need not represent independent factors. Held-out galleries show the same original input beside its 2D and 10D reconstructions at a predeclared seed.

Checkpoint selection uses the deterministic validation reconstruction objective plus final-weight KL. Test performance is never used for selection. Training caps do not guarantee convergence. KL is summed across dimensions, and bottleneck parameter counts differ, so a beta-sensitivity study remains relevant to interpreting the 2D/10D comparison.

Three physical analyses answer different questions:

1. **2D landscape:** the first predeclared seed defines one plane per grammar. An 8×8 or 40×40 grid spans marginal 5th–95th percentiles of training posterior means. Each decoded waveform and its decoded duration are simulated. Rectangles can include weakly supported joint regions; density contours and nearest-training distances expose this limitation. Axes are independent across grammars and seeds.
2. **Paired fidelity:** the same held-out programs are simulated as originals and posterior-mean reconstructions, including original versus reconstructed duration. Completion flips and conditional time/damage errors are saved. The light budget is deliberately small; family-wise waveform diagnostics do not require physics.
3. **Equal-budget generation:** 2D and 10D standard-normal priors and fresh direct-grammar samples receive equal attempted counts per seed. All latent coordinates vary. Duplicates, failures, and incomplete programs remain in denominators. The common reference protocols are overlaid on the trade-off plots outside those sampled budgets.

Observed fronts are budget-dependent samples, not proven global optima. The decoder need not reproduce the grammar algebra exactly. The [VAE framework](https://arxiv.org/abs/1312.6114) and [Sobol sampling documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html) provide the underlying representation and sampling methods.

## Light and full execution

| Setting | LIGHT | FULL |
|---|---:|---:|
| Library size per grammar | 2,400 | 20,000 |
| Total across three grammars | 7,200 | 60,000 |
| Grid per grammar | 8×8 | 40×40 |
| Training seeds | 42 | 42, 43, 44 |
| Max epochs / early-stop patience | 80 / 15 | 300 / 35 |
| KL warmup epochs | 20 | 60 |
| Hidden widths | 128, 64 | 256, 128, 64 |
| Benchmark attempts per grammar/model/seed | 8 | 512 |
| Paired held-out originals per grammar | 2 | 64 |
| Total physical attempts, including references | 286 | 19,972 |
| Physical model | SPMe | DFN |
| Mesh `x_n,x_s,x_p,r_n,r_p` | 8,6,8,8,8 | 20,20,20,20,20 |
| Solver relative / absolute tolerance | 10⁻⁵ / 10⁻⁷ | 10⁻⁶ / 10⁻⁸ |
| Output spacing for diagnostics | 10 s | 5 s |

Generating the larger analytical libraries does not add PyBaMM evaluations. LIGHT still runs the whole workflow and should be regarded as a development run, not an execution guaranteed to finish in seconds. FULL is a substantial simulation batch. Models checkpoint by epoch; physical evaluations cache their applied time/voltage command and planned duration. Changed code, physics, software, seeds, training, or duration settings create a new fingerprint. An incompatible explicitly reused run label is rejected.

Full mode is not an automatic certification of publication readiness. Inspect training convergence and numerical convergence, endpoint sensitivity, finishing-policy dependence, KL dependence, and seed repeatability. SPMe and DFN are different physical approximations; compare latent dimensions within a mode.

## Revision status

This revision adds the nine-family prior, exact family quotas, realized-variation coverage, factor accounting, joint waveform/duration representation, duration-aware evaluation and caches, prefix/finisher attribution, and per-family reconstruction diagnostics. It retains the JAX compatibility setup and the previous removal of current, temperature, and returned-voltage exclusion filters.

**The notebook has not been executed. No VAE training or battery simulations were run for this update.** Validation covers notebook syntax and structure, bounded analytical generator/representation functions, serialization, synthetic duration/cache behavior, and plotting contracts. These checks do not establish charging performance or training convergence. The next manual execution creates fresh outputs.


## Outputs and saving to GitHub

Each run writes the following beneath `results/<run_id>/`:

- `manifest.json`, `run_summary.json`, and run `README.md`.
- `libraries/`: voltage and duration arrays, normalized time, split indices, replayable genomes, descriptors, factor catalog, generator manifests and coverage statistics.
- `models/`: model/optimizer checkpoints, model metadata, metrics, histories, latent/reconstruction arrays, per-waveform and per-family shape/duration fidelity.
- `tables/`: calibration, all reference/grid/paired/benchmark attempts, and evaluated commands.
- `figures/`: PNG and PDF versions of coverage, VAE diagnostics, the main landscape, three waveform atlases, paired comparisons, and budget-matched fronts; supporting summary CSVs.
- `grids/`: decoded commands and durations, normalized time, latent coordinates, grid axes, and support distances.
- `traces/`: selected reference and paired physical trajectories.
- `simulations/`: atomic per-waveform cache for local resume.

The sibling ZIP includes the complete study output except the redundant per-simulation cache. In Colab, mount Drive and set `OUTPUT_BASE` to durable storage if the run must survive runtime deletion; ordinary `/content` files do not.

Set `PUBLISH_TO_GITHUB=True` to use the final publication cell. Supply `GITHUB_TOKEN` in the environment, as a Colab secret, or through the hidden prompt. The token must grant **Contents: read and write** on the selected repository; the ChatGPT connector does not provide credentials to a notebook kernel. See [GitHub's token documentation](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).

The default export saves configuration, replayable library genomes, descriptors, factor counts, coverage metadata, physical tables, evaluated grid/benchmark commands and durations, all figures, model weights, and training histories. Set `GITHUB_INCLUDE_TRAINING_ARRAYS=True` to add bulk library and model reconstruction/latent arrays. Set `GITHUB_INCLUDE_TRACES=True` to add physical traces. The full local ZIP keeps both irrespective of the export choice. Individual files above 90 MiB are rejected. The publisher uses the existing repository tree, adds only the chosen run directory, verifies any existing run fingerprint, and updates the branch without force. Concurrent changes are rejected; inspect and rerun publication. A protected branch may require choosing an existing writable branch. The operation follows the [Git Trees](https://docs.github.com/en/rest/git/trees?apiVersion=2022-11-28) and [Git References](https://docs.github.com/en/rest/git/refs?apiVersion=2022-11-28) APIs.

### Colab: save this run to GitHub

1. Open the updated notebook using the Colab link at the top of this README. An older already-open copy does not refresh itself.
2. Create a **fine-grained personal access token** owned by `SergeiVKalinin`, restricted to `PYBAMM_Optimization`, with repository permission **Contents: read and write**. The default metadata access is sufficient for the other reads. See [GitHub token settings](https://github.com/settings/personal-access-tokens) and the official token documentation linked above.
3. In Colab's **Secrets** panel (key icon), add a secret named exactly `GITHUB_TOKEN`, paste the token as its value, and enable **Notebook access**. The publisher reads it automatically. Do not put the token in a code cell or saved output.
4. In the configuration cell, use:

```python
MODE = "light"                       # switch to "full" for 20,000 examples/grammar
VARIABLE_DURATION = True
PUBLISH_TO_GITHUB = True
GITHUB_REPOSITORY = "SergeiVKalinin/PYBAMM_Optimization"
GITHUB_BRANCH = "main"
GITHUB_RESULTS_PREFIX = "1 VAE Exploration/results"
GITHUB_INCLUDE_TRAINING_ARRAYS = False  # True also uploads bulk numeric arrays
GITHUB_INCLUDE_TRACES = False           # True also uploads physical trajectories
```

5. Run through the final publication cell. The remote folder is `1 VAE Exploration/results/<run_id>/`; the notebook prints the exact destination and commit receipt. The default run ID is configuration-based, such as `light_<fingerprint>` or `full_<fingerprint>`. No results folder is created on GitHub merely by opening the notebook.

Local checkpoints are saved during the run. **GitHub publication happens at the final cell**, after finalization. If publication fails but the Colab runtime is still alive, fix the credential/configuration and rerun only that final cell; there is no need to train or simulate again. A separate upload preview in the preceding cell shows the file inventory without accessing the token.

For durable recovery across Colab runtime deletion, mount Drive before configuration and set `OUTPUT_BASE` to a folder on it:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Then set `OUTPUT_BASE = "/content/drive/MyDrive/PYBAMM_VAE/results"` in the configuration cell. This changes local checkpoint storage; the GitHub destination remains the configured prefix. The ChatGPT GitHub connector credentials do not automatically transfer into Colab.

## Existing starting points

The earlier notebooks are preserved in `Exploratiory/` and include thermal/joint control beyond the scope of the active voltage-only study:

- [VAE_Voltage_Thermal_Joint_Landscapes_v2_40x40.ipynb](Exploratiory/VAE_Voltage_Thermal_Joint_Landscapes_v2_40x40.ipynb)
- [VAE_Voltage_Thermal_Joint_Landscapes_v1.ipynb](Exploratiory/VAE_Voltage_Thermal_Joint_Landscapes_v1.ipynb)

[Return to the project overview](../README.md)
