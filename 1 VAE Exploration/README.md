# 1 VAE Exploration

## Active voltage-waveform study

**[VAE_Voltage_Grammar_Landscapes_v1.ipynb](VAE_Voltage_Grammar_Landscapes_v1.ipynb)** compares three initial voltage-waveform grammars, learns separate 2D and 10D variational autoencoders, and evaluates generated protocols with a thermal PyBaMM model. The main figure has three grammar columns and two response rows: **time to a common charge target** and **accumulated positive net lithium plating at that target**.

[Open the active notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/1%20VAE%20Exploration/VAE_Voltage_Grammar_Landscapes_v1.ipynb)

The notebook is self-contained. Run all cells in order with `MODE = "light"` to check the complete workflow; change to `MODE = "full"` for the research budget. A future execution creates `results/<run_id>/` and saves outputs incrementally. The previous results folder has been deleted, and this revised notebook has not been rerun. The earlier voltage/thermal/joint notebooks remain archived under `Exploratiory/` below.

### Dependency setup and the JAX import error

Use Python 3.10–3.13 with the notebook's pinned physical stack: PyBaMM 25.12.2, pybammsolvers 0.3.3, and CasADi 3.6.7. PyBaMM 25.12.2 can try to import JAX whenever it is installed, even though this notebook uses IDAKLU for battery simulations and Torch for VAE training. An incompatible preinstalled JAX can therefore raise `AttributeError: module 'jax.lib' has no attribute 'xla_bridge'`. The exact failure is documented in [PyBaMM issue #5381](https://github.com/pybamm-team/PyBaMM/issues/5381).

The first code cell now checks installed distribution versions **before importing PyBaMM or JAX**. If JAX or JAXLIB is already present, it selects the matching pair `jax==0.6.2` and `jaxlib==0.6.2`; a clean environment without either package does not need them. This pair is within [PyBaMM 25.12.2's declared JAX range](https://github.com/pybamm-team/PyBaMM/blob/v25.12.2/pyproject.toml), and [JAX 0.6.2 still exposes the API used by that PyBaMM release](https://github.com/jax-ml/jax/blob/jax-v0.6.2/jax/lib/xla_bridge.py). Optional JAX backend initialization defaults to CPU; Torch device selection is independent.

To repair a notebook session that has already shown this error, run this in a code cell:

```python
%pip install "jax==0.6.2" "jaxlib==0.6.2"
```

Then **restart the Colab session or Jupyter kernel** to remove the old modules from memory, and run the updated notebook from its first cell. The updated setup cell also installs needed versions and explicitly stops for a restart if it replaced an already loaded package. Repeating that cell without restarting does not bypass the stop. Package versions, including optional JAX/JAXLIB, are saved in the run manifest. This compatibility change has been checked against package metadata and source; the notebook has not been rerun after the change.

## Scientific question and fixed physical experiment

The experiment asks how the **initial waveform representation** changes the accessible charging-time/plating trade-off and the usefulness of a low-dimensional latent space. It compares sequential segments, global smooth modes, and localized events. All commands are open-loop voltage schedules. The cell model, initial state, ambient temperature, voltage bounds, charge endpoint, and completion rule are shared across grammars and dimensions within a run.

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
| Learned command duration | 180 min | 361 equally spaced knots, applied by piecewise-linear interpolation |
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

The waveform and finishing stage form **one continuous voltage-controlled simulation**. The cell's electrochemical, thermal, and plating states are not restarted at 180 minutes. If the target is attained during the learned waveform, the experiment ends immediately. Otherwise the common finisher continues, and its elapsed time and plating both count. The scientific comparison is therefore between **learned waveform + shared completion policy** protocols. Setting `finish_policy="none"` instead tests completion within the waveform itself and changes the experiment; use a separate run.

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

Training examples come from a **declared mathematical prior**, with no charge-time, plating, or response-based selection. The VAE first learns the waveform distribution in the chosen voltage domain; PyBaMM is evaluated downstream. This prevents the response map from being preconditioned on already-good charging protocols.

| Grammar | Genetic elements | Default scope |
|---|---|---|
| `stages` — sequential stages | Segment count/durations, endpoint levels, holds, ordering | 1–12 linear segments; at least 5 min per segment; rising, falling, or free ordering; 20% hold proposal probability per segment |
| `spectral` — global smooth modes | Sine/cosine coefficients, harmonic count, spectral decay, trend | 1–16 harmonics; coefficient decay powers 0, 1, or 2; trend energy fraction 0–0.8 |
| `events` — localized events | Gaussian, raised-cosine and trapezoidal motifs; position, width, sign, coefficient, overlap; trend | 1–8 events; width parameters 3–30 min; spread or free locations; positive/negative motifs; trend energy fraction 0–0.6 |

Gaussian widths denote FWHM; raised-cosine widths denote full support; trapezoid widths denote plateau length, with 3-min edges. Genomes retain these distinctions. Minimum features are also constrained by the common knot grid. The bounded waveform is formed by centering the sampled shape and analytically scaling its excursion about a sampled mean; arbitrary clipping is not used.

All three priors use twelve mean-voltage strata (approximately 3.42–4.18 V), five excursion-fraction strata, four complexity groups, and a 5% shared constant/ramp reference component. Balance is approximate when sample counts are not divisible by the number of strata. The small direct baseline samples from a pool of at least 60 examples so all mean/excursion strata are available. The priors are broad but not exhaustive, and differ in temporal geometry by design; no claim of equal uniform measure over all possible waveforms is made.

Canonical command identities use 0.1 mV bins. Duplicate proposals are replaced, and identity groups are assigned to fixed 80/10/10 training/validation/test partitions. This prevents identical binned commands crossing splits; it does not claim to exclude every near-neighbor waveform. Full genomes, identities, descriptors, seeds, and splits are saved. Coverage plots show the actual sampled priors before training.

## Representation and physical comparisons

Each grammar has separate 2D and 10D VAEs trained on the **same library and split**. Input scaling uses the fixed voltage bounds, preserving amplitude and mean voltage. The decoder's sigmoid enforces those bounds. Both latent sizes use the same hidden-layer widths within a mode, optimizer, maximum epoch count, KL warmup, and early-stopping criterion. Bottleneck parameter counts differ slightly. KL is summed across latent dimensions at a fixed coefficient (`beta=0.005`), so a later beta-sensitivity study is needed before attributing every difference solely to geometric dimension.

The saved diagnostics include deterministic training/validation reconstruction curves, held-out millivolt errors, total/per-dimension KL, posterior-mean variance, active-unit counts, reconstruction examples, and training histories. Checkpoint selection uses validation MSE plus the final KL weight, not test performance.

Three physical analyses answer different questions:

1. **2D landscape:** the first predeclared seed defines one latent plane per grammar. The 8 × 8 or 40 × 40 grid spans marginal 5th–95th percentiles of training posterior means. Each point is actually simulated. Marginal rectangles can include poorly supported joint regions; density contours and nearest-training distances expose this. Axes are independent across grammars and seeds.
2. **Paired fidelity:** mean-voltage-stratified held-out commands are simulated as originals and as posterior-mean reconstructions under both latent dimensions. Charge-target completion flips are recorded alongside conditional time/plating errors.
3. **Equal-budget generation:** 2D and 10D standard-normal priors receive the same number of fresh Sobol attempts, and fresh direct-grammar samples receive the same budget. Duplicates, incomplete cases, and failures consume attempts. Grid evaluations are not pooled into these sampled fronts. All ten coordinates vary in the 10D samples.

Observed fronts are budget-dependent samples, not proven global optima. Neither a 2D projection of the 10D latent space nor a single best point is used as a substitute for this comparison. The sampling uses powers of two to retain the balance properties described in the [SciPy Sobol documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html). The representation follows the [VAE framework of Kingma and Welling](https://arxiv.org/abs/1312.6114).

## Light and full execution

| Setting | LIGHT | FULL |
|---|---:|---:|
| Library size per grammar | 512 | 20,000 |
| Grid per grammar | 8 × 8 | 40 × 40 |
| Training seeds | 42 | 42, 43, 44 |
| Max epochs / early-stop patience | 12 / 5 | 200 / 20 |
| Hidden widths | 128, 64 | 256, 128, 64 |
| Benchmark attempts per grammar/model/seed | 8 | 512 |
| Paired held-out originals per grammar | 2 | 64 |
| Total physical attempts, including references | 286 | 19,972 |
| Physical model | SPMe | DFN |
| Mesh `x_n,x_s,x_p,r_n,r_p` | 8,6,8,8,8 | 20,20,20,20,20 |
| Solver relative / absolute tolerance | 10⁻⁵ / 10⁻⁷ | 10⁻⁶ / 10⁻⁸ |
| Output spacing for diagnostics | 10 s | 5 s |

LIGHT runs all stages but has deliberately small training and sampling budgets. Allow several minutes rather than expecting a single-cell demonstration to finish in seconds. FULL is a substantial CPU simulation batch, even when VAE training uses a GPU. Models are checkpointed by epoch and physical evaluations by exact applied waveform; an identical run can resume. Changed code, software, physics, training, or seeds create a different manifest fingerprint. An explicit run label with incompatible existing settings is rejected.

Full mode is **not an automatic certification of publication readiness**. Establish mesh/time-output/tolerance convergence, endpoint sensitivity (for example 98%, 99%, and a separately defined voltage/taper endpoint), sensitivity to the finishing policy, training convergence, KL/beta dependence, and repeatability across seeds before final claims. SPMe and DFN are different physical approximations, so light/full performance should not be compared as if only the sample budget changed.

## Revision status

The current revision removes the 15 A current threshold, 50 °C cell-temperature threshold, and returned-voltage exclusion filter. It uses charge-target completion and numerical validity to select response-map and trade-off points. The dependency cell handles incompatible preinstalled JAX packages as described above. The former results folder has been deleted. **This revision has not been executed**; checks are limited to notebook structure, static Python syntax, and dependency metadata/source inspection. The next manual execution will create a fresh results directory and manifest.

## Outputs and saving to GitHub

Each run writes the following beneath `results/<run_id>/`:

- `manifest.json`, `run_summary.json`, and run `README.md`.
- `libraries/`: voltage arrays, split indices, full genomes, descriptors.
- `models/`: model/optimizer checkpoints, model metadata, metrics, histories, latent/reconstruction arrays.
- `tables/`: calibration, all reference/grid/paired/benchmark attempts, and evaluated commands.
- `figures/`: PNG and PDF versions of coverage, VAE diagnostics, the main landscape, three waveform atlases, paired comparisons, and budget-matched fronts; supporting summary CSVs.
- `grids/`: decoded commands, latent coordinates, grid axes, and support distances.
- `traces/`: selected reference and paired physical trajectories.
- `simulations/`: atomic per-waveform cache for local resume.

The sibling ZIP includes the complete study output except the redundant per-simulation cache. In Colab, mount Drive and set `OUTPUT_BASE` to durable storage if the run must survive runtime deletion; ordinary `/content` files do not.

Set `PUBLISH_TO_GITHUB=True` to use the final publication cell. Supply `GITHUB_TOKEN` in the environment, as a Colab secret, or through the hidden prompt. The token must grant **Contents: read and write** on the selected repository; the ChatGPT connector does not provide credentials to a notebook kernel. See [GitHub's token documentation](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).

The default export saves configuration, physical tables, evaluated grid/benchmark commands, all figures, model weights, and training histories. Set `GITHUB_INCLUDE_TRAINING_ARRAYS=True` and `GITHUB_INCLUDE_TRACES=True` to add those larger files. The full local ZIP keeps both irrespective of the export choice. Individual files above 90 MiB are rejected. The publisher uses the existing repository tree, adds only the chosen run directory, verifies any existing run fingerprint, and updates the branch without force. Concurrent changes are rejected; inspect and rerun publication. A protected branch may require choosing an existing writable branch. The operation follows the [Git Trees](https://docs.github.com/en/rest/git/trees?apiVersion=2022-11-28) and [Git References](https://docs.github.com/en/rest/git/refs?apiVersion=2022-11-28) APIs.

## Existing starting points

The earlier notebooks are preserved in `Exploratiory/` and include thermal/joint control beyond the scope of the active voltage-only study:

- [VAE_Voltage_Thermal_Joint_Landscapes_v2_40x40.ipynb](Exploratiory/VAE_Voltage_Thermal_Joint_Landscapes_v2_40x40.ipynb)
- [VAE_Voltage_Thermal_Joint_Landscapes_v1.ipynb](Exploratiory/VAE_Voltage_Thermal_Joint_Landscapes_v1.ipynb)

[Return to the project overview](../README.md)
