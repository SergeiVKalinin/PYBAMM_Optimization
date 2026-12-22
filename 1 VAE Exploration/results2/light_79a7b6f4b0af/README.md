# Voltage grammar VAE results

Run: `light_79a7b6f4b0af`; mode: **light**.

Model: SPMe, lumped thermal at fixed ambient. Operational full charge: nominal SOC 99.00%, calibrated using stored negative-electrode lithium. Timeouts have unresolved charge time.

The manifest contains all physics, training and sampling settings. Tables retain every attempt, including duplicates, incomplete protocols and failed solves. The two-dimensional main maps use true PyBaMM evaluations. Every numerically successful target-completed protocol is included in the response maps and trade-offs; current, temperature and voltage tracking are recorded as diagnostics without exclusion thresholds. Finite-time partial damage is not a completed-charge objective.

Each candidate has its own programmed duration. Both the normalized voltage shape and log-duration are encoded in the stated 2D or 10D latent vector. The shared finisher, if used, starts at that candidate duration; the physical time cap is shared. Tables separate the program and finisher contributions to elapsed time and damage. Fields prefixed observed_ describe the available trace even when charging is unresolved; the corresponding unprefixed contributions are defined only for completed targets.

Light mode checks the workflow and uses reduced simulation/training settings; it is not a publication-strength comparison. The full mode repeats model seeds and uses the DFN model.

Local simulations/ is a resumable cache. It is omitted from the default GitHub export; tables, figures, model weights, grid waveforms and configuration are retained.

## Main landscape

![Charging time and accumulated positive net plating](figures/main_latent_landscapes.png)

## Supporting figures and tables

- [Initial waveform coverage](figures/initial_library_coverage.png)
- [Declared factor counts](libraries/grammar_factor_catalog.csv) and [reconstruction by family](tables/representation_family_metrics.csv)
- [VAE learning curves](figures/vae_learning_curves.png) and [held-out representation quality](figures/representation_quality.png)
- Waveform atlases: [stages](figures/waveform_atlas_stages.png), [spectral](figures/waveform_atlas_spectral.png), [events](figures/waveform_atlas_events.png)
- [Paired physical preservation](figures/paired_physical_preservation.png)
- [Equal-budget time/plating comparison](figures/benchmark_time_damage.png)
- Raw attempts: [grid](tables/grid.csv), [paired](tables/paired.csv), [benchmark](tables/benchmark.csv), [references](tables/references.csv)

Each PNG also has a matching PDF in figures/. [Manifest](manifest.json) · [Run summary](run_summary.json)
