# Voltage grammar VAE results

Run: `light_19d7fab76d91`; mode: **light**.

Model: SPMe, lumped thermal at fixed ambient. Operational full charge: nominal SOC 99.00%, calibrated using stored negative-electrode lithium. Timeouts have unresolved charge time.

The manifest contains all physics, training and sampling settings. Tables retain every attempt, including duplicates, incomplete protocols and failed solves. The two-dimensional main maps use true PyBaMM evaluations. Finite-time partial damage is not a completed-charge objective.

Light mode checks the workflow and uses reduced simulation/training settings; it is not a publication-strength comparison. The full mode repeats model seeds and uses the DFN model.

Local simulations/ is a resumable cache. It is omitted from the default GitHub export; tables, figures, model weights, grid waveforms and configuration are retained.

## Main landscape

![Charging time and accumulated positive net plating](figures/main_latent_landscapes.png)

## Supporting figures and tables

- [Initial waveform coverage](figures/initial_library_coverage.png)
- [VAE learning curves](figures/vae_learning_curves.png) and [held-out representation quality](figures/representation_quality.png)
- Waveform atlases: [stages](figures/waveform_atlas_stages.png), [spectral](figures/waveform_atlas_spectral.png), [events](figures/waveform_atlas_events.png)
- [Paired physical preservation](figures/paired_physical_preservation.png)
- [Equal-budget time/plating comparison](figures/benchmark_time_damage.png)
- Raw attempts: [grid](tables/grid.csv), [paired](tables/paired.csv), [benchmark](tables/benchmark.csv), [references](tables/references.csv)

Each PNG also has a matching PDF in figures/. [Manifest](manifest.json) · [Run summary](run_summary.json)

## Verification

The complete LIGHT analysis made 286 evaluation attempts in 15.54 minutes on the validation CPU. An identical resume took 27.6 seconds, reused all 286 evaluations, and produced unchanged result tables.

[Verification record](validation/verification.json) · [Exact source used for the full light execution](validated_notebook.ipynb) · [Independent FULL-configuration reference](validation/full_reference_validation.json) · [Independent incomplete-charge check](validation/incomplete_validation.json).

The delivered active notebook additionally batches CSV writes in large full-mode stages, adds README links, keeps atlas outcome labels visible, and sets shared scatter limits to the complete feasible-data range. These isolated output changes were checked separately; physical evaluation and waveform/training/sampling code are unchanged. Full scientific-study execution and numerical convergence certification have not been performed.
