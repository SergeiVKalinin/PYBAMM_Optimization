# PyBaMM charging discovery

The project is organized into six research sections. Existing notebooks are preserved in each section's `Exploratiory` folder as starting points for subsequent development. New active versions can be developed at the corresponding section root.

## Research sections

| Section | Scope | Archived notebooks |
|---|---|---:|
| [0 Initial Experiments](0%20Initial%20Experiments/) | Early voltage-controlled charging prototypes, baseline protocols and initial GA–DKL comparisons. | 2 |
| [1 VAE Exploration](1%20VAE%20Exploration/) | VAE representations of voltage, thermal and joint trajectories, with physical response maps over latent space. | 2 |
| [2 Evolutionary Control](2%20Evolutionary%20Control/) | [Active V3 notebook](2%20Evolutionary%20Control/Evolutionary_Grammar_Search_V3.ipynb): four typed waveform grammars, exact target-event truncation, Random/GA/GFlowNet with and without DKL, and four observed Pareto fronts. | 4 |
| [3 Post hoc Hypothesis Learning](3%20Post%20hoc%20Hypothesis%20Learning/) | Retrospective learning of waveform hypotheses through declared functionals (A), scalar equations (B) and temporal functionals (C). | 3 |
| [4 Hypothesis Based Discovery](4%20Hypothesis%20Based%20Discovery/) | [Active GA + DKL V6 notebook](4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v6.ipynb): self-contained visible Python cells; epsilon-mixture-only discovery with learned functional thresholds, voltage coefficients and memory times; parameter-evolution plots, LIGHT/MEDIUM/FULL/HEAVY, cached waveform algebra, and incremental GitHub saving. | 6 |
| [5 Electrothermal Control](5%20Electrothermal%20Control/) | Joint optimization of electrical waveforms and imposed thermal boundary conditions. | 4 |

## Starting versions

Each section README links to every archived notebook. The two ABC v1 files have different contents. The earlier copy retains its `exploration/` subfolder within `3 Post hoc Hypothesis Learning/Exploratiory/`.

The original repository README is preserved in [0 Initial Experiments/Exploratiory/README.md](0%20Initial%20Experiments/Exploratiory/README.md). The reorganization retains notebook code, saved outputs and metadata, with one documentation link updated to its relocated destination.





