# V4 three-policy benchmark notebook archive

**[Open Active_Hypothesis_GA_DKL_v4.ipynb in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/Exploratiory/v4_three_policy_benchmark/Active_Hypothesis_GA_DKL_v4.ipynb)**

[Archived notebook](Active_Hypothesis_GA_DKL_v4.ipynb) · [V4 run guide](../../README_Active_Hypothesis_V4.md) · [V4 source](../../active_v4/) · [Existing V4 results](../../results_v4/) · [V4 validation](../../validation_v4/)

This notebook preserves the V4 workflow with three acquisition policies:
epsilon-mixture information, posterior information, and admissible random
selection. All policies update the same four parameterized damage hypotheses.
The default EXTENDED profile retains 40 adaptive generations per campaign,
three seeds, and a 1,680-attempt physical study budget. LIGHT and FULL retain
their recorded V4 profiles.

Only the notebook was moved. V4's source, guide, validation, and results remain
at their original locations. Existing checkpoint URLs remain valid. To continue
a V4 run, open the Colab link above and set `RESUME_GITHUB_URL` to that run's
saved results-directory URL. Retain the saved source and environment as required
by its recovery checks.

The active [V5 notebook](../../Active_Hypothesis_GA_DKL_v5.ipynb) uses only
epsilon-mixture selection with the same per-campaign profile parameters. It
writes a new study under `results_v5`. A V4 checkpoint is continued with V4;
it is not silently converted into a V5 epsilon-only study.
