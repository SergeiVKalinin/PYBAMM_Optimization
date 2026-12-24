# Version 2 validation

The [active Colab notebook](../Active_Hypothesis_GA_DKL_v2.ipynb) was checked against
its exact embedded source. This record distinguishes offline correctness checks,
the complete LIGHT notebook execution, and one physical calculation at FULL
resolution. A FULL adaptive discovery campaign has not been run here.

## What was executed

| Check | Observed result |
|---|---|
| Offline tests against extracted notebook source | 46 passed, 2 subtests passed in 7.78s |
| Sequential notebook execution | 16 code cells completed |
| Notebook execution elapsed time on this validation host | 46.2 s |
| LIGHT physical candidate simulations | 20 |
| Separate SOC-reference calibration solves | 2 |
| Eligible LIGHT observations | 15 |
| Observations used for learning | 11 |
| Eligible held-out observations | 4 |
| FULL-resolution physical anchor | Completed; recorded checks passed |

The code-cell execution used **fresh-process IPython run_cell including writefile magics**. The validation
host does not permit the kernel sockets needed for a separate Jupyter kernel, so
all notebook cells, including `%%writefile` magics, were executed in a fresh IPython
process. The run kept the notebook's scientific settings unchanged. Dependency
installation was skipped because the packages were already installed, the local
result path was set for validation, and GitHub transport was `off`. This validates
sequential notebook execution rather than the hosted Colab interface or a live
notebook-token upload.

See [notebook_execution.json](notebook_execution.json) and
[embedded_source_checks.json](embedded_source_checks.json) for the execution method,
environment, source hashes, and machine-readable outcomes. Test totals in JUnit can
include subtests; the pytest console summary is retained separately.

## LIGHT physical workflow

The default campaign used the hold grammar, search seed 42, and information-directed
selection. It initialized the hypothesis bank, trained the joint DKL model, evolved
waveforms and readouts, selected the next experiment before observing its response,
updated all four hypotheses, and produced the result bundle.

| Stage | Evaluated programs | Eligible observations |
|---|---:|---:|
| Initial | 12 | 7 |
| Adaptive | 4 | 4 |
| Held out | 4 | 4 |

Held-out programs were drawn from prespecified strata and reserved before learning;
they were not chosen using simulated outcomes. The full-probe completion contract
was applied to each observation. Ineligible episodes remain in the saved ledger
with their status and available traces.

An earlier diagnostic run showed poor held-out completion. The final held-out design
was refined using that completion information, rather than selecting programs by
hypothesis-prediction error. The final cohort reported here was then reserved before
its learning loop. This is development-stage validation, not a confirmatory test
of a physical law.

The learning responses ranged from **0.523548 to 34.4302 mAh** of
gross deposition at their selected readouts. The largest relative model weight
belonged to **c008**, but the recorded conclusion was
**`insufficient_heldout_evidence`**. LIGHT always has that scientific limitation;
its small campaign cannot establish a physical winner or demonstrate that active
selection learns faster than a comparison policy.

For the relative leader, the held-out transformed-response RMSE was **0.568891**
against the declared limit **0.5**, with central 90% predictive-interval
coverage **75.0%**. Models passing both predictive-screen criteria:
**none**. High posterior
concentration is therefore not presented as evidence that a hypothesis is correct.

The result bundle includes `planned_experiments.jsonl`, actual trajectories,
acquisition proposals, DKL and hypothesis histories, frozen-equation and prefix
checks, the instantaneous-versus-memory comparison, predictive adequacy, and exact
configuration/source/environment provenance. Download
[LIGHT_validation_results.zip](LIGHT_validation_results.zip) to inspect those files.

## FULL-resolution physical check

One mixed-control anchor was evaluated with the FULL mesh and 2-second output
sampling: 60 seconds at −15 A followed by 540 seconds at 4.18 V. The observation
was scheduled at 600 seconds.

Its gross deposition was **34.095506 mAh** at FULL resolution versus
**34.430174 mAh** at LIGHT resolution, a relative change of
**-0.972%**. Completion, finite traces,
nondecreasing gross deposition, response-readout consistency, state continuity,
and excitation of the charge gate passed the recorded checks.

This is a physical smoke check at the FULL numerical settings. It does not test
every waveform or replace a mesh-convergence study, and it does not constitute the
128-program FULL adaptive campaign. See
[full_resolution_smoke.json](full_resolution_smoke.json).

## Offline check coverage

The tests exercise mathematical and dataflow properties that matter to the study:

- C042/C008 current scaling, reversal symmetry, and numerical rate integration.
- Charge-gate crossing, current jumps, reverse current, and the all-current override.
- Causal memory, state retention at segment boundaries, rest decay, and spacing effects.
- Prefix isolation, zero-origin cumulative scores, and exclusion of internal response labels from predictors.
- Integrated positive-slope evidence, normalized predictive densities, sequential evidence consistency, and recovery of synthetic known candidates.
- Indistinguishable-model behavior, information preference for disagreement, and instantaneous-dose versus memory-dose comparison.
- Causal command encoding, analytic prefix identity, exclusion of duplicate observations, joint DKL training, and prospective acquisition accounting.
- Mocked GitHub export preserving existing/concurrent content, non-forced updates, uncertain-response recovery, manifest verification, and credential redaction.

Synthetic labels and mock transport are correctness tests, not battery observations.
The transport checks make no remote requests or writes. Actual GitHub publication
from a user's Colab runtime still requires the configured repository secret.

## Reproduce the offline checks

From a checkout of this repository, use the notebook's Python environment plus
pytest, then run:

```bash
python "4 Hypothesis Based Discovery/validation_v2/run_checks.py" \
  --report checks_local.json
```

For a fresh environment, the offline checks require:

```bash
python -m pip install "numpy>=2,<3" "scipy>=1.13,<2" "torch>=2.2,<3" "pytest>=8,<10"
```

The runner reads the sibling notebook, extracts its `ah_*.py` modules into a fresh
temporary directory, verifies their declared source hashes, and runs the staged
test suite against those extracted bytes. It does not import a separate source
checkout, execute the physical campaign, or publish files. The notebook itself
installs the additional physical and plotting dependencies for LIGHT/FULL runs.

To reproduce the physical workflow, open the active notebook in Colab, keep LIGHT,
and Run all. Use a fresh run identifier. FULL changes the budget and numerical
resolution while retaining the same scientific contract.
