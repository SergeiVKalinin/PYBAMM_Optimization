# V5 implementation validation

V5 retains V4's scientific and numerical settings while using **epsilon-mixture
as its only campaign policy**. All four hypothesis families, their learned
parameters, four waveform grammars, prior grids, and reserved-test rules remain
in place. The release checks source/notebook consistency, policy enforcement,
budget accounting, and existing inference, search, persistence, and recovery
contracts. Exact test counts and outcomes belong to the saved receipts.

[Configuration and notebook checks](configuration_check.json) · [Unit-test output](unit_tests.log)

The release validation passed all **63 tests**. The notebook's 24 code cells
compile and all 15 embedded modules match the published source. Its actual
configuration cell was checked for all three profiles without starting a study.
The [reporting fixture check](reporting_fixture_check.json) exercised the real
reporting pipeline for four waveform families and one epsilon-mixture policy,
producing 32 verified PNG figures from synthetic electrical-trace fixtures.
No PyBaMM scientific campaign was executed in these release checks.

| Profile | Generations per campaign | Seeds | Campaigns | Physical study attempts | Logical observations |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIGHT | 8 | 1 | 4 | 64 | 160 |
| EXTENDED (default) | 40 | 3 | 12 | 720 | 1,440 |
| FULL | 160 | 3 | 12 | 2,160 | 2,880 |

EXTENDED's physical budget is `3 × (32 + 4 × 40 + 48) = 720`: 96 shared
initial probes, 480 adaptive attempts, and 144 shared reserved probes. The
seeds are 42, 123, and 2026. Its numerical settings remain at FULL quality,
including 1,024 prior nodes and 16 posterior representatives per hypothesis.
Calibration and physical validation calls are separate from these study budgets.

**The new V5 scientific campaigns have not been executed as part of this
release.** Configuration and unit-test checks are not 40-generation physical
results and do not establish which hypothesis is physically adequate.

The notebook retains the mechanism/algebra checks, parameter-learning checks,
synthetic feature-oracle validation, and five physical smoke probes. These
execute when the user runs a fresh notebook with the corresponding validation
settings enabled. Reserved observations remain excluded from learning, and all
campaign forecasts in one seed are frozen before reserved outcomes are exposed.

## Historical V4 validation and results

V4's [validation records](../validation_v4/) and [scientific results](../results_v4/)
remain unchanged. Its earlier complete LIGHT implementation validation at
revision `582617d` executed 128 physical candidate attempts and 24 executable
notebook cells. That is a V4 three-policy validation, not a V5 execution receipt.

The [V4 notebook archive](../Exploratiory/v4_three_policy_benchmark/) contains
the notebook needed to continue an existing V4 checkpoint. V5 writes a separate
schema/source identity under `results_v5`; it starts a fresh epsilon-only study
instead of changing the recorded policy set of a V4 run.
