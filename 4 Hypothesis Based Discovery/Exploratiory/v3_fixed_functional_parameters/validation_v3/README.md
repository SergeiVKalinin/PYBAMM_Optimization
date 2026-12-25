# V3 implementation validation

**The complete default LIGHT notebook executed successfully.** The only execution override was `GITHUB_MODE="off"` in the local validation environment. These artifacts were then published through the authorized GitHub connector. The delivered notebook defaults to `required`.

[Complete LIGHT result directory](../results_v3/20261225T171655Z_active_v3_light_f03f1e/) · [Execution receipt](notebook_execution_receipt.json) · [Numerical validation summary](validation_summary.json)

| Check | Result |
| --- | --- |
| Unit and contract tests | 42 passed |
| Notebook code cells | 21 completed |
| LIGHT candidate attempts / logical campaign rows | 128 / 480 |
| Independent adaptive campaigns | 12, with 8 rounds each |
| FULL-order physical smoke probes | 5 passed, plus 2 reference calibrations |
| Saved candidate populations / candidate rows | 96 / 12320 |
| FULL numerical branch | Actual DKL fit and 768-candidate GA passed using synthetic nonphysical training data |

The five physical smoke probes cover hold, ramp, degree-five Lagrange, four-harmonic Fourier with a partial phase window, and mixed current/voltage control. The four planted feature-oracle hypotheses were recoverable; the missing-law case was identified as inadequate by the declared predictive check. These synthetic checks do not assert physical realizability.

The run retains unsuccessful physical attempts and never substitutes zero damage for a missing response. Its 480 campaign rows reference 128 actual candidate attempts; shared initialization and reserved tests are counted once per seed. Every full candidate population is saved in compressed form with an integrity hash.

## Selection diagnostics

| Policy | Adaptive attempts | Eligible | Information selections | Coverage fallbacks |
| --- | ---: | ---: | ---: | ---: |
| epsilon_mixture | 32 | 30 | 32 | 0 |
| posterior_information | 32 | 25 | 20 | 12 |
| random | 32 | 21 | 0 | 0 |

LIGHT verifies implementation and connected execution. Its short learning budgets do not establish a physical winning hypothesis. The 6,000-attempt FULL study has not been run here. See the recorded scientific probabilities and reserved predictive metrics for the separate model-support and model-adequacy diagnostics.

The source in the saved run is the exact executed source. Only explanatory Markdown was refined after execution; the receipt verifies identical executable cells in the delivered notebook.
