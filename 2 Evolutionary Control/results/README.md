# Evolutionary-control execution results

Every campaign writes a unique run directory. No previous numerical result is required to execute the active notebook.

## Validated LIGHT execution

- [Execution report](20261222T183218Z_four_grammars_light_521efc/report.md)
- [Executed notebook, with all outputs](20261222T183218Z_four_grammars_light_521efc/executed_light.ipynb)
- [Complete run folder](20261222T183218Z_four_grammars_light_521efc/)
- [Configuration](20261222T183218Z_four_grammars_light_521efc/config.json)
- [Execution audit](20261222T183218Z_four_grammars_light_521efc/validation/execution_audit.json)
- [Physical checks at LIGHT resolution](20261222T183218Z_four_grammars_light_521efc/validation/physics_validation.json)
- [Four physical checks at FULL resolution](20261222T183218Z_four_grammars_light_521efc/validation/physics_validation_full.json)

The run completed all 21 code cells and all 12 campaigns (four fixed grammars × Random/GA/DKL-GA) without an unhandled cell error. It logged 2,304 proposals and 156 evaluation records: 154 actual candidate simulator calls and two exact-protocol cache hits, plus two calibration calls. All eight DKL batches were active and selected exactly four highest UCB candidates plus two random candidates.

Actual candidate outcomes: 117 reached the target; 29 exhausted their planned horizon; six terminated at a model event; two had a numerical failure. Partial traces and measured quantities remain available. The recorded scientific execution took 207.5 seconds in this CPU environment; installation and delivery time are additional.

This is a LIGHT integration and exploratory run, not evidence that one optimizer or grammar is superior. A FULL optimization campaign has not been executed. Four separate physical checks passed at FULL mesh/output settings.

The source and results were saved using the authenticated ChatGPT GitHub connection. The executed notebook correctly reports that its isolated runtime had no GitHub secret. Future Colab runs can publish directly by setting a `GITHUB_TOKEN` secret with repository Contents write permission.

[Back to Evolutionary Control](../README.md)
