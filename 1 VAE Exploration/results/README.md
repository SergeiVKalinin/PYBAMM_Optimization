# Voltage VAE results

The active notebook saves each experiment to a separate `results/<run_id>/` directory. Its manifest specifies the exact physical, waveform, training, and sampling settings. LIGHT uses small VAEs and SPMe with lumped heating for workflow verification; FULL uses the larger study budget and DFN. Both use voltage-only commands, a common charge target, and the same declared finishing rule.

Do not pool outputs from different manifests. Unresolved charging times remain empty/NaN in CSV and null in JSON. Partial observed plating is separate from plating at the charge target.

The final notebook cells create a local ZIP and can publish the completed result directory to this repository. See the [section README](../README.md#outputs-and-saving-to-github) for credentials, file selection, resume behavior, and numerical limitations.
