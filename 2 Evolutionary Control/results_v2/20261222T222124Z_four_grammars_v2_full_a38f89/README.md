# V2 FULL execution results

- [V2 source notebook](../../Evolutionary_Grammar_Search_V2.ipynb)
- [Execution report](report.md)
- [Execution audit](validation/execution_audit.json)
- [Physical and genetic validation (FULL mesh)](validation/physics_and_genetics.json)
- [Executed notebook](executed_full.ipynb)
- [Complete run folder](./)

Completed 12 campaigns, 21 code cells, 23040 proposals and 1464 actual candidate simulations. Target reached in 975; outcomes: {'target_reached': 975, 'horizon_exhausted': 94, 'numerical_failure': 355, 'voltage_ceiling_reached': 37, 'physical_event': 3}.

The execution-only scheduler ran independent grammar/optimizer campaigns concurrently, retaining the same V2 source modules, the shared initial library, seed, FULL settings, and search routines. The canonical self-contained notebook is unchanged. See [parallel execution provenance](parallel_execution.json) and source_code/parallel_execute_full.py.

The configurable 180-minute horizon and applied 5 V ceiling were audited across the run; see the execution audit for any model-response voltage violations. A separate CV voltage gene is included in every proposal; numerical or model-event failures are retained, not converted to successful charges. This is a simulation-only FULL exploration, not validated cell charging guidance.

## Large proposal ledgers

The complete proposal journal and CSV are stored as lossless [proposals.jsonl.gz](proposals.jsonl.gz) and [proposals.csv.gz](proposals.csv.gz), rather than as uncompressed files, due to the GitHub connector request-size limit. Their decompressed bytes exactly match the scientific output. Pandas can read the gzip files directly (use `lines=True` for JSONL), or run `python restore_large_ledgers.py` after downloading the folder to regenerate the original file names and verify their SHA-256 checksums. See [GitHub storage manifest](github_storage_manifest.json).
