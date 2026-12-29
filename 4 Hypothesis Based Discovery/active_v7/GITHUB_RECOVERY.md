# Recover a V7 GitHub publication pause

The error `GitHub HTTP 422: Update is not a fast forward` means the target branch advanced while a checkpoint commit was being prepared. The candidate battery simulation has already been saved locally when its `physical_calls=...` line is printed. `PublicationPausedError` deliberately stops acquisition when publication cannot be verified.

Keep the existing Colab runtime open. Use one executing runtime per run directory; distinct runs may publish to the same repository. Do not edit result files while they are being uploaded.

## Recover the existing runtime

Paste the following code into a **new code cell below the error in the original notebook**. It verifies the saved checkpoint, increases only the GitHub retry budget, and publishes the local results. It does not run battery simulations, recapture source code, or create a fresh study.

```python
from pathlib import Path
from datetime import datetime, timezone
import json

RUN_DIR = Path(RUN_DIR).resolve()
CONFIG = json.loads((RUN_DIR / "config.json").read_text())

# Keep the original NOTEBOOK_CODE already captured by this runtime.
verify_integrity(RUN_DIR, allow_local_progress=True)
verify_resume_compatibility(
    RUN_DIR, CONFIG, None, environment_info(), notebook_code=NOTEBOOK_CODE
)

previous_retries = CONFIG["github"].get("max_commit_retries", 4)
CONFIG["github"]["max_commit_retries"] = max(12, int(previous_retries))
save_json(RUN_DIR / "publication_recovery.json", {
    "utc": datetime.now(timezone.utc).isoformat(),
    "change": "Increase GitHub commit retries; scientific settings and source unchanged",
    "previous_max_commit_retries": previous_retries,
    "max_commit_retries": CONFIG["github"]["max_commit_retries"],
})

RECOVERY_PUBLICATION = publish_results(RUN_DIR, CONFIG, stage="recovery")
if RECOVERY_PUBLICATION.get("status") != "published":
    raise RuntimeError("Publication is still unavailable; keep the runtime and local files.")
save_json(RUN_DIR / "publication_receipt.json", RECOVERY_PUBLICATION)
save_json(RUN_DIR / "latest_verified_publication.json", RECOVERY_PUBLICATION)
print("Verified physical attempts:", RECOVERY_PUBLICATION["physical_attempts_at_snapshot"])
print("Verified results:", RECOVERY_PUBLICATION["results_url"])
```

This continuation uses the publisher already loaded in the original runtime. That publisher already rebuilds a commit on a fresh branch head on detected races and reuses uploaded blobs; increasing its retry budget is a transport-only recovery adjustment. The permanent repair in the updated notebook additionally shortens the conflict window and improves ambiguous-response handling. Reopening a notebook does not install those changes into an already-running kernel.

After the upload cell prints a verified results link, continue in a second cell:

```python
RESUMING = True
RESULT = execute_study(
    CONFIG, RUN_DIR, notebook_code=NOTEBOOK_CODE, resume=True
)
print("Execution:", RESULT["manifest"]["status"])
print("Completion reason:", RESULT["manifest"].get("completion_reason"))
print("GitHub publication:", RESULT["publication"].get("status"))
print("Results:", RESULT["publication"].get("results_url"))
```

Completed candidate IDs are skipped. A missing posterior is reconstructed from saved evidence; a planned but unobserved action is replayed. The saved elapsed budget is retained, and paused downtime is excluded. Two calibration simulations run again and are counted separately from candidate attempts. The source, scientific configuration, environment and trace/parameter checks remain enabled.

Do not rerun preparation with a blank `RESUME_CHECKPOINT`, since it allocates a fresh run. Do not call `capture_notebook_code()` after changing implementation cells and pretend that it is the original source. The exact-source guard is intentional.

## If the old runtime has been lost

A saved local ZIP or directory can contain work beyond the last GitHub checkpoint. Prefer that copy when available. Otherwise, restore the latest verified commit-pinned GitHub checkpoint; remote restoration cannot recover data that existed only in a deleted Colab runtime.

For the FULL run `20261228T195321Z_active_v7_full_be2d87`, the checkpoint verified during the 29 December repair contains **278 durable candidate outcomes**:

[Pinned checkpoint at 40cd432942ad98973434ccc279d3b04fc2e9eab2](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/40cd432942ad98973434ccc279d3b04fc2e9eab2/4%20Hypothesis%20Based%20Discovery/results_v7/20261228T195321Z_active_v7_full_be2d87)

The error report reaches 290 candidate attempts. Those additional 12 are recoverable from the original local runtime or a later saved archive/publication, not from the 278-outcome commit above.

Use the original matching notebook for this pre-repair run:

[Original V7 notebook in Colab](https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/e4eaf6716615b84ffb2fa077c01c7da2a86e2314/4%20Hypothesis%20Based%20Discovery/Active_Hypothesis_GA_DKL_v7.ipynb)

Set `RESUME_CHECKPOINT` to the saved local directory or the pinned checkpoint URL. The saved FULL configuration is recovered automatically. Run the cells through preparation/preflight, then apply the upload cell above and run the continuation cell. A changed package environment or changed source is rejected explicitly; do not bypass those checks. The archived `source_code/ah_notebook.py` is inert provenance, not a standalone importable module.

## Permanent publisher repair

New runs use the updated ordinary-code notebook. The publisher now:

- Transfers immutable blobs once, then reads a fresh branch head before preparing the commit.
- Rebuilds both the tree and parent against each newly observed head.
- Retries explicit non-fast-forward conflicts with bounded backoff; the default is eight commit attempts.
- Checks whether an ambiguous reference update already reached branch history, including when another commit was appended afterward.
- Verifies the manifest at an immutable commit SHA.
- Keeps `force=False`, reusable blob caching, local integrity checks and the guard against overwriting a run with more durable physical outcomes.

Arbitrary HTTP 422 validation failures are not treated as branch races. The publisher assumes a quiescent local snapshot and one writer per run; it is not a distributed merger for two competing copies of the same study.

Offline regression tests cover branch races, unrelated concurrent content, exhausted retries, unrelated validation failures, response loss, newer remote physical outcomes and blob reuse. Scientific acquisition, hypothesis priors, parameter learning, profiles and generation budgets are unchanged by this repair.

Primary API references: [Git references](https://docs.github.com/en/rest/git/refs#update-a-reference), [Git trees](https://docs.github.com/en/rest/git/trees#create-a-tree), and [commit comparison](https://docs.github.com/en/rest/commits/commits#compare-two-commits).
