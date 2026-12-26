# V4 results — physically diverse initialization

[Open V4 notebook](../Evolutionary_Grammar_Search_V4.ipynb). Default HEAVY: three seeds, 40 generations per campaign, six methods and four grammars. Default diverse mode: 17,424 candidate attempts (144 physical initial anchors plus 17,280 newly selected candidates); legacy mode reproduces the V3 budget of 17,352.

Each run is separate. Its manifest indexes immutable `_checkpoints/*.bundle` files containing ZIP-format new ledger bytes, new physical traces and final campaign checkpoint. Concatenate each ledger member in manifest order, using the specified part ordering for large bundles and validating SHA256. A fresh notebook runtime with identical settings and source revision can resume from this index via `RESUME_RUN_ID`, skipping completed campaigns. Raw data remain in the bundles; final derived numerical tables and figures are uploaded in bounded batches. The full local ZIP additionally contains consolidated ledgers, traces and proposals. Scientific completion requires status `completed` and a verified publication receipt.

No V4 research simulation was published when the notebook was created. Historical V3 results are in [results_v3](../results_v3/).
