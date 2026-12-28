# ShapeNet 3B · Version 5 archive

This version introduced current reversal, temporal memory and distinct waveform shortlists. It used expected first-pick regret in a pool of 128 for ranking model selection. Version 6 changes the decision rule and the data splits, so the two ranking metrics have different meanings.

- [Notebook with saved outputs](ShapeNet_Two_Targets_v5.ipynb)
- [Original source notebook](ShapeNet_Two_Targets_v5_source.ipynb)
- [Light run, including checkpoints and figures](results_two_targets/v5_light_75min_light_771_run01_d6bbee1b5f/)
- [Analysis of the Light run and the 67890 campaign](ShapeNet_v5_Light_Diagnosis.pdf)
- [Current study](../../)

The archived notebooks retain the original output directory. Set `SAVE_GITHUB=False` for a local reproduction. Use the current notebook for new evaluations.
