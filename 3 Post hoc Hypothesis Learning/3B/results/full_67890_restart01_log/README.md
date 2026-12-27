# Full run · partial console log

These tables transcribe the progress reported for the original Full preset, with optimization seed 67890 reserved for testing. All RMSE values are from the inner discovery holdout. The log contains no final test scores, trained weights, individual genomes or restartable checkpoints.

- [Pretraining](pretraining.csv) includes all 13 printed checkpoints from epoch 0 through 60 for the 128-filter bank. The lowest printed error was 19.635 mAh at epoch 45.
- [Restart 1](restart_01_generations.csv) covers all 20 displayed generations, each with 64 candidates. The console counts restarts and generations from 1. The first generation initializes the population. The best survivor reached 25.50 mAh with five descriptors at displayed generation 10 and retained that score through generation 20. Across the restart, all 56 pruning requests and 129 fusion requests were realized. Time estimates refer to the current restart only.

The first four candidates took 12.2 seconds in restart 1. For restart 2, the only available line reported four candidates in 11.9 seconds. No complete generation was reported for restart 2.
