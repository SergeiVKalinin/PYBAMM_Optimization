# V3 archive: fixed internal functional coefficients

This directory preserves the previous active V3 notebook and its results after
V4 introduced learning of the numerical parameters inside each functional.

- [V3 notebook](Active_Hypothesis_GA_DKL_v3.ipynb)
- [Original V3 run guide](README_Active_Hypothesis_V3.md)
- [V3 implementation and tests](active_v3/)
- [V3 validation records](validation_v3/)
- [V3 scientific results](results_v3/)
- [Current V4 notebook](../../Active_Hypothesis_GA_DKL_v4.ipynb)

V3 learned the external positive calibration coefficient, discrepancy variance,
and probabilities of four fixed-parameter hypotheses. Voltage onsets and zeros,
rate coefficients, the 1.5 Ah charge threshold, and the 240 s memory time were
fixed. Its parameter histories should be interpreted accordingly.

The archived notebook, run guide, source, validation files and result trees were
moved by Git object identity. Their contents and individual blob hashes are
unchanged. The original V3 guide retains historical paths; use this archive
index to navigate the moved files. V4 uses a separate results_v4 directory.

The archived result directories are:

- 20261225T171655Z_active_v3_light_f03f1e
- 20261225T174915Z_active_v3_light_6d9743
