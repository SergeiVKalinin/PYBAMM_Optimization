# ShapeNet 3B · Version 4 archive

This snapshot preserves the two-target study before the addition of waveform diversity and ordered reversal filters in v5. Both runs used a 75-minute deadline, light pruning and training seed 771.

- [Technical report in PDF](ShapeNet_v4_Results.pdf) and [editable Word report](ShapeNet_v4_Results.docx)
- [Evaluation audit, predictions and offline checks](ShapeNet_v4_Audit.zip)
- [Original v4 notebook](ShapeNet_Two_Targets_v4.ipynb)
- [Light results](results_two_targets/v4_light_75min_light_771_run01_9f3242ae4b/) and [Medium results](results_two_targets/v4_medium_75min_light_771_run01_7197e67ecc/)

The notebook and both result trees are unchanged from the [original snapshot](https://github.com/SergeiVKalinin/PYBAMM_Optimization/tree/0cf66b3f62fec5949259edf24461f00c516d0e2b/3%20Post%20hoc%20Hypothesis%20Learning/3B). The archive preserves the original output path in the v4 code. To inspect it without writing a new result, set `SAVE_GITHUB=False`. Open the [current study](../../) for new experiments.

The notebook used sampled first-pick regret. The report also evaluates the exact mean over uniform pools of 128 using the same held-out score vectors. Those checks are retrospective.
