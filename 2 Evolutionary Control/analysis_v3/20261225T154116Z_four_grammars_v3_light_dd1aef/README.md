# V3 generation-resolved time and waveform complexity

Post-hoc analysis of the completed LIGHT run
`20261225T154116Z_four_grammars_v3_light_dd1aef` (seed 42).
Source: [physical evaluation ledger](../../results_v3/20261225T154116Z_four_grammars_v3_light_dd1aef/evaluations.csv).
The original run and its manifest are unchanged.

## Figures

- [Charging-time violins](charging_time_violins.png): each panel is an algorithm; dots show new target-reaching evaluations from all four grammars, black points/line are the mean, and labels give successful/attempted counts. The same 12 shared physical initial anchors (8 successes) are displayed in every panel; they are not independent additional simulations. A violin is drawn only with at least three non-identical times. Failed or incomplete trajectories have no measured time to target. Generation-specific, not cumulative, cohorts are used.
- [Segment complexity](segment_complexity_generations.png): blue and green bars show mean executed current- and voltage-controlled segments for successful candidates. Dashed line shows the mean number of proposed segments for the **same** candidates, isolating the impact of event truncation.
- [Lagrange and Fourier coefficients](coefficient_complexity_generations.png): counts of all stored waveform coefficients (excluding durations and Fourier phase bounds); means over newly selected successful waveforms of the indicated family, pooled over methods. Nominal per-segment counts are fixed (four cubic Lagrange node values and six Fourier parameters: two endpoints and two sine/cosine pairs). Lower panels report approximate active order: Lagrange is the smallest least-squares polynomial degree reproducing the executed local command with maximum deviation at 129 sample points <=1% of the configured I/V proposal span. Fourier reports the count of harmonic pairs whose original coefficient magnitude exceeds that same threshold; it is not a count of oscillations actually traversed. These are exploratory diagnostics, not variables optimized by V3. The CSV also records Fourier phase span.
- [Coefficient counts by algorithm](coefficient_counts_by_algorithm.png): nominal proposed and executed coefficients separately for Lagrange and Fourier; gaps indicate no successful new candidate.
- [Complexity versus physical charging time](complexity_vs_charging_time.png): successful new physical evaluations; vertical jitter exposes discrete overlapping counts.
- [Generation metrics](generation_metrics.csv) and [individual waveform complexity](waveform_complexity.csv) provide underlying values.

Only a single seed and eight new selected candidates per algorithm per generation were evaluated; distributions and apparent trends are preliminary and conditional on reaching the target. In particular, increasing mean time can reflect selection of lower-damage programs rather than failure of optimization.

Reproduce with `python analyze_generations.py path/to/evaluations.csv output_directory`. Requires NumPy, pandas and Matplotlib. No physical re-simulation.
