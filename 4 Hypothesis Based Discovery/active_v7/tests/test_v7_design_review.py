"""Independent V7 timing and acquisition review; never changes core modules.

Run with the runtime Python and ``--physical`` for explicit short-readout,
short-pulse, output-grid, and later-failure checks. These are diagnostic
validation simulations, not campaign evidence or a benchmark of discovery.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "active_v7"))


def review_config():
    from ah_run import make_config, validate_config
    cfg = make_config("LIGHT")
    cfg["experiment"]["readout_times_s"] = [30., 60., 150., 300., 450., 600.]
    cfg["grammar"]["min_duration_s"] = 30.
    cfg["physics"]["period_s"] = 1.
    return validate_config(cfg)


def pulse_program(family, cfg, readout=30.):
    from ah_actions import with_readout
    from ah_grammar import constant_segment, admissible_program
    a = constant_segment("I", 30., -8., family, cfg)
    if family == "ramp":
        a["coeff"] = [-6., -10.]
    elif family == "lagrange":
        a["coeff"] = [-6., -9., -7., -9., -10., -7.]
    elif family == "fourier":
        a.update(coeff=[-8., -8., .3, .1, .2, -.1, .1, .05, .7, -.3], phase=[0., 1.])
    pieces = [a, constant_segment("I", 30., 0., family, cfg),
              copy.deepcopy(a), constant_segment("I", 510., -1., family, cfg)]
    p = with_readout(dict(grammar=family, segments=pieces), cfg, value=readout)
    assert admissible_program(p, cfg)
    return p


def action_boundary_checks(cfg):
    from ah_actions import with_readout, observation_time, observation_key, encode_action
    from ah_grammar import truncate_protocol, duration
    checked = []
    for family in ("hold", "ramp", "lagrange", "fourier"):
        p = pulse_program(family, cfg)
        for at in (15., 30., 30.000001, 60., 600.):
            a = with_readout(p, cfg, value=at)
            assert observation_time(a, cfg) == at
            prefix = truncate_protocol(a, at, cfg)
            assert np.isclose(duration(prefix), at, rtol=0, atol=1e-9)
            assert np.isfinite(encode_action(a, cfg)).all()
        a = with_readout(p, cfg, value=30.)
        b = copy.deepcopy(a)
        b["segments"][-1]["coeff"] = [-.5] * len(b["segments"][-1]["coeff"])
        if family == "fourier":
            b["segments"][-1]["coeff"][2:] = [0.] * (len(b["segments"][-1]["coeff"]) - 2)
        assert observation_key(a, cfg) == observation_key(b, cfg)
        np.testing.assert_array_equal(encode_action(a, cfg), encode_action(b, cfg))
        for bad in (0., -1., 600.0001, float("nan")):
            try:
                with_readout(p, cfg, value=bad)
            except ValueError:
                pass
            else:
                raise AssertionError((family, "invalid readout accepted", bad))
        checked.append(family)
    return dict(status="passed", families=checked, short_prefix_s=15.,
                exact_boundaries_s=[30., 60., 600.], no_suffix_in_evidence_encoder=True)


def physical_review(cfg):
    from ah_physics import build_physics, evaluate_protocol
    from ah_actions import with_readout
    from ah_grammar import constant_segment
    from ah_features import prefix_trace
    from ah_parameters import _memory_doses

    start = time.perf_counter()
    context = build_physics(cfg)
    rows, saved = [], {}
    for family in ("hold", "ramp", "lagrange", "fourier"):
        for at in (30., 60.):
            p = pulse_program(family, cfg, at)
            record, trace = evaluate_protocol(p, context, f"review_{family}_{int(at)}")
            assert record["eligible_damage"], (family, at, record["status"], record["error"])
            assert record["completed"]
            assert np.any(np.isclose(trace["t_s"], at, rtol=0, atol=1e-9))
            assert record["max_current_command_error_A"] < 1e-4
            assert record["max_soc_boundary_jump"] < 1e-8
            assert np.isfinite(record["gross_observation_mAh"])
            rows.append(dict(family=family, readout_s=at, status=record["status"],
                             eligible=record["eligible_damage"], gross_mAh=record["gross_observation_mAh"],
                             wall_s=record["wall_s"], points=len(trace["t_s"]),
                             command_error_A=record["max_current_command_error_A"],
                             max_soc_boundary_jump=record["max_soc_boundary_jump"]))
            if family == "fourier" and at == 60.:
                saved[1.] = (record, trace)
    # Same true analytic waveform/solver tolerances; only requested output
    # interval changes. The 0.5-s trace is a numerical reference, not truth.
    for period in (2., .5):
        context.settings["period_s"] = period
        context.config["physics"]["period_s"] = period
        record, trace = evaluate_protocol(pulse_program("fourier", cfg, 60.), context,
                                          f"review_fourier_period_{period}")
        assert record["eligible_damage"]
        saved[period] = (record, trace)
    comparisons = []
    onsets = np.array([3.48, 3.48, 3.50, 3.50])
    taus = np.array([15., 20., 15., 20.])
    for at in (30., 60., 150., 600.):
        features = {}
        labels = {}
        for period, (_, trace) in saved.items():
            prefix = prefix_trace(trace, at)
            features[period] = _memory_doses(prefix["t_s"], prefix["V_V"], onsets, taus, .2)
            labels[period] = float(prefix["gross_mAh"][-1])
        reference = features[.5]
        for period in (2., 1.):
            rel = np.abs(features[period]-reference) / np.maximum(np.abs(reference), 1e-14)
            comparisons.append(dict(readout_s=at, period_s=period,
                                    reference_period_s=.5,
                                    memory_relative_errors=rel.tolist(),
                                    memory_max_relative_error=float(rel.max()),
                                    gross_relative_error=abs(labels[period]-labels[.5])/max(labels[.5],1e-14)))
    periods = [dict(period_s=period, wall_s=record["wall_s"], points=len(trace["t_s"]))
               for period, (record, trace) in sorted(saved.items())]

    # Deliberate later failure after a valid observed prefix. Alter only the
    # test's upper event limit to make that failure predictable, not study bounds.
    failure_cfg = copy.deepcopy(cfg)
    failure_cfg["physics"]["upper_voltage_cutoff_V"] = 3.60
    failure_context = build_physics(failure_cfg)
    bad = with_readout(dict(grammar="hold", segments=[
        constant_segment("I", 60., -1., "hold", failure_cfg),
        constant_segment("I", 540., -12., "hold", failure_cfg)]), failure_cfg, value=30.)
    record, trace = evaluate_protocol(bad, failure_context, "review_later_failure")
    assert np.max(trace["t_s"]) >= 30.
    assert np.isfinite(record["gross_observation_mAh"])
    assert not record["completed"] and not record["eligible_damage"]
    later_failure = dict(status=record["status"], eligible=record["eligible_damage"],
                         completed=record["completed"], observed_prefix_mAh=record["gross_observation_mAh"],
                         elapsed_s=float(trace["t_s"][-1]), readout_s=30.,
                         event_cutoff_override_V=3.60, error=record["error"])
    return dict(status="passed", scope="Diagnostic simulations; not campaign evidence",
                calls=11, calibration_calls=4, cases=rows,
                output_grid_comparisons=comparisons, output_grid_cost=periods,
                later_failure=later_failure, total_wall_s=time.perf_counter()-start)


def information_review(cfg):
    """Independent density-integral oracle, compression checks, and timing.

    Synthetic feature tensors isolate software mathematics; they are not
    claimed realizable by a battery or a benchmark of scientific discovery.
    """
    from scipy.special import stdtr
    from scipy.stats import t as student_t, spearmanr
    from ah_parametric import ParametricHypothesisBank
    from ah_search import fit_response_dkl
    from ah_actions import with_readout
    from ah_grammar import constant_segment

    small_cfg = copy.deepcopy(cfg)
    small_cfg["functional_parameters"]["nodes_per_hypothesis"] = 8
    small = ParametricHypothesisBank(small_cfg)
    scales = np.asarray(small.feature_scales)
    train = np.broadcast_to(scales[None, :, None]*np.expm1(1.), (16, 4, 8)).copy()
    small.fit(train, np.full(16, 1.2))
    x = np.linspace(.15, 2.95, 8)
    F = np.broadcast_to(scales[None, :, None]*np.expm1(x)[None, None, :], (1, 4, 8)).copy()

    # Independent positive-slope NIG predictive density, followed by numerical
    # integration of sum_theta p(theta)p(y|theta)log[p(y|theta)/p(y)].
    model = small.models[0]
    m, V, b, a, nu = [model[k] for k in ("m", "V", "b", "a", "nu")]
    yy = np.linspace(-12., 20., 40001)
    mu = x*m
    scale2 = b/a*(1+x*x*V)
    residual = yy[:, None]-mu[None, :]
    covariance = b/a*x*V
    conditional_mean = m[None, :]+covariance[None, :]/scale2[None, :]*residual
    remaining = b/a*V-covariance*covariance/scale2
    conditional_scale = np.sqrt(remaining[None, :]*(nu+residual*residual/scale2)/(nu+1))
    density = (student_t.pdf(residual/np.sqrt(scale2), df=nu)/np.sqrt(scale2)
               * stdtr(nu+1, conditional_mean/conditional_scale)
               / stdtr(nu, m/np.sqrt(b/a*V)))
    mass = np.trapezoid(density, yy, axis=0)
    np.testing.assert_allclose(mass, 1., rtol=0, atol=2e-8)
    mixture = density.mean(axis=1)
    integrand = np.mean(density*(np.log(density)-np.log(mixture)[:, None]), axis=1)
    oracle = float(np.trapezoid(integrand, yy))
    original = small.weights.copy()
    estimates = []
    for seed in range(8):
        details = small.information_gain(F, np.random.default_rng(500+seed), n_samples=4096,
                                        return_details=True, parameter_information_weight=.25)
        np.testing.assert_allclose(details["information_nats"], 0., atol=1e-12)
        np.testing.assert_allclose(details["combined_information_nats"],
                                   .25*details["parameter_information_nats"], atol=1e-12)
        estimates.append(float(details["parameter_information_nats"][0]))
    np.testing.assert_array_equal(small.weights, original)
    assert abs(np.mean(estimates)-oracle) < .02

    bank = ParametricHypothesisBank(cfg)
    count = bank.n_nodes
    # Verify fixed-seed ordering and source-node alignment under a deliberately
    # nonuniform weight distribution, separately from evidence fitting.
    for h, name in enumerate(bank.names):
        u = bank.grid["parameters"][name]["unit_coordinates"][:, 0]
        w = np.exp(-.5*((u-(.18+.1*h))/.055)**2)
        w /= w.sum()
        bank.parameter_weights[h] = w
        bank.parameter_log_weights[h] = np.log(np.maximum(w, np.finfo(float).tiny))
    before = bank.parameter_weights.copy()
    view = bank.design_view(8)
    for h in range(4):
        order = np.random.default_rng(np.random.SeedSequence([
            int(cfg["functional_parameters"]["prior_seed"]), 170731, h])).permutation(count)
        cdf = np.cumsum(before[h, order]); cdf[-1] = 1.
        expected = order[np.searchsorted(cdf, (np.arange(8)+.5)/8, side="left")]
        np.testing.assert_array_equal(view.design_indices[h], expected)
        for field in ("m", "V", "b", "slope_scale", "mean_beta", "mean_sigma2"):
            np.testing.assert_array_equal(view.models[h][field], bank.models[h][field][expected])
    np.testing.assert_array_equal(bank.parameter_weights, before)
    np.testing.assert_array_equal(view.design_indices, bank.design_view(8).design_indices)

    # DKL targets and gathered output channels must refer to the mapped source
    # node IDs, even when the representative order is unsorted/repeated.
    fit_cfg = copy.deepcopy(cfg)
    fit_cfg["search"]["dkl_steps"] = 3
    records = []
    tensors = []
    for i in range(6):
        features = (.05+.02*i+np.arange(4)[:, None]*.1
                    + np.arange(count)[None, :]/count)
        tensors.append(features)
        protocol = with_readout(dict(grammar="hold", segments=[
            constant_segment("V", 600., 3.5+.08*i, "hold", fit_cfg)]), fit_cfg, value=60.)
        records.append(dict(candidate_id=f"synthetic_alignment_{i}", protocol=protocol,
                            completed=True, eligible_damage=True, features=[.1+i*.03]*4,
                            parameter_features=features, parameter_grid_id=bank.grid_id))
    model_dkl = fit_response_dkl(records, fit_cfg, 123, parameter_design=view.design_indices)
    tensors = np.stack(tensors)
    for h in range(4):
        for k, node in enumerate(view.design_indices[h]):
            column = model_dkl._parameter_output_map[h, k]
            assert model_dkl.parameter_channels[column-4] == (h, int(node))
            expected_center = np.log1p(tensors[:, h, node]).mean()
            np.testing.assert_allclose(model_dkl.center[column], expected_center, rtol=0, atol=1e-12)

    # Collapse each structural posterior to one original node. Duplicated
    # representatives must not manufacture entropy or theta information.
    collapsed = copy.deepcopy(small)
    collapsed.parameter_weights[:] = 0.; collapsed.parameter_weights[:, 2] = 1.
    compressed = collapsed.design_view(8)
    duplicate_F = np.stack([F[:, h, compressed.design_indices[h]] for h in range(4)], axis=1)
    duplicate_result = compressed.information_gain(duplicate_F, np.random.default_rng(8), n_samples=64,
                                                   return_details=True, parameter_information_weight=.25)
    np.testing.assert_allclose(duplicate_result["per_hypothesis_parameter_entropy_nats"], 0., atol=1e-14)
    np.testing.assert_allclose(duplicate_result["parameter_information_nats"], 0., atol=1e-14)

    # Controlled uniform-prior oracle shows approximation/cost at M8 vs M16.
    # All family mixtures are nearly identical in the full Sobol quadrature.
    benchmark = ParametricHypothesisBank(cfg)
    scales = np.asarray(benchmark.feature_scales)
    training = np.broadcast_to(scales[None, :, None]*np.expm1(1.), (16, 4, count)).copy()
    benchmark.fit(training, np.full(16, 1.2))
    u = np.stack([benchmark.grid["parameters"][name]["unit_coordinates"][:, 0]
                  for name in benchmark.names])
    bases = np.linspace(.15, .75, 12)
    sensitivities = np.linspace(.4, 3.1, 12)
    all_F = scales[None, :, None]*np.expm1(bases[:, None, None]+sensitivities[:, None, None]*u[None, :, :])
    bench_rows = []
    averages = {}
    spread = {}
    for M in (8, 16):
        compressed = benchmark.design_view(M)
        gathered = np.stack([all_F[:, h, compressed.design_indices[h]] for h in range(4)], axis=1)
        spread[M] = {name: np.column_stack([
            benchmark.grid["parameters"][name]["unit_coordinates"][compressed.design_indices[h]].min(0),
            benchmark.grid["parameters"][name]["unit_coordinates"][compressed.design_indices[h]].max(0)]).tolist()
            for h, name in enumerate(benchmark.names)}
        for samples in (64, 192):
            rows, elapsed = [], []
            for seed in range(8):
                started = time.perf_counter()
                details = compressed.information_gain(gathered, np.random.default_rng(800+seed),
                    n_samples=samples, return_details=True, parameter_information_weight=.25)
                elapsed.append(time.perf_counter()-started)
                rows.append(details["combined_information_nats"])
            array = np.stack(rows)
            averages[M, samples] = array.mean(0)
            bench_rows.append(dict(representatives=M, information_samples=samples, candidates=12,
                repeats=8, median_wall_s=float(np.median(elapsed)),
                mean_candidate_mc_sd_nats=float(array.std(0, ddof=1).mean()),
                selected_candidate_counts=np.bincount(array.argmax(1), minlength=12).tolist()))
    stability = float(spearmanr(averages[8, 192], averages[16, 192]).statistic)
    direct_F = scales[None, :, None]*np.expm1(.25+2.5*u[None, :, :])
    identity_example = []
    for M in (8, 16, count):
        compressed = benchmark.design_view(M) if M < count else benchmark
        gathered = (np.stack([direct_F[:, h, compressed.design_indices[h]] for h in range(4)], axis=1)
                    if M < count else direct_F)
        started = time.perf_counter()
        details = compressed.information_gain(gathered, np.random.default_rng(2027), n_samples=4096,
            return_details=True, parameter_information_weight=.25)
        identity_example.append(dict(representatives=M, hypothesis_information_nats=float(details["information_nats"][0]),
            parameter_information_nats=float(details["parameter_information_nats"][0]),
            combined_information_nats=float(details["combined_information_nats"][0]),
            wall_s=time.perf_counter()-started))
    return dict(status="passed", scope="Synthetic feature-oracle software diagnostics, not physical evidence",
        density_oracle=dict(independent_integral_nats=oracle, predictive_mass_range=[float(mass.min()), float(mass.max())],
            mc_estimates_nats=estimates, mc_mean_nats=float(np.mean(estimates)),
            absolute_mc_mean_error_nats=abs(float(np.mean(estimates))-oracle)),
        unchanged_scientific_weights=True, weighted_permutation_alignment=True,
        dkl_source_node_alignment=True, duplicate_representatives_zero_entropy=True,
        representative_prior_unit_ranges=spread, benchmark=bench_rows,
        candidate_mean_score_rank_spearman_8_vs_16=stability, identical_family_oracle=identity_example,
        approximation_note="Residual identity information in compressed identical-family example is finite-representative error; this is not proof eight or sixteen nodes accurately approximate all real posteriors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--information", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = review_config()
    result = {"action_boundaries": action_boundary_checks(config)}
    if args.physical:
        result["physical"] = physical_review(config)
    if args.information:
        result["information"] = information_review(config)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)
