"""Integration checks for prospective selection and response forecasting.

Synthetic response records below verify dataflow and numerical training. They
are not physical battery evidence or a benchmark of discovery efficiency.
"""
import copy
import unittest

import numpy as np

from ah_actions import action_key, encode_action, observation_key, with_readout
from ah_grammar import constant_segment, physical_program_key
from ah_hypotheses import HypothesisBank
from ah_search import (_project_features, _unique_records,
                       fit_response_dkl, propose_informative)


def configuration():
    return {
        "experiment": {"probe_duration_s": 600., "readout_times_s": [150., 300., 600.],
                       "current_ref_A": 5., "time_ref_s": 600., "threshold": 1.},
        "grammar": {"max_segments": 4, "min_duration_s": 30., "max_duration_s": 600.,
                    "max_horizon_s": 600., "current_bounds_A": [-15., 0.],
                    "voltage_bounds_V": [3.4, 4.2], "allowed_modes": ["I", "V"]},
        "search": {"population_size": 8, "ga_generations": 1, "batch_size": 1,
                   "response_draws": 3, "info_samples": 128, "dkl_steps": 3,
                   "dkl_hidden": 8, "dkl_latent": 2, "dkl_min_train": 4,
                   "dkl_lr": .01, "focus": "global"},
    }


def hold(config, value=-5., time=300., mode="I"):
    return with_readout({"grammar": "hold", "segments": [
        constant_segment(mode, 600., value, "hold", config)]}, config, value=time)


class MockResponse:
    """Deterministic toy feature forecast, separate from the real inference bank."""
    _last_projection_fraction = 0.

    @staticmethod
    def features(programs):
        out = []
        for p in programs:
            u = p["observation_time_s"] / 600.
            z = abs(float(p["segments"][0]["coeff"][0]))
            out.append([.1 + z*u, .2 + (z-7)**2*u/7,
                        .05 + .05*z*u*u, .01 + .2*z*u**3])
        return np.asarray(out)

    def predict(self, programs):
        f = self.features(programs)
        return f, np.zeros_like(f)

    def sample_features(self, programs, n_draws, rng):
        return np.repeat(self.features(programs)[:, None, :], int(n_draws), axis=1)

    def valid_probability(self, programs):
        return np.array([.45 + .4*p["observation_time_s"]/600 for p in programs])

    def novelty(self, programs):
        return np.array([len(p["segments"]) / 4 for p in programs])

    def latent(self, programs):
        return np.array([[p["observation_time_s"]/600, len(p["segments"])/4]
                         for p in programs])


class ActionTests(unittest.TestCase):
    def test_readout_changes_action_and_encoding_but_not_waveform_identity(self):
        cfg = configuration()
        early, late = hold(cfg, time=300), hold(cfg, time=600)
        self.assertEqual(physical_program_key(early), physical_program_key(late))
        self.assertNotEqual(action_key(early, cfg), action_key(late, cfg))
        ee, el = encode_action(early, cfg), encode_action(late, cfg)
        np.testing.assert_array_equal(ee[:-1], el[:-1])
        self.assertEqual(ee[-1], .5)
        self.assertEqual(el[-1], 1.)
        records = [{"protocol": early, "features": [1, 2, 3, 4]},
                   {"protocol": late, "features": [2, 4, 6, 8]}]
        self.assertEqual(len(_unique_records(records)), 1)

    def test_projection_preserves_new_functionals_without_old_inequalities(self):
        x = np.array([[1., 20., 70., 500.], [-1., 2., -3., 4.]])
        y = _project_features(x, configuration())
        np.testing.assert_array_equal(y[0], x[0])
        np.testing.assert_array_equal(y[1], [0, 2, 0, 4])

    def test_future_suffix_cannot_change_prefix_identity_or_encoder(self):
        cfg = configuration()
        early = {"grammar": "hold", "segments": [
            constant_segment("I", 300., -5., "hold", cfg),
            constant_segment("V", 300., 3.8, "hold", cfg)], "observation_time_s": 300.}
        changed_tail = copy.deepcopy(early)
        changed_tail["segments"][1] = constant_segment("I", 300., -1., "hold", cfg)
        self.assertNotEqual(physical_program_key(early), physical_program_key(changed_tail))
        self.assertEqual(observation_key(early, cfg), observation_key(changed_tail, cfg))
        np.testing.assert_array_equal(encode_action(early, cfg), encode_action(changed_tail, cfg))
        rows = [{"protocol": p, "physical_program_key": physical_program_key(p),
                 "observation_key": observation_key(p, cfg)} for p in [early, changed_tail]]
        self.assertEqual(len(_unique_records(rows)), 1)

    def test_constant_prefix_is_identical_across_grammars_and_segment_splits(self):
        cfg = configuration()
        reference = hold(cfg, -5., 300.)
        for family in ["ramp", "lagrange", "fourier"]:
            candidate = {"grammar": family, "segments": [
                constant_segment("I", 100., -5., family, cfg),
                constant_segment("I", 200., -5., family, cfg),
                constant_segment("I", 300., -2., family, cfg)], "observation_time_s": 300.}
            self.assertEqual(observation_key(reference, cfg), observation_key(candidate, cfg))
            np.testing.assert_allclose(encode_action(reference, cfg), encode_action(candidate, cfg), atol=1e-14)

    def test_partial_ramp_uses_original_duration_in_prefix_identity(self):
        cfg = configuration()
        unsplit = {"grammar": "ramp", "segments": [
            {"mode": "I", "duration_s": 600., "coeff": [-3., -9.]}],
            "observation_time_s": 300.}
        split = {"grammar": "ramp", "segments": [
            {"mode": "I", "duration_s": 300., "coeff": [-3., -6.]},
            {"mode": "I", "duration_s": 300., "coeff": [-1., -2.]}],
            "observation_time_s": 300.}
        self.assertEqual(observation_key(unsplit, cfg), observation_key(split, cfg))
        np.testing.assert_allclose(encode_action(unsplit, cfg), encode_action(split, cfg), atol=1e-14)

    def test_partial_fourier_identity_preserves_frequency_and_nonzero_start_phase(self):
        cfg = configuration()
        first = constant_segment("I", 100., -4., "fourier", cfg)
        long = {"grammar": "fourier", "segments": [first,
            {"mode": "I", "duration_s": 400., "coeff": [-5., -5., 0., 0., .8, .15]},
            constant_segment("I", 100., -3., "fourier", cfg)], "observation_time_s": 300.}
        split = {"grammar": "fourier", "segments": [first,
            {"mode": "I", "duration_s": 200., "coeff": [-5., -5., .8, .15, 0., 0.]},
            constant_segment("I", 300., -2., "fourier", cfg)], "observation_time_s": 300.}
        self.assertEqual(observation_key(long, cfg), observation_key(split, cfg))
        np.testing.assert_allclose(encode_action(long, cfg), encode_action(split, cfg), atol=1e-14)

    def test_informative_search_uses_real_hypothesis_information_and_validity(self):
        cfg = configuration()
        bank, forecast = HypothesisBank(cfg), MockResponse()
        archived = hold(cfg, time=300)
        seen = {physical_program_key(archived)}
        selected, rows = propose_informative([archived], seen, forecast, bank,
                                            "hold", cfg, seed=71, round_index=2)
        self.assertEqual(len(selected), 1)
        self.assertNotIn(physical_program_key(selected[0]), seen)
        eligible = [r for r in rows if r["eligible_new_evaluation"]]
        chosen = next(r for r in rows if r["selected"])
        self.assertAlmostEqual(chosen["acquisition"], max(r["acquisition"] for r in eligible))
        score_seed = 71 + 500003*2 + 29
        for row in rows[:6]:
            F = forecast.features([row["protocol"]])
            information = bank.information_gain(F, rng=np.random.default_rng(score_seed),
                                               n_samples=cfg["search"]["info_samples"])[0]
            self.assertAlmostEqual(row["expected_information_nats"], information, places=11)
            self.assertAlmostEqual(row["acquisition"],
                                   information*row["predicted_validity"], places=11)
        archived_rows = [r for r in rows if r["physical_program_key"] in seen]
        self.assertTrue(archived_rows)
        self.assertTrue(all(not r["eligible_new_evaluation"] for r in archived_rows))
        self.assertTrue(all(not r["selected"] for r in archived_rows))

    def test_changing_hypothesis_beliefs_changes_acquisition_information(self):
        cfg = configuration()
        F = MockResponse.features([hold(cfg, -4., 600.)])
        initial = HypothesisBank(cfg)
        concentrated_cfg = copy.deepcopy(cfg)
        concentrated_cfg["inference"] = {"model_prior": [.999997, .000001, .000001, .000001]}
        concentrated = HypothesisBank(concentrated_cfg)
        initial_info = initial.information_gain(F, n_samples=2048, rng=np.random.default_rng(1))[0]
        later_info = concentrated.information_gain(F, n_samples=2048, rng=np.random.default_rng(1))[0]
        self.assertGreater(initial_info, later_info + .01)
        self.assertLessEqual(later_info, concentrated.snapshot()["entropy_nats"])


class TinyDKLTests(unittest.TestCase):
    def test_joint_training_uses_readout_and_preserves_forecast_uncertainty(self):
        cfg = configuration()
        programs = [hold(cfg, v, t, mode="V") for v, t in
                    [(3.7, 150.), (3.9, 300.), (4.05, 600.), (4.15, 300.)]]
        synthetic = [[.1, .2, .01, .02], [.4, .6, .03, .05],
                     [1.8, 1.2, .08, .15], [1.4, 2.2, .06, .13]]
        records = [{"protocol": p, "features": f, "completed": True,
                    "eligible_damage": True, "physical_program_key": physical_program_key(p)}
                   for p, f in zip(programs, synthetic)]
        # A deterministic rerun with a new readout is not an extra training row.
        repeated = copy.deepcopy(records[0])
        repeated["protocol"] = with_readout(programs[0], cfg, value=600.)
        model = fit_response_dkl(records + [repeated], cfg, seed=51)
        self.assertEqual(model.diagnostics["training_count"], 4)
        self.assertEqual(model.diagnostics["status_training_count"], 4)
        self.assertGreater(model.diagnostics["encoder_parameter_change_l2"], 1e-8)
        self.assertTrue(np.isfinite(model.diagnostics["best_nll"]))
        queries = [hold(cfg, 4.05, 150., "V"), hold(cfg, 4.05, 600., "V")]
        mean, std = model.predict(queries)
        self.assertEqual(mean.shape, (2, 4))
        self.assertGreater(float(np.max(np.abs(mean[0]-mean[1]))), 1e-8)
        self.assertTrue(np.all(std > 0))
        samples = model.sample_features(queries, 16, np.random.default_rng(40))
        self.assertEqual(samples.shape, (2, 16, 4))
        self.assertTrue(np.all(samples >= 0))
        validity = model.valid_probability(queries)
        self.assertTrue(np.all((validity > 0) & (validity < 1)))
        self.assertAlmostEqual(validity[0], validity[1], places=13)
        full = [with_readout(p, cfg, value=600.) for p in programs]
        np.testing.assert_allclose(model._valid_center[-2:], model.latent(full).mean(0), atol=1e-12)
        # Only the charge-gated feature can be known under all-current control.
        current_query = [hold(cfg, -12., 600., "I")]
        current_mean, current_std = model.predict(current_query)
        self.assertAlmostEqual(current_mean[0, 2], .24, places=7)
        self.assertEqual(current_std[0, 2], 0.)
        self.assertTrue(np.all(current_std[0, [0, 1, 3]] > 0))


if __name__ == "__main__":
    unittest.main()
