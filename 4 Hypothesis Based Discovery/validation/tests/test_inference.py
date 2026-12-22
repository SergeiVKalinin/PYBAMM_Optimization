"""Meaningful checks of integrated evidence and model-discrimination machinery."""
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from ah_hypotheses import HypothesisBank, default_inference_config, transform_damage


def config():
    c = default_inference_config()
    c["feature_scales"] = [1, 1, 1, 1]
    return {"inference": c}


class InferenceTests(unittest.TestCase):
    def test_prior_and_damage_transform(self):
        bank = HypothesisBank(config())
        np.testing.assert_allclose(bank.weights, np.full(4, .25), atol=1e-14)
        np.testing.assert_allclose(bank.log_evidence, np.zeros(4), atol=1e-14)
        np.testing.assert_allclose(transform_damage([0, .005], config()), [0, np.log(2)])
        with self.assertRaises(ValueError):
            transform_damage([-1], config())

    def test_sequential_predictive_equals_evidence_ratio(self):
        rng = np.random.default_rng(13)
        F = rng.uniform(0, 1, (18, 4))
        y = .1 + .9 * F[:, 2] + rng.normal(0, .06, len(F))
        prior = HypothesisBank(config())
        sequential = np.zeros(4)
        for i in range(len(F)):
            sequential += prior.log_predictive(F[i], y[i])[0]
            prior.fit(F[:i+1], y[:i+1])
            np.testing.assert_allclose(sequential, prior.log_evidence, rtol=1e-10, atol=1e-10)

    def test_predictive_normalization_and_moments(self):
        rng = np.random.default_rng(2)
        F = rng.uniform(0, 1, (12, 4))
        # Include a negative untruncated slope, making conditioning nontrivial.
        y = .8 - .4 * F[:, 0] + rng.normal(0, .1, len(F))
        bank = HypothesisBank(config()).fit(F, y)
        q = np.asarray([[.7, .2, .5, .9]])
        means, stds = bank.predict(q)
        for h in [0, 2]:
            density = lambda z: float(np.exp(bank.log_predictive(q, [z])[0, h]))
            mass = quad(density, -np.inf, np.inf, epsabs=2e-8)[0]
            first = quad(lambda z: z * density(z), -np.inf, np.inf, epsabs=2e-8)[0]
            second = quad(lambda z: z*z*density(z), -np.inf, np.inf, epsabs=2e-8)[0]
            self.assertAlmostEqual(mass, 1.0, places=6)
            self.assertAlmostEqual(first, means[0, h], places=6)
            self.assertAlmostEqual(second-first*first, stds[0, h]**2, places=6)

    def test_known_truth_recovery_for_every_selected_hypothesis(self):
        # Synthetic observations validate inference only, not battery physics.
        rng = np.random.default_rng(4)
        F = rng.uniform(0, 1, (48, 4))
        for h in range(4):
            y = .15 + 1.3 * F[:, h] + rng.normal(0, .06, len(F))
            bank = HypothesisBank(config()).fit(F, y)
            self.assertGreater(bank.weights[h], .995)
            self.assertAlmostEqual(bank.weights.sum(), 1.0, places=13)

    def test_identical_models_have_zero_information(self):
        x = np.linspace(0, 1, 15)
        F = np.tile(x[:, None], (1, 4))
        y = .2 + .9 * x
        bank = HypothesisBank(config()).fit(F, y)
        q = np.tile(np.linspace(0, 1, 20)[:, None], (1, 4))
        for focus in [None, "peak", "time_weighted"]:
            np.testing.assert_array_equal(
                bank.information_gain(q, np.random.default_rng(1), n_samples=128, focus=focus),
                np.zeros(len(q)))

    def test_positive_slope_and_acquisition_are_reproducible(self):
        bank = HypothesisBank(config())
        q = np.column_stack([np.linspace(0, 1, 11)] * 4)
        mean, std = bank.predict(q)
        self.assertTrue(np.all(np.diff(mean, axis=0) > 0))
        self.assertTrue(np.all(std > 0))
        proposals = np.random.default_rng(22).uniform(0, 1, (30, 4))
        for focus in [None, "threshold"]:
            a = bank.information_gain(proposals, np.random.default_rng(21), 96, focus)
            b = bank.information_gain(proposals, np.random.default_rng(21), 96, focus)
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.all(a >= 0))
            self.assertTrue(np.all(a <= np.log(4)))

    def test_fixed_scales_use_declared_domain(self):
        cfg = {"grammar": {"current_bounds_A": [-15., 0.]},
               "experiment": {"current_ref_A": 5., "time_ref_s": 600.,
                              "probe_duration_s": 600., "threshold": 1.}}
        bank = HypothesisBank(cfg)
        np.testing.assert_allclose(bank.feature_scales, [3., 3., 2., 1.5])
        bank.fit(np.ones((3, 4)), [0., .1, .2])
        np.testing.assert_allclose(bank.feature_scales, [3., 3., 2., 1.5])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InferenceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    bank = HypothesisBank(config())
    F = np.random.default_rng(8).uniform(0, 1, (1024, 4))
    start = time.perf_counter()
    info = bank.information_gain(F, np.random.default_rng(9), n_samples=96)
    print({"acquisition_candidates": len(F), "mixture_samples": 96,
           "wall_s": round(time.perf_counter() - start, 4),
           "information_range_nats": [float(info.min()), float(info.max())]})
    if not result.wasSuccessful():
        raise SystemExit(1)
