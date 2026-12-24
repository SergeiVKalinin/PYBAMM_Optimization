"""Scientific inference checks for prospective gross-deposition discovery.

These use synthetic labels to test inference, not battery simulations or
evidence for a physical deposition mechanism.
"""
import copy
import unittest

import numpy as np
from scipy.integrate import quad

from ah_hypotheses import HypothesisBank, memory_ablation_check, transform_damage


class InferenceTests(unittest.TestCase):
    def test_zero_origin_monotone_structural_predictions(self):
        rng = np.random.default_rng(4)
        bank = HypothesisBank()
        F = rng.uniform(0.1, 3, (35, 4)) * bank.feature_scales
        y = 1.7 * np.log1p(F[:, 2] / bank.feature_scales[2])
        bank.fit(F, y)
        probes = np.linspace(0, 5, 40)[:, None] * bank.feature_scales
        mean, std = bank.predict(probes)
        np.testing.assert_array_equal(mean[0], np.zeros(4))
        self.assertTrue(np.all(np.diff(mean, axis=0) > 0))
        self.assertTrue(np.all(np.isfinite(std)))
        self.assertTrue(all(m["mean_intercept"] == 0 for m in bank.snapshot()["models"]))

    def test_each_known_synthetic_candidate_can_be_recovered(self):
        for truth in range(4):
            rng = np.random.default_rng(30 + truth)
            bank = HypothesisBank()
            F = rng.uniform(.1, 4, (60, 4)) * bank.feature_scales
            y = 1.3 * np.log1p(F[:, truth] / bank.feature_scales[truth])
            y += rng.normal(0, .025, len(F))
            bank.fit(F, y)
            self.assertEqual(int(np.argmax(bank.weights)), truth)
            self.assertGreater(bank.weights[truth], .999)

    def test_indistinguishable_candidates_keep_equal_evidence(self):
        bank = HypothesisBank()
        x = np.linspace(.05, 5, 20)
        F = x[:, None] * bank.feature_scales
        bank.fit(F, 2 * np.log1p(x))
        np.testing.assert_allclose(bank.weights, np.repeat(.25, 4), atol=1e-12)
        info = bank.information_gain(F, n_samples=256, rng=np.random.default_rng(8))
        np.testing.assert_allclose(info, 0, atol=1e-12)

    def test_predictive_density_equals_sequential_evidence_increment(self):
        rng = np.random.default_rng(65)
        bank = HypothesisBank()
        F = rng.uniform(.01, 4, (8, 4)) * bank.feature_scales
        y = rng.uniform(0, 2, 8)
        bank.fit(F[:-1], y[:-1])
        log_pred = bank.log_predictive(F[-1:], y[-1:])[0]
        old_evidence = bank.log_evidence.copy()
        bank.fit(F, y)
        np.testing.assert_allclose(bank.log_evidence - old_evidence, log_pred,
                                   atol=2e-12, rtol=2e-12)
        # Reconstructing from a checkpoint must not count earlier rows twice.
        once = bank.log_evidence.copy()
        bank.fit(F, y)
        np.testing.assert_array_equal(bank.log_evidence, once)

    def test_integrated_predictive_density_is_normalized(self):
        bank = HypothesisBank()
        F = np.array([[.4, 1, .03, .2], [1, .2, .1, .4]])
        bank.fit(F, np.array([.6, .9]))
        query = np.array([[2, .3, .2, .1]])
        for h in range(4):
            density = lambda y: float(np.exp(bank.log_predictive(query, [y])[0, h]))
            probability, error = quad(density, -np.inf, np.inf, epsabs=2e-7)
            self.assertAlmostEqual(probability, 1.0, places=6)

    def test_information_prefers_predictive_disagreement(self):
        bank = HypothesisBank()
        same = np.ones((1, 4)) * bank.feature_scales
        different = np.array([[0, .5, 2, 10]]) * bank.feature_scales
        information = bank.information_gain(np.vstack([same, different]),
                                            n_samples=2048, rng=np.random.default_rng(98))
        self.assertAlmostEqual(information[0], 0, places=12)
        self.assertGreater(information[1], .1)
        self.assertLessEqual(information[1], np.log(4))

    def test_nonphysical_observations_and_features_are_rejected(self):
        for bad in [-.01, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                transform_damage([bad], {})
        with self.assertRaises(ValueError):
            HypothesisBank().predict([1, 1, -.1, 1])
        np.testing.assert_allclose(transform_damage([0, 1, 9], {}), np.log1p([0, 1, 9]))


class MemoryAblationTests(unittest.TestCase):
    @staticmethod
    def records(n, offset, seed, same=False):
        rng = np.random.default_rng(seed)
        records = []
        for k in range(n):
            f2 = rng.uniform(.001, .5)
            f1 = f2 if same else rng.uniform(.001, .5)
            records.append({
                "candidate_id": str(offset + k), "physical_program_key": str(offset + k),
                "stage": "initial" if offset == 0 else "heldout",
                "used_for_learning": offset == 0,
                "eligible_damage": True,
                "features": [rng.uniform(.1, 1), rng.uniform(.1, 1), .1, f2],
                "instantaneous_voltage_dose": f1,
                "outcome_y": 1.7 * np.log1p(f2 / .1),
            })
        return records

    def test_ablation_scores_fresh_programs_without_mutation(self):
        train = self.records(40, 0, 17)
        heldout = self.records(12, 100, 18)
        original = copy.deepcopy((train, heldout))
        report = memory_ablation_check(train, heldout, {})
        self.assertEqual((train, heldout), original)
        self.assertEqual(report["n_unique_training_programs"], 40)
        self.assertGreater(report["mean_log_predictive_density_memory_minus_instantaneous"], .5)
        self.assertEqual(report["status"], "scored_on_heldout_programs")

    def test_identical_doses_produce_no_memory_evidence(self):
        train = self.records(20, 0, 13, same=True)
        heldout = self.records(8, 100, 15, same=True)
        report = memory_ablation_check(train, heldout, {})
        self.assertAlmostEqual(report["mean_log_predictive_density_memory_minus_instantaneous"], 0)
        self.assertEqual(report["status"], "indistinguishable_or_constant_doses")

    def test_overlap_and_duplicates_cannot_add_heldout_evidence(self):
        train = self.records(10, 0, 13)
        heldout = self.records(4, 100, 15)
        overlap = copy.deepcopy(train[0])
        overlap["stage"] = "heldout"
        overlap["used_for_learning"] = False
        heldout += [copy.deepcopy(heldout[0]), overlap]
        report = memory_ablation_check(train, heldout, {})
        self.assertEqual(report["n_unique_eligible_heldout_programs"], 4)
        self.assertEqual(report["excluded_training_overlap"], 1)
        self.assertEqual(report["excluded_heldout"]["duplicate"], 1)

    def test_campaigns_cannot_be_pooled(self):
        train = self.records(3, 0, 13)
        heldout = self.records(2, 100, 15)
        train[0]["campaign"] = "hold_seed42"
        heldout[0]["campaign"] = "hold_seed43"
        with self.assertRaises(ValueError):
            memory_ablation_check(train, heldout, {})

    def test_identical_observation_prefix_cannot_enter_heldout_under_new_suffix(self):
        train = self.records(10, 0, 33)
        heldout = self.records(4, 100, 34)
        train[0]["observation_key"] = "shared_prefix"
        heldout[0]["observation_key"] = "shared_prefix"
        report = memory_ablation_check(train, heldout, {})
        self.assertEqual(report["n_unique_eligible_heldout_programs"], 3)
        self.assertEqual(report["excluded_training_overlap"], 1)


if __name__ == "__main__":
    unittest.main()
