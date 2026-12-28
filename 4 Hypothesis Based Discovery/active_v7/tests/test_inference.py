"""Inference/design separation and sequential selection contract tests.

These use synthetic responses only. No PyBaMM solve, network, or publication.
Run with: python -m unittest discover -s tests -p test_inference.py
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ah_hypotheses import (
    HypothesisBank, categorical_entropy, stable_log_normalize,
    _stratified_sample_counts,
)
from ah_grammar import physical_program_key
from ah_search import propose_informative, _operation_metadata


class GaussianToyBank(HypothesisBank):
    """Known densities isolate mixture mathematics from calibration fitting."""
    def __init__(self, means, sd=.1, scientific=(1., 0., 0., 0.)):
        super().__init__({"search": {"design_epsilon": .2}})
        self.means = np.asarray(means, float)
        self.sd = float(sd)
        self.weights = np.asarray(scientific, float)
        self.log_weights = np.full(4, -np.inf)
        mask = self.weights > 0
        self.log_weights[mask] = np.log(self.weights[mask])
        self.log_weights = stable_log_normalize(self.log_weights)

    def _sample_one_model(self, F, h, n_samples, rng):
        return np.full((len(F), n_samples), self.means[h]) + self.sd*rng.standard_normal(n_samples)

    def _log_predictive_many(self, F, values):
        return norm.logpdf(values[:, None, :], loc=self.means[None, :, None], scale=self.sd)


class ConditionalToyBank(GaussianToyBank):
    """F reveals a sign ambiguity hidden by marginalizing F before observing it."""
    def _means(self, F):
        sign = np.where(F[:, 0] > .5, 1., -1.)
        return sign[:, None] * np.array([-1., 1., -1., 1.])[None, :]

    def _sample_one_model(self, F, h, n_samples, rng):
        return self._means(F)[:, h, None] + self.sd*rng.standard_normal(n_samples)

    def _log_predictive_many(self, F, values):
        return norm.logpdf(values[:, None, :], loc=self._means(F)[:, :, None], scale=self.sd)


def fit_example(epsilon=.2, true_index=1):
    rng = np.random.default_rng(143)
    scales = np.array([1., 1., .1, .1])
    F = rng.uniform(.2, 3., size=(48, 4))*scales
    y = 1.2*np.log1p(F[:, true_index]/scales[true_index]) + rng.normal(0., .02, len(F))
    bank = HypothesisBank({"search": {"design_epsilon": epsilon}}).fit(F, y)
    return bank, F, y


class InferenceTests(unittest.TestCase):
    def test_design_floor_endpoints_and_no_mutation(self):
        bank, _, _ = fit_example()
        before = copy.deepcopy(bank.snapshot())
        np.testing.assert_allclose(bank.design_weights(0), bank.weights, rtol=1e-14, atol=1e-16)
        np.testing.assert_allclose(bank.design_weights(1), [.25]*4)
        q = bank.design_weights(.2)
        self.assertAlmostEqual(float(q.sum()), 1.)
        self.assertTrue(np.all(q >= .05))
        self.assertGreater(q[1], .84)
        self.assertEqual(before, bank.snapshot())
        self.assertLess(bank.snapshot()["scientific_entropy_nats"], 1e-8)
        self.assertGreater(bank.snapshot()["design_entropy_nats"], .58)
        for bad in (-.01, 1.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                bank.design_weights(bad)

    def test_identical_predictive_laws_have_zero_information(self):
        bank = GaussianToyBank([0., 0., 0., 0.])
        before_p = bank.weights.copy()
        details = bank.information_gain(
            np.zeros((3, 4)), np.random.default_rng(3), n_samples=48,
            design_weights=bank.design_weights(.2), return_details=True)
        np.testing.assert_array_equal(details["information_nats"], np.zeros(3))
        self.assertEqual(sum(details["sample_counts"]), 48)
        self.assertEqual(details["n_samples_used"], 48)
        np.testing.assert_array_equal(before_p, bank.weights)

    def test_separated_laws_reach_design_not_scientific_entropy(self):
        bank = GaussianToyBank([-30., -10., 10., 30.])
        q = bank.design_weights(.2)
        details = bank.information_gain(
            np.zeros((2, 4)), np.random.default_rng(4), n_samples=96,
            design_weights=q, return_details=True)
        np.testing.assert_allclose(details["information_nats"], categorical_entropy(q), atol=1e-12)
        self.assertAlmostEqual(categorical_entropy(q), .5875009311062073, places=12)
        self.assertEqual(details["scientific_entropy_nats"], 0.)
        self.assertTrue(all(n >= 4 for n in details["sample_counts"]))
        np.testing.assert_allclose(
            np.sum(details["per_hypothesis_contributions_nats"], axis=1)
            + details["clipping_delta_nats"], details["information_nats"])
        # The q-posterior after a fully revealing observation is a point mass.
        # Smoothing that point mass again would leave H(q), incorrectly giving 0.
        self.assertGreater(float(details["information_nats"][0]), .58)

    def test_epsilon_zero_collapsed_control_and_unchanged_science(self):
        bank = GaussianToyBank([-30., -10., 10., 30.])
        before = copy.deepcopy(bank.snapshot())
        control = bank.information_gain(
            np.zeros((1, 4)), np.random.default_rng(4), n_samples=48,
            design_weights=bank.design_weights(0), return_details=True)
        self.assertEqual(control["information_nats"][0], 0.)
        self.assertEqual(control["n_samples_used"], 0)
        np.testing.assert_array_equal(
            bank.information_gain(np.zeros((1, 4)), n_samples=48),
            control["information_nats"])
        self.assertEqual(before, bank.snapshot())
        with self.assertRaises(ValueError):
            bank.information_gain(np.zeros((1, 4)), focus="c008")

    def test_feature_conditioning_is_not_damage_only_marginalization(self):
        bank = ConditionalToyBank([0., 0., 0., 0.], scientific=(.25, .25, .25, .25))
        F = np.array([[0., 0., 0., 0.], [1., 0., 0., 0.]])
        value = bank.information_gain(F, n_samples=96, design_weights=np.full(4, .25))
        np.testing.assert_allclose(value, math.log(2.), atol=1e-10)
        grid = np.linspace(-2., 2., 200)
        # Each hypothesis has the same unconditional half-N(-1)+half-N(+1).
        marginal = logsumexp(
            bank._log_predictive_many(F, np.tile(grid, (2, 1))), axis=0) - math.log(2.)
        np.testing.assert_allclose(marginal, np.tile(marginal[0], (4, 1)), atol=1e-12)

    def test_exact_total_sampling_and_invalid_design_vectors(self):
        for total in (4, 48, 96, 384):
            for weights in ([.25]*4, [.85, .05, .05, .05], [1., 0., 0., 0.],
                            [1.-3e-10, 1e-10, 1e-10, 1e-10]):
                counts = _stratified_sample_counts(weights, total)
                self.assertEqual(int(counts.sum()), total)
                self.assertTrue(np.all(counts[np.asarray(weights) > 0] > 0))
        bank = HypothesisBank()
        for weights in ([0.]*4, [-1., 1., 1., 1.], [np.nan, 1., 1., 1.], [1., 1.]):
            with self.assertRaises(ValueError):
                bank.information_gain(np.ones((1, 4)), design_weights=weights)

    def test_actual_evidence_updates_all_models_independently_of_design(self):
        bank, F, y = fit_example()
        prior = HypothesisBank().fit(F[:-1], y[:-1])
        lp = prior.log_predictive(F[-1:], y[-1:])[0]
        np.testing.assert_allclose(bank.log_evidence-prior.log_evidence, lp, atol=1e-11)
        np.testing.assert_allclose(
            bank.log_weights, stable_log_normalize(prior.log_weights+lp), atol=1e-11)
        for before, after in zip(prior.models, bank.models):
            self.assertAlmostEqual(after["a"]-before["a"], .5)
        for epsilon in (0., .2, 1.):
            alternative = HypothesisBank({"search": {"design_epsilon": epsilon}}).fit(F, y)
            np.testing.assert_array_equal(alternative.log_evidence, bank.log_evidence)
            np.testing.assert_array_equal(alternative.weights, bank.weights)
            alternative.fit(F, y)
            np.testing.assert_array_equal(alternative.log_evidence, bank.log_evidence)

    def test_stable_normalization_retains_small_leading_correction(self):
        old = stable_log_normalize(np.array([0., -50., -70., -80.]))
        new = stable_log_normalize(np.array([0., -51., -71., -81.]))
        self.assertLess(old[0], 0.)
        kl = math.fsum((np.exp(new)*(new-old)).tolist())
        self.assertGreaterEqual(kl, 0.)

    def test_each_planted_hypothesis_can_be_identified(self):
        rng = np.random.default_rng(817)
        scales = np.array([1., 1., .1, .1])
        testF = rng.uniform(.2, 3., (20, 4))*scales
        for h in range(4):
            bank, _, _ = fit_example(true_index=h)
            test_y = 1.2*np.log1p(testF[:, h]/scales[h])
            mean, _ = bank.predict(testF)
            self.assertGreater(bank.weights[h], .95)
            self.assertLess(float(np.sqrt(np.mean((mean[:, h]-test_y)**2))), .1)

    def test_relative_winner_can_fail_all_model_adequacy(self):
        bank, _, _ = fit_example(true_index=1)
        self.assertGreater(bank.weights[1], .95)
        # A missing regime-dependent background produces damage at zero features.
        F = np.zeros((12, 4)); y = np.full(12, 2.)
        before = bank.weights.copy()
        checks = bank.predictive_check(F, y, n_samples=128, rng=np.random.default_rng(2))
        self.assertTrue(all(c["rmse_transformed_damage"] > .5 for c in checks.values()))
        np.testing.assert_array_equal(bank.weights, before)


class StubResponse:
    """Deterministic forecast surface for search-contract tests, not physics."""
    _last_projection_fraction = 0.
    @staticmethod
    def _means(programs):
        out = []
        for p in programs:
            stop = float(p["observation_time_s"])
            level = sum(abs(s["coeff"][0])*s["duration_s"]/600. for s in p["segments"])
            z = .05+level*stop/600.
            out.append([.15+z/5., .1+z*z/10., .01+z/50., .02+np.sin(z)**2/10.])
        return np.array(out)
    def predict(self, programs):
        mean = self._means(programs)
        return mean, np.full_like(mean, .01)
    def sample_features(self, programs, n_draws, rng):
        means = self._means(programs)
        return np.maximum(means[:, None, :]+.005*rng.normal(size=(1, n_draws, 4)), 0.)
    def valid_probability(self, programs):
        return np.full(len(programs), .95)
    def novelty(self, programs):
        return .1+np.sqrt(np.square(self._means(programs)).sum(1))
    def latent(self, programs):
        return self._means(programs)[:, :2]


def search_fixture():
    return {
        "experiment": {"probe_duration_s": 600., "readout_times_s": [150., 300., 450., 600.],
                       "current_ref_A": 5., "charge_gate_Ah": 1.5},
        "grammar": {"max_segments": 4, "min_duration_s": 60., "max_duration_s": 600.,
                    "max_horizon_s": 600., "current_bounds_A": [-15., 0.],
                    "voltage_bounds_V": [3.4, 4.2]},
        "search": {"population_size": 8, "ga_generations": 1, "batch_size": 1,
                   "response_draws": 2, "info_samples": 16, "design_epsilon": .2,
                   "finalist_count": 3, "finalist_info_samples": 32,
                   "finalist_response_draws": 3, "archive_seed_fraction": .25}}


class SearchContractTests(unittest.TestCase):
    def test_generation_checkpoint_hook_does_not_change_selection_or_rng(self):
        config = search_fixture(); bank, _, _ = fit_example()
        first, rows = propose_informative([], set(), StubResponse(), bank, "hold", config, 31, 1)
        callbacks = []
        second, other_rows = propose_informative([], set(), StubResponse(), bank, "hold", config, 31, 1,
                                                on_generation=callbacks.append)
        self.assertEqual(first, second)
        self.assertEqual(rows, other_rows)
        self.assertEqual([r["ga_generation"] for r in callbacks], [0, 1])
        self.assertEqual(callbacks[-1]["candidate_count"], len(rows))
        self.assertFalse(any("counterfactual" in key for row in rows for key in row))

    def test_inner_ga_scores_current_design_and_audits_finalists(self):
        config = search_fixture(); bank, _, _ = fit_example()
        archived = {"grammar": "hold", "segments": [
            {"mode": "I", "duration_s": 600., "coeff": [-3.]}],
            "observation_time_s": 300.}
        blocked = {physical_program_key(archived)}
        before = copy.deepcopy(bank.snapshot())
        selected, rows = propose_informative(
            [archived], blocked, StubResponse(), bank, "hold", config, 31, 1)
        self.assertEqual(len(selected), 1)
        winners = [r for r in rows if r["selected"]]
        self.assertEqual(len(winners), 1)
        chosen = winners[0]
        self.assertNotIn(physical_program_key(selected[0]), blocked)
        self.assertTrue(chosen["finalist_reranked"])
        self.assertEqual(chosen["information_samples_requested"], 32)
        self.assertEqual(sum(chosen["information_sample_counts"]), 32)
        self.assertEqual(chosen["finalist_rank"], 1)
        self.assertGreaterEqual(chosen["screening_pool_rank"], 1)
        self.assertNotIn("counterfactual_pool_ranks", chosen)
        self.assertEqual(len([r for r in rows if r["finalist_reranked"]]), 3)
        self.assertTrue(all(r["physical_program_key"] not in blocked for r in rows))
        self.assertTrue(all(r["design_weights_before"][0] >= .05-1e-15 for r in rows))
        screening_seed = 31+500003*1+29
        self.assertEqual(chosen["information_mc_seed"], screening_seed+900000007)
        self.assertNotEqual(chosen["information_mc_seed"], screening_seed)
        self.assertAlmostEqual(
            sum(chosen["design_information_contributions"].values())
            + chosen["information_clipping_delta_nats"],
            chosen["expected_design_information_nats"])
        self.assertEqual(before, bank.snapshot())
        json.dumps(rows, allow_nan=False)

    def test_operation_metadata_preserves_each_repair(self):
        combined = _operation_metadata(
            {"operator": "crossover_block", "operator_events": [{"operator": "crossover_block"}],
             "duration_repair": {"source": "crossover"}, "duration_bounds_applied": True,
             "approximation_rmse": .1},
            {"operator": "levels", "operator_events": [{"operator": "levels"}],
             "duration_repair": {"source": "mutation"}, "duration_bounds_applied": False,
             "approximation_rmse": 0.})
        self.assertEqual(len(combined["operator_events"]), 2)
        self.assertEqual([r["source"] for r in combined["duration_repairs"]], ["crossover", "mutation"])
        self.assertTrue(combined["duration_bounds_applied"])
        self.assertEqual(combined["approximation_rmse"], .1)


if __name__ == "__main__":
    unittest.main(verbosity=2)


