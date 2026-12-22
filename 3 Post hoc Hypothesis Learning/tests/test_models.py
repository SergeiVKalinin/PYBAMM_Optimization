"""Focused synthetic verification; these are not battery simulation results."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / "posthoc_models.py"
SPEC = importlib.util.spec_from_file_location("posthoc_models", MODULE)
models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(models)


def synthetic():
    rng = np.random.default_rng(52)
    n = 128
    command = rng.uniform(-1, 1, n)
    duration = 20 + 8 * command + rng.normal(0, .08, n)
    dose = rng.uniform(.1, 2., n)
    memory = rng.uniform(-1, 1, n)
    noise = rng.normal(size=n)
    frame = pd.DataFrame({
        "sample_id": [f"p{i}" for i in range(n)], "group_id": [f"g{i}" for i in range(n)],
        "grammar": np.repeat(["hold", "ramp", "lagrange", "fourier"], n // 4),
        "run_id": "synthetic_fixture", "seed": 42, "method": "GA", "target_reached": True,
        "within_diagnostic_window": True, "time_min": duration,
        "gross_mAh": 2 + .4 * duration + 7 * dose + rng.normal(0, .03, n),
        "peak_mAh": 2 + .4 * duration + 3 * dose + 8 * memory + rng.normal(0, .03, n),
        "dead_mAh": 0., "exposure_mAh_min": 0.,
        "base__duration_min": duration, "desc__dose": dose,
        "a__dose": dose, "a__noise": noise, "a__constant": 1.,
        "b__dose": dose, "b__square": dose ** 2,
        "c__dose_duplicate": dose, "c__memory": memory,
        "cmd__setting": command,
    })
    specs = [("base__duration_min", "baseline", "duration"),
             ("desc__dose", "descriptor", "dose"), ("a__dose", "A", "dose"),
             ("a__noise", "A", "noise"), ("a__constant", "A", "constant"),
             ("b__dose", "B", "linear"), ("b__square", "B", "square"),
             ("c__dose_duplicate", "C", "instantaneous_control"),
             ("c__memory", "C", "memory"), ("cmd__setting", "command", "command")]
    catalog = [dict(name=name, group=group, family=family, expression=name, units="fixture units",
                    exposure_baseline=name == "desc__dose") for name, group, family in specs]
    return frame, catalog


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.catalog = synthetic()
        cls.temp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temp.name)
        cls.result = models.fit_posthoc(cls.frame, cls.catalog, cls.out,
            {"targets": ["gross_mAh", "peak_mAh", "dead_mAh", "time_min"],
             "cohorts": ["all_target_reached"]})

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_planted_scalar_rule_selected(self):
        fits = self.result["tables"]["fitted_models"]
        fits = fits[(fits.target == "gross_mAh") & (fits.method == "A_declared")]
        self.assertEqual(len(fits), 4)
        self.assertTrue(fits.primary_term.eq("a__dose").all())
        scores = self.result["tables"]["paired_comparisons"]
        score = scores[(scores.target == "gross_mAh") & (scores.method == "A_declared") & (scores.baseline == "duration")].iloc[0]
        self.assertGreater(score.relative_improvement, .9)

    def test_temporal_increment_over_exposure(self):
        fits = self.result["tables"]["fitted_models"]
        fits = fits[(fits.target == "peak_mAh") & (fits.method == "C_temporal")]
        self.assertTrue(fits.primary_term.eq("c__memory").all())
        candidate = self.result["tables"]["candidate_scores"]
        dup = candidate[(candidate.target == "peak_mAh") & (candidate.feature == "c__dose_duplicate")]
        self.assertFalse(dup.supported.any())
        score = self.result["tables"]["paired_comparisons"]
        score = score[(score.target == "peak_mAh") & (score.method == "C_temporal") & (score.baseline == "exposure_ridge")].iloc[0]
        self.assertGreater(score.relative_improvement, .9)

    def test_constant_target_and_constant_features(self):
        status = self.result["tables"]["endpoint_support"]
        self.assertEqual(status[status.target == "dead_mAh"].iloc[0].status, "constant_endpoint")
        scores = self.result["tables"]["candidate_scores"]
        self.assertFalse(scores[scores.feature == "a__constant"].supported.any())

    def test_frozen_physical_coefficients_reproduce_predictions(self):
        fitted = json.loads((self.out / "frozen_models.json").read_text())
        predictions = self.result["tables"]["heldout_predictions"]
        table = self.frame.set_index("sample_id")
        for fit in fitted:
            actual = predictions[(predictions.target == fit["target"]) &
                                 (predictions.method == fit["method"]) & (predictions.fold == fit["fold"])]
            calculated = np.full(len(actual), fit["intercept"])
            for name, weight in fit["coefficients"].items():
                calculated += weight * table.loc[actual.sample_id, name].fillna(fit["imputation"][name]).to_numpy()
            np.testing.assert_allclose(calculated, actual.predicted.to_numpy(), rtol=1e-11, atol=1e-11)

    def test_time_models_are_command_only(self):
        fits = json.loads((self.out / "frozen_models.json").read_text())
        for fit in fits:
            if fit["target"] == "time_min":
                self.assertTrue(all(name.startswith("cmd__") for name in fit["coefficients"]))
        metrics = self.result["tables"]["metrics"]
        command_mae = metrics[(metrics.target == "time_min") & (metrics.method == "command_ridge")].iloc[0].MAE
        self.assertLess(command_mae, .15)

    def test_equivalent_groups_purged(self):
        frame = self.frame.copy()
        frame.loc[32, "group_id"] = frame.loc[0, "group_id"]
        for fold in models.grouped_folds(frame):
            tr = set(frame.iloc[fold["train"]].group_id)
            te = set(frame.iloc[fold["test"]].group_id)
            self.assertFalse(tr & te)

    def test_shared_controls_training_only(self):
        frame = self.frame.copy()
        frame.loc[:4, "grammar"] = "shared"
        for fold in models.grouped_folds(frame):
            self.assertFalse(frame.iloc[fold["test"]].grammar.eq("shared").any())
            self.assertTrue(set(range(5)).issubset(set(fold["train"])))

    def test_campaign_holdout_preferred(self):
        frame = self.frame.copy()
        frame["seed"] = np.repeat([1, 2, 3, 4], 32)
        frame.loc[:3, "seed"] = -1
        for fold in models.grouped_folds(frame):
            self.assertEqual(fold["kind"], "campaign")
            self.assertFalse(frame.iloc[fold["test"]].seed.eq(-1).any())

    def test_changed_outer_test_outcomes_do_not_change_its_fit(self):
        changed = self.frame.copy()
        changed.loc[changed.grammar.eq("hold"), "gross_mAh"] += 100000
        with tempfile.TemporaryDirectory() as temp:
            result = models.fit_posthoc(changed, self.catalog, temp,
                {"targets": ["gross_mAh"], "cohorts": ["all_target_reached"]})
        original = self.result["tables"]["coefficients"]
        original = original[(original.target == "gross_mAh") & original.fold.eq("grammar:hold")].reset_index(drop=True)
        fresh = result["tables"]["coefficients"]
        fresh = fresh[fresh.fold.eq("grammar:hold")].reset_index(drop=True)
        pd.testing.assert_frame_equal(original, fresh)

    def test_empty_and_single_grammar_archives_are_honest(self):
        with tempfile.TemporaryDirectory() as temp:
            result = models.fit_posthoc(pd.DataFrame(), [], temp)
            self.assertEqual(result["status"], "insufficient_data")
            self.assertTrue((Path(temp) / "heldout_predictions.csv").exists())
        with tempfile.TemporaryDirectory() as temp:
            frame = self.frame.copy(); frame["grammar"] = "hold"
            result = models.fit_posthoc(frame, self.catalog, temp,
                {"targets": ["gross_mAh"], "cohorts": ["all_target_reached"]})
            self.assertEqual(result["status"], "insufficient_data")
            self.assertIn("no_independent", result["tables"]["fold_coverage"].iloc[0].status)


if __name__ == "__main__":
    unittest.main(verbosity=2)
