"""V7 parameter-aware DKL and acquisition integration contracts.

These fixtures test waveform search and parameter-channel semantics without
running PyBaMM. Scientific parameter-posterior tests are separate.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ah_features import known_current_gate
from ah_search import fit_response_dkl, _design_scores, _design_row_fields, propose_informative
from ah_hypotheses import categorical_entropy


def config_fixture():
    return {
        "functional_parameters": {"enabled": True},
        "experiment": {"probe_duration_s": 600., "current_ref_A": 5.,
                       "time_ref_s": 600., "threshold": 1., "charge_gate_Ah": 1.5,
                       "readout_times_s": [150., 300., 450., 600.]},
        "grammar": {"max_segments": 4, "min_duration_s": 60., "max_duration_s": 600.,
                    "max_horizon_s": 600., "current_bounds_A": [-15., 0.],
                    "voltage_bounds_V": [3.4, 4.2]},
        "search": {"dkl_min_train": 4, "dkl_steps": 4, "dkl_hidden": 12, "dkl_latent": 3,
                   "dkl_lr": .01, "response_moment_samples": 32,
                   "population_size": 6, "ga_generations": 1,
                   "batch_size": 1, "response_draws": 2, "info_samples": 16,
                   "design_epsilon": .2, "finalist_count": 2,
                   "finalist_info_samples": 32, "finalist_response_draws": 3},
    }


def constant_current(j=12., readout=600.):
    return {"grammar": "hold", "segments": [{"mode": "I", "duration_s": 600., "coeff": [-j]}],
            "observation_time_s": readout}


GRID = {"grid_id": "parameter-search-fixture", "nodes_per_hypothesis": 4,
        "parameters": {"charge_gated": {"arrays_by_name": {"charge_gate_Ah": np.array([.25, .75, 1.25, 2.])}}}}
INDICES = np.array([[0, 0, 2], [1, 1, 3], [0, 2, 2], [3, 1, 3]])


@contextmanager
def fixture_grid_module():
    # Replace only this module key. Restoring all of sys.modules would unload
    # Torch extensions imported during fitting, which cannot be reinitialized.
    previous = sys.modules.get("ah_parameters")
    sys.modules["ah_parameters"] = SimpleNamespace(parameter_grid=lambda c: GRID)
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("ah_parameters", None)
        else:
            sys.modules["ah_parameters"] = previous


def training_records(config):
    records = []
    for j in [3., 5., 7., 9., 11., 13.]:
        p = constant_current(j)
        features = np.array([.02*j*j, .1*j, known_current_gate(p, config), .01*j])
        parameter_features = np.stack([features[h]*(.5+np.arange(4)/3.) for h in range(4)])
        for k, gate in enumerate(GRID["parameters"]["charge_gated"]["arrays_by_name"]["charge_gate_Ah"]):
            cfg = copy.deepcopy(config); cfg["experiment"]["charge_gate_Ah"] = float(gate)
            parameter_features[2, k] = known_current_gate(p, cfg)
        records.append(dict(protocol=p, completed=True, eligible_damage=True,
                            features=features.tolist(), parameter_features=parameter_features,
                            parameter_grid_id=GRID["grid_id"], observation_time_s=600.))
    return records


class ParameterResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = config_fixture()
        cls.records = training_records(cls.config)
        with fixture_grid_module():
            cls.response = fit_response_dkl(cls.records, cls.config, 17, parameter_design=INDICES)

    def test_repeated_nodes_share_one_channel_and_exact_same_draw(self):
        response = self.response
        self.assertEqual(response.output_dimension, 12)  # Four references + eight unique (h,node) pairs.
        self.assertEqual(response.diagnostics["unique_parameter_output_channels"], 8)
        draws = response.sample_parameter_features([constant_current()], 11, np.random.default_rng(5))
        self.assertEqual(draws.shape, (1, 11, 4, 3))
        np.testing.assert_array_equal(draws[:, :, 0, 0], draws[:, :, 0, 1])
        np.testing.assert_array_equal(draws[:, :, 1, 0], draws[:, :, 1, 1])
        np.testing.assert_array_equal(draws[:, :, 3, 0], draws[:, :, 3, 2])
        self.assertGreater(response.diagnostics["encoder_parameter_change_l2"], 1e-4)
        self.assertEqual(response.sample_features([constant_current()], 5, np.random.default_rng(4)).shape, (1, 5, 4))

    def test_command_gate_override_uses_each_learned_threshold_and_readout(self):
        programs = [constant_current(12., 600.), constant_current(12., 300.)]
        response = self.response
        draws = response.sample_parameter_features(programs, 7, np.random.default_rng(21))
        for i, p in enumerate(programs):
            for k, node in enumerate(INDICES[2]):
                gate = GRID["parameters"]["charge_gated"]["arrays_by_name"]["charge_gate_Ah"][node]
                stop = p["observation_time_s"]
                expected = (12./5.)**2 * max(stop - 3600.*gate/12., 0.)/3600.
                np.testing.assert_allclose(draws[i, :, 2, k], expected, rtol=2e-12, atol=1e-13)
        self.assertGreater(draws[0, 0, 2, 0], draws[0, 0, 2, 1])
        self.assertEqual(draws[1, 0, 2, 1], 0.)
        reference = response.sample_features(programs, 7, np.random.default_rng(21))
        np.testing.assert_allclose(reference[0, :, 2], .24, atol=1e-13)
        voltage = {"grammar": "hold", "segments": [{"mode": "V", "duration_s": 600., "coeff": [3.9]}],
                   "observation_time_s": 600.}
        self.assertIsNone(response._exact_parameter_gates([voltage])[0])

    def test_missing_or_mismatched_parameter_data_fails_instead_of_frozen_fallback(self):
        with self.assertRaisesRegex(ValueError, "requires the current"):
            fit_response_dkl(self.records, self.config, 4)
        bad = copy.deepcopy(self.records); bad[0].pop("parameter_features")
        with fixture_grid_module():
            with self.assertRaisesRegex(ValueError, "parameter-feature tensor"):
                fit_response_dkl(bad, self.config, 4, parameter_design=INDICES)
            bad = copy.deepcopy(self.records); bad[0]["parameter_grid_id"] = "wrong-grid"
            with self.assertRaisesRegex(ValueError, "different parameter grid"):
                fit_response_dkl(bad, self.config, 4, parameter_design=INDICES)


class SpyParameterBank:
    """Records tensors reaching information integration, keeping search deterministic."""
    def __init__(self):
        self.design_indices = INDICES.copy()
        self.grid_id = GRID["grid_id"]
        self.weights = np.array([.1, .7, .1, .1])
        self.received = []

    def design_weights(self, epsilon):
        return (1-epsilon)*self.weights + epsilon/4.

    def information_gain(self, F, rng, n_samples, design_weights, return_details):
        F = np.asarray(F)
        if F.ndim != 3 or F.shape[1:] != (4, 3):
            raise AssertionError("Search collapsed parameter nodes before information integration")
        self.received.append(F.copy())
        info = .1 + .1*np.tanh(np.var(F, axis=(1, 2)))
        contributions = info[:, None]*np.asarray(design_weights)[None, :]
        return dict(information_nats=info, raw_information_nats=info,
                    per_hypothesis_contributions_nats=contributions,
                    scientific_weights=self.weights.tolist(), design_weights=np.asarray(design_weights).tolist(),
                    scientific_entropy_nats=categorical_entropy(self.weights),
                    design_entropy_nats=categorical_entropy(design_weights),
                    sample_counts=[n_samples//4]*4, n_samples_requested=n_samples, n_samples_used=n_samples)


class StubParameterResponse:
    parameter_design_indices = INDICES.copy()
    parameter_grid_id = GRID["grid_id"]
    _last_projection_fraction = 0.

    def predict(self, programs):
        return np.full((len(programs), 4), .01), np.full((len(programs), 4), .02)

    def sample_features(self, *args):
        raise AssertionError("A parameter-aware acquisition used frozen-reference features")

    def sample_parameter_features(self, programs, n_draws, rng):
        values = np.arange(12, dtype=float).reshape(4, 3)/10.
        magnitude = np.array([p["observation_time_s"]/600. for p in programs])
        return np.broadcast_to(magnitude[:, None, None, None] * values[None, None, :, :],
                               (len(programs), n_draws, 4, 3)).copy()

    def valid_probability(self, programs):
        return np.full(len(programs), .95)

    def novelty(self, programs):
        return np.array([.1+p["observation_time_s"]/600. for p in programs])


class ParameterAcquisitionTests(unittest.TestCase):
    def test_full_node_tensor_reaches_only_active_epsilon_acquisition(self):
        bank = SpyParameterBank(); response = StubParameterResponse(); cfg = config_fixture()
        scored = _design_scores([constant_current()], response, bank, cfg,
                                information_seed=1, response_seed=2)
        self.assertEqual(len(bank.received), 1)
        self.assertEqual(bank.received[0].shape, (2, 4, 3))
        fields = _design_row_fields(scored, 0)
        self.assertTrue(fields["functional_parameter_marginalization"])
        self.assertEqual(fields["parameter_design_indices"], INDICES.tolist())
        self.assertEqual(fields["parameter_grid_id"], GRID["grid_id"])
        self.assertEqual(fields["predicted_features"], [.01]*4)
        self.assertNotEqual(fields["predicted_parameter_average_features"], fields["predicted_features"])
        self.assertAlmostEqual(fields["acquisition"], .95*fields["expected_information_nats"])
        np.testing.assert_allclose(fields["design_weights_before"], .8*bank.weights+.05)
        self.assertFalse(any("counterfactual" in key for key in fields))
        json.dumps(fields, allow_nan=False)

    def test_mismatched_design_nodes_are_rejected(self):
        bank = SpyParameterBank(); bank.design_indices[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "same parameter nodes"):
            _design_scores([constant_current()], StubParameterResponse(), bank, config_fixture(),
                           information_seed=1, response_seed=2)

    def test_ga_and_finalists_preserve_parameter_context(self):
        bank = SpyParameterBank(); before = bank.weights.copy()
        _, rows = propose_informative([], set(), StubParameterResponse(), bank, "hold", config_fixture(), 42, 1)
        winners = [row for row in rows if row["selected"]]
        self.assertEqual(len(winners), 1)
        self.assertTrue(winners[0]["finalist_reranked"])
        self.assertTrue(all(row["functional_parameter_marginalization"] for row in rows))
        self.assertTrue(all(row["parameter_design_indices"] == INDICES.tolist() for row in rows))
        self.assertEqual(winners[0]["information_samples_requested"], 32)
        np.testing.assert_array_equal(bank.weights, before)
        json.dumps(rows, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)


