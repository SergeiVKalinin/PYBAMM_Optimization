"""Numerical and causal checks for the manuscript-informed electrical features."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ah_features import (
    FEATURE_NAMES, charge_gated_dose, diagnostic_prefixes,
    extract_hypothesis_features, manuscript_rates, prefix_trace,
    voltage_memory_doses, known_current_gate,
)


def trace(t=(0., 150., 300., 450., 600.), current=-10., voltage=4.1):
    t = np.asarray(t, float)
    return {"t_s": t, "I_A": np.full(len(t), current),
            "V_V": np.full(len(t), voltage), "gross_mAh": t / 10.,
            "dead_mAh": t / 1000.}


class ElectricalFeatures(unittest.TestCase):
    @staticmethod
    def command_config():
        return {"experiment":{"probe_duration_s":600.,"charge_gate_Ah":1.5,"current_ref_A":5.},
                "grammar":{"min_duration_s":1.,"max_duration_s":600.,"max_horizon_s":600.,
                           "max_segments":8,"current_bounds_A":[-15.,0.],"voltage_bounds_V":[3.4,4.2],
                           "lagrange_degree":3,"fourier_harmonics":2}}

    def test_known_gate_constant_and_declared_readout(self):
        cfg = self.command_config()
        program = {"grammar":"hold","segments":[{"mode":"I","duration_s":600.,"coeff":[-15.]}]}
        self.assertAlmostEqual(known_current_gate(program,cfg), .6, places=12)
        program["observation_time_s"] = 300.
        self.assertEqual(known_current_gate(program,cfg), 0.)
        program["observation_time_s"] = 450.
        self.assertAlmostEqual(known_current_gate(program,cfg), 9.*90./3600., places=12)

    def test_known_gate_multisegment_jump_and_underthreshold(self):
        cfg = self.command_config()
        program = {"grammar":"hold","segments":[
            {"mode":"I","duration_s":300.,"coeff":[-15.]},
            {"mode":"I","duration_s":300.,"coeff":[-5.]}]}
        self.assertAlmostEqual(known_current_gate(program,cfg), 120./3600., places=12)
        program["segments"][0]["coeff"] = [-5.]
        self.assertEqual(known_current_gate(program,cfg), 0.)

    def test_known_gate_rejects_unknown_or_reverse_current(self):
        cfg = self.command_config()
        voltage = {"grammar":"hold","segments":[{"mode":"V","duration_s":600.,"coeff":[4.1]}]}
        self.assertIsNone(known_current_gate(voltage,cfg))
        cfg["grammar"]["current_bounds_A"] = [-15.,15.]
        reversal = {"grammar":"ramp","segments":[{"mode":"I","duration_s":600.,"coeff":[-10.,10.]}]}
        self.assertIsNone(known_current_gate(reversal,cfg))

    def test_known_gate_polynomial_and_fourier_match_dense_response(self):
        from ah_grammar import segment_value, chebyshev_nodes
        cfg = self.command_config()
        nodes = chebyshev_nodes(3)
        cases = [
            ("lagrange", (-13.+3.*nodes-2.*nodes**2).tolist()),
            ("fourier", [-12.,-12.,1.,.5,-.4,.2]),
        ]
        for family, coefficients in cases:
            with self.subTest(grammar=family):
                segment = {"mode":"I","duration_s":600.,"coeff":coefficients}
                program = {"grammar":family,"segments":[segment],"observation_time_s":575.}
                score = known_current_gate(program,cfg)
                self.assertIsNotNone(score)
                t = np.linspace(0.,575.,20001)
                observed = charge_gated_dose(t,segment_value(segment,family,t/600.))[0]
                self.assertAlmostEqual(score,observed,places=8)

    def test_frozen_rates_have_declared_scaling_and_sign_symmetry(self):
        r1 = manuscript_rates(4.1, -5.)
        r2 = manuscript_rates(4.1, -10.)
        np.testing.assert_allclose(r2, [2*r1[0], 4*r1[1]], rtol=1e-13)
        np.testing.assert_allclose(manuscript_rates(4.1, 5.), r1, rtol=0., atol=0.)
        self.assertEqual(float(manuscript_rates(3.9, -5.)[0]), 0.)
        self.assertEqual(float(manuscript_rates(4.0286224, -5.)[1]), 0.)

    def test_charge_gate_locates_transition_inside_coarse_sample(self):
        value, q = charge_gated_dose([0., 600.], [-15., -15.])
        self.assertAlmostEqual(value, 0.6, places=13)
        self.assertAlmostEqual(q[-1], 2.5, places=13)

    def test_duplicate_current_jump_has_no_spurious_exposure(self):
        t = [0., 300., 300., 600.]
        i = [-15., -15., -5., -5.]
        value, q = charge_gated_dose(t, i)
        self.assertAlmostEqual(q[-1], 5./3., places=13)
        self.assertAlmostEqual(value, 120./3600., places=13)
        self.assertAlmostEqual(q[1], q[2], places=14)

    def test_reverse_current_can_turn_off_charge_gate(self):
        # Net charge rises from 0 to 2 Ah, decreases to 1 Ah, then charges again.
        t = np.array([0., 480., 480., 720., 720., 960.])
        i = np.array([-15., -15., 15., 15., -15., -15.])
        value, q = charge_gated_dose(t, i)
        self.assertAlmostEqual(q[-1], 2., places=13)
        # 120 s above the gate in each charging interval. Reverse current adds
        # no positive-current dose despite crossing the gate while discharging.
        self.assertAlmostEqual(value, 9.*240./3600., places=13)

    def test_memory_constant_input_matches_closed_form(self):
        tau, duration = 240., 600.
        f1, f2, state = voltage_memory_doses([0., duration], [4.2, 4.2], tau_s=tau)
        self.assertAlmostEqual(f1, duration/3600., places=13)
        self.assertAlmostEqual(f2, (duration-tau*(1-np.exp(-duration/tau)))/3600., places=13)
        self.assertAlmostEqual(state[-1], 1-np.exp(-duration/tau), places=13)

    def test_memory_state_survives_command_jumps_and_decays_during_rest(self):
        t = [0., 120., 120., 360.]
        v = [4.2, 4.2, 3.8, 3.8]
        f1, f2, state = voltage_memory_doses(t, v)
        self.assertAlmostEqual(state[1], state[2], places=14)
        self.assertAlmostEqual(state[-1], (1-np.exp(-.5))*np.exp(-1.), places=13)
        self.assertAlmostEqual(f1, 120/3600., places=13)
        self.assertGreater(f2, 0.)

    def test_spacing_changes_memory_at_equal_instantaneous_dose(self):
        # Two 100 s pulses. The closer pair has greater overlap of memory.
        near_t = [0.,100.,100.,200.,200.,300.,300.,600.]
        far_t = [0.,100.,100.,400.,400.,500.,500.,600.]
        v = [4.2,4.2,3.8,3.8,4.2,4.2,3.8,3.8]
        near = voltage_memory_doses(near_t, v)
        far = voltage_memory_doses(far_t, v)
        self.assertAlmostEqual(near[0], far[0], places=14)
        self.assertGreater(near[1], far[1])

    def test_prefix_response_and_features_use_only_past_electrical_samples(self):
        original = trace()
        changed = {key: np.array(value, copy=True) for key,value in original.items()}
        changed["V_V"][3:] = 4.2
        changed["I_A"][3:] = -15.
        a = extract_hypothesis_features(original, observation_time_s=300.)
        b = extract_hypothesis_features(changed, observation_time_s=300.)
        np.testing.assert_array_equal(a["features"], b["features"])
        self.assertEqual(a["gross_observation_mAh"], 30.)
        self.assertEqual(tuple(a["feature_names"]), FEATURE_NAMES)
        middle = extract_hypothesis_features(original, observation_time_s=225.)
        self.assertEqual(middle["gross_observation_mAh"], 22.5)

    def test_simulator_labels_do_not_enter_electrical_predictors(self):
        a = trace()
        b = {key: np.array(value, copy=True) for key,value in a.items()}
        b["gross_mAh"] *= 1000
        b["dead_mAh"] *= 1000
        np.testing.assert_array_equal(extract_hypothesis_features(a)["features"],
                                      extract_hypothesis_features(b)["features"])

    def test_cumulative_scores_start_at_zero_and_are_monotone(self):
        a = trace(current=-15., voltage=4.2)
        rows = [extract_hypothesis_features(a, observation_time_s=t) for t in a["t_s"]]
        features = np.array([row["features"] for row in rows])
        np.testing.assert_array_equal(features[0], np.zeros(4))
        self.assertTrue(np.all(np.diff(features,axis=0) >= -1e-13))
        # Frozen endpoint calibrations intentionally retain their nonzero
        # zero-exposure intercepts; they are never relabeled as causal rates.
        self.assertGreater(rows[0]["frozen_predictions_mAh"]["charge_gated"], 0)
        self.assertGreater(rows[0]["frozen_predictions_mAh"]["memory"], 0)

    def test_prefix_beyond_physical_trace_is_rejected(self):
        with self.assertRaises(ValueError):
            prefix_trace(trace(), 601.)
        rows = diagnostic_prefixes(trace(t=[0.,150.,300.]))
        self.assertEqual([row["observation_time_s"] for row in rows], [150.,300.])
        self.assertTrue(all("not_an_independent" in row["role"] for row in rows))


if __name__ == "__main__":
    unittest.main()
