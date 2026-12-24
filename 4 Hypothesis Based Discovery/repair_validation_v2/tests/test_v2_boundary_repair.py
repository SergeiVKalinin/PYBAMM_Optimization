"""Regressions for an evolved probe ending one floating-point ULP below 600 s.

The exact FULL round-3 proposal is retained below.  The scientific readout is
600 s; accepting binary summation roundoff must neither change the waveform nor
turn a physically terminated probe into an eligible damage observation.
"""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ah_actions import action_key, observation_time
from ah_grammar import admissible_program, normalize_program, physical_program_key
from ah_physics import build_physics, evaluate_protocol
from ah_run import make_config, validate_config


DURATIONS = (
    52.92025975188375,
    162.5581759319173,
    54.62362446478597,
    135.47136387457553,
    130.28317183487735,
    64.14340414196002,
)
COMMANDS = (
    ("I", -7.169596619310917),
    ("I", -4.988578711071472),
    ("V", 3.4),
    ("I", -5.725899379638882),
    ("V", 3.7287664811614363),
    ("V", 3.795297553283102),
)


def failing_program():
    """Exact proposal saved before the original FULL round-3 exception."""
    return {
        "grammar": "hold",
        "segments": [
            {"mode": mode, "duration_s": duration, "coeff": [command]}
            for duration, (mode, command) in zip(DURATIONS, COMMANDS)
        ],
        "observation_time_s": 600.0,
    }


class BoundaryValidation(unittest.TestCase):
    def setUp(self):
        self.cfg = validate_config(make_config("FULL"))
        # Rejection happens before creating or calling a physical solver.
        self.context = SimpleNamespace(
            pybamm=None, config=self.cfg, experiment=self.cfg["experiment"]
        )

    def test_fixture_reproduces_the_one_ulp_gap_and_remains_admissible(self):
        program = failing_program()
        # Python 3.12 changed float summation: older sequential sum can round
        # this fixture to 600.0, while the represented inputs sum one ULP low.
        self.assertEqual(600.0 - math.fsum(DURATIONS), math.ulp(600.0))
        self.assertLessEqual(abs(600.0 - sum(DURATIONS)), math.ulp(600.0))
        self.assertTrue(admissible_program(program, self.cfg))
        self.assertEqual(observation_time(program, self.cfg), 600.0)
        self.assertEqual(normalize_program(program, self.cfg), program)

    def test_genuinely_beyond_probe_readout_is_rejected_before_solving(self):
        program = failing_program()
        program["observation_time_s"] = 600.0 + 1e-5
        with self.assertRaises(ValueError):
            evaluate_protocol(program, self.context)

    def test_readout_must_be_finite_and_strictly_positive(self):
        for readout in (0.0, -1.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(readout=readout):
                program = failing_program()
                program["observation_time_s"] = readout
                with self.assertRaises(ValueError):
                    evaluate_protocol(program, self.context)

    def test_duration_normalization_rejects_nonfinite_and_nonpositive_inputs(self):
        for duration in (0.0, -1.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(duration=duration):
                program = failing_program()
                program["segments"][0]["duration_s"] = duration
                self.assertFalse(admissible_program(program, self.cfg))
                with self.assertRaises(ValueError):
                    normalize_program(program, self.cfg)


class FullResolutionBoundaryReplay(unittest.TestCase):
    """Two targeted probes at FULL resolution; no campaign or search is run."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = validate_config(make_config("FULL"))
        cls.context = build_physics(cls.cfg)

    def test_exact_saved_program_completes_without_changing_scientific_readout(self):
        program = failing_program()
        before = copy.deepcopy(program)
        key_before = physical_program_key(program)
        action_before = action_key(program, self.cfg)
        record, trace = evaluate_protocol(
            program, self.context, "boundary_replay_exact_full_round003"
        )
        self.assertEqual(program, before)
        self.assertEqual(physical_program_key(program), key_before)
        self.assertEqual(action_key(program, self.cfg), action_before)
        self.assertEqual(record["observation_time_s"], 600.0)
        self.assertEqual(record["planned_duration_s"], sum(DURATIONS))
        self.assertIn(600.0, record["requested_solver_readout_times_s"])
        self.assertTrue(record["command_admissible"])
        self.assertEqual(record["segments_used"], len(DURATIONS))
        self.assertTrue(np.isfinite(trace["t_s"]).all())
        self.assertEqual(record["status"], "completed_probe", msg=record["error"])
        self.assertTrue(record["completed"])
        self.assertTrue(record["eligible_damage"])
        self.assertAlmostEqual(record["elapsed_s"], 600.0, places=8)
        self.assertTrue(np.isfinite(record["features"]).all())
        self.assertAlmostEqual(record["gross_observation_mAh"],
                               float(trace["gross_mAh"][-1]), places=10)
        print("\nExact FULL boundary replay:", {
            key: record[key] for key in (
                "status", "completed", "eligible_damage", "elapsed_s",
                "observation_time_s", "gross_observation_mAh", "segments_used", "error"
            )
        })

    def test_admissible_current_probe_completes_at_full_resolution(self):
        program = failing_program()
        for segment in program["segments"]:
            segment["mode"] = "I"
            segment["coeff"] = [-5.0]
        before = copy.deepcopy(program)
        record, trace = evaluate_protocol(
            program, self.context, "boundary_replay_full_current_control"
        )
        self.assertEqual(self.context.settings["mesh_points"], 20)
        self.assertEqual(self.context.settings["period_s"], 2.0)
        self.assertEqual(program, before)
        self.assertEqual(record["status"], "completed_probe", msg=record["error"])
        self.assertTrue(record["completed"])
        self.assertTrue(record["eligible_damage"])
        self.assertEqual(record["segments_used"], len(DURATIONS))
        self.assertEqual(record["observation_time_s"], 600.0)
        self.assertIn(600.0, record["requested_solver_readout_times_s"])
        self.assertAlmostEqual(float(trace["t_s"][-1]), 600.0, places=8)
        self.assertAlmostEqual(record["gross_observation_mAh"],
                               float(trace["gross_mAh"][-1]), places=10)
        self.assertTrue(np.isfinite(record["features"]).all())
        self.assertAlmostEqual(record["charge_in_Ah"], 5.0 / 6.0, places=8)
        print("\nCompleted FULL boundary control:", {
            key: record[key] for key in (
                "status", "completed", "eligible_damage", "elapsed_s",
                "observation_time_s", "gross_observation_mAh", "segments_used"
            )
        })


if __name__ == "__main__":
    unittest.main()
