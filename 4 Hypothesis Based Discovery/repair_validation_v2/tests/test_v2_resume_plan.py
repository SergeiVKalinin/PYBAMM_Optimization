"""Replay an already selected experiment without re-running its acquisition.

The fixture contains the 34 durable evaluations from the interrupted FULL run.
The integration check copies these metadata to a temporary journal and supplies
one synthetic outcome; it performs no physical simulation, DKL fit, or search.
"""
from __future__ import annotations

import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ah_run
from ah_actions import action_key, observation_key
from ah_grammar import physical_program_key
from ah_reporting import RunJournal, append_json, read_jsonl


METADATA = Path(__file__).resolve().parent / "fixtures" / "full_round003"
PLAN_PATH = METADATA / "failing_full_round003_plan.json"


def saved_fixture():
    cfg = json.loads((METADATA / "config.json").read_text())
    plan = json.loads(PLAN_PATH.read_text())
    records = read_jsonl(METADATA / "evaluations.jsonl")
    journal = SimpleNamespace(records=records)
    bank = ah_run._fit_bank(journal, plan["campaign"], cfg)
    return cfg, plan, records, bank


class PendingActionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.plan, cls.records, cls.bank = saved_fixture()

    def replay(self, plan=None, blocked=None, **overrides):
        args = {
            "plan": self.plan if plan is None else plan,
            "cid": self.plan["candidate_id"],
            "campaign": self.plan["campaign"],
            "round_index": 3,
            "bank": self.bank,
            "cfg": self.cfg,
            "blocked": set() if blocked is None else blocked,
        }
        args.update(overrides)
        return ah_run._replay_pending_action(**args)

    def test_actual_checkpoint_reconstructs_saved_presimulation_state(self):
        self.assertEqual(len(self.records), 34)
        self.assertEqual(self.bank.n_observations, 20)
        self.assertEqual(sum(r["stage"] == "initial" for r in self.records), 32)
        self.assertEqual(sum(r["stage"] == "active" for r in self.records), 2)
        old = self.plan["hypothesis_state_before_simulation"]
        new = self.bank.snapshot()
        self.assertEqual(new["names"], old["names"])
        self.assertEqual(new["n_observations"], old["n_observations"])
        # The saved fixture was produced by Python 3.13.18/SciPy 1.16.3.
        # Reconstructing it must tolerate only numerical implementation noise.
        np.testing.assert_allclose(new["log_evidence"], old["log_evidence"],
                                   rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(new["weights"], old["weights"],
                                   rtol=1e-9, atol=1e-14)
        for actual, expected in zip(new["models"], old["models"]):
            self.assertEqual(actual["hypothesis"], expected["hypothesis"])
            for key in set(expected) - {"hypothesis"}:
                np.testing.assert_allclose(actual[key], expected[key],
                                           rtol=1e-9, atol=1e-12,
                                           err_msg=actual["hypothesis"] + ": " + key)

    def test_exact_saved_candidate_is_returned_as_an_independent_copy(self):
        before = copy.deepcopy(self.plan)
        program, selection = self.replay()
        self.assertEqual(program, self.plan["protocol"])
        self.assertEqual(selection, self.plan["selection"])
        self.assertEqual(program["observation_time_s"], 600.0)
        program["segments"][0]["coeff"][0] = -1.0
        selection["selected"] = False
        self.assertEqual(self.plan, before)

    def test_wrong_campaign_round_stage_or_candidate_is_rejected(self):
        for key, value in (
            ("candidate_id", "different_candidate"),
            ("campaign", "hold_seed43_information"),
            ("round", 4),
            ("stage", "heldout"),
        ):
            with self.subTest(field=key):
                plan = copy.deepcopy(self.plan)
                plan[key] = value
                with self.assertRaisesRegex(ValueError, "campaign and round"):
                    self.replay(plan)

    def test_tampered_waveform_or_identity_is_rejected(self):
        for key in ("action_key", "physical_program_key", "observation_key"):
            with self.subTest(field=key):
                plan = copy.deepcopy(self.plan)
                plan[key] = "tampered_identity"
                with self.assertRaisesRegex(ValueError, "identity"):
                    self.replay(plan)
        plan = copy.deepcopy(self.plan)
        plan["protocol"]["segments"][0]["coeff"][0] -= 0.1
        with self.assertRaisesRegex(ValueError, "identity"):
            self.replay(plan)

    def test_tampered_hypothesis_evidence_weights_or_count_is_rejected(self):
        for field in ("names", "n_observations", "log_evidence", "weights"):
            with self.subTest(field=field):
                plan = copy.deepcopy(self.plan)
                state = plan["hypothesis_state_before_simulation"]
                if field == "names":
                    state[field] = list(reversed(state[field]))
                elif field == "n_observations":
                    state[field] += 1
                else:
                    state[field][0] += 0.01
                with self.assertRaisesRegex(ValueError, "hypothesis state"):
                    self.replay(plan)

    def test_missing_or_nonmatching_prospective_selection_is_rejected(self):
        for mutation in ("missing", "identity", "unselected"):
            with self.subTest(mutation=mutation):
                plan = copy.deepcopy(self.plan)
                if mutation == "missing":
                    plan["selection"] = None
                elif mutation == "identity":
                    plan["selection"]["action_key"] = "different_action"
                else:
                    plan["selection"]["selected"] = False
                with self.assertRaisesRegex(ValueError, "prospective selection"):
                    self.replay(plan)

    def test_observed_waveform_and_reserved_prefix_are_each_rejected(self):
        # An early-readout variant separates the full-program and prefix keys,
        # so both components of the duplicate/reservation guard are exercised.
        plan = copy.deepcopy(self.plan)
        plan["protocol"]["observation_time_s"] = 300.0
        plan["observation_time_s"] = 300.0
        for key, value in {
            "action_key": action_key(plan["protocol"], self.cfg),
            "physical_program_key": physical_program_key(plan["protocol"]),
            "observation_key": observation_key(plan["protocol"], self.cfg),
        }.items():
            plan[key] = value
            plan["selection"][key] = value
        plan["selection"]["protocol"] = copy.deepcopy(plan["protocol"])
        self.assertNotEqual(plan["physical_program_key"], plan["observation_key"])
        self.replay(plan)
        for role, key in (
            ("already_observed_waveform", plan["physical_program_key"]),
            ("reserved_heldout_prefix", plan["observation_key"]),
        ):
            with self.subTest(blocked_role=role):
                with self.assertRaisesRegex(ValueError, "duplicates.*reserved"):
                    self.replay(plan, blocked={key})


class SavedPlanResumeIntegration(unittest.TestCase):
    def test_resume_skips_completed_evaluations_and_executes_saved_pending_plan(self):
        cfg, plan, old_records, _ = saved_fixture()
        cfg = copy.deepcopy(cfg)
        cfg["github"]["mode"] = "off"
        cfg["github"]["checkpoint_every"] = 0
        pending_id = plan["candidate_id"]
        original_save_observation = RunJournal.save_observation

        class StopAfterDurableReplay(KeyboardInterrupt):
            pass

        def append_then_interrupt(journal, record, trace):
            original_save_observation(journal, record, trace)
            if record["candidate_id"] == pending_id:
                raise StopAfterDurableReplay("test stops after the pending outcome is durable")

        def synthetic_evaluation(program, context, candidate_id):
            self.assertEqual(candidate_id, pending_id)
            self.assertEqual(program, plan["protocol"])
            return {
                "status": "completed_probe", "completed": True,
                "eligible_damage": True, "validity": True,
                "features": [0.0, 1.0, 0.0, 0.0],
                "gross_observation_mAh": 2.5, "wall_s": 0.0,
            }, {}

        with tempfile.TemporaryDirectory(prefix="ah_v2_pending_replay_") as tmp:
            run_dir = Path(tmp)
            for name in ("config.json", "evaluations.jsonl", "posterior_history.jsonl"):
                shutil.copyfile(METADATA / name, run_dir / name)
            shutil.copytree(METADATA / "campaign_designs", run_dir / "campaign_designs")
            shutil.copytree(METADATA / "posteriors", run_dir / "posteriors")
            append_json(run_dir / "planned_experiments.jsonl", plan)
            original_evaluation_bytes = (run_dir / "evaluations.jsonl").read_bytes()
            original_plan_bytes = (run_dir / "planned_experiments.jsonl").read_bytes()

            with ExitStack() as stack:
                stack.enter_context(redirect_stdout(io.StringIO()))
                build = stack.enter_context(patch.object(
                    ah_run, "build_physics",
                    return_value=SimpleNamespace(calibration={"simulator_calls": 0}, mechanisms={})
                ))
                evaluate = stack.enter_context(patch.object(
                    ah_run, "evaluate_protocol", side_effect=synthetic_evaluation
                ))
                fit = stack.enter_context(patch.object(
                    ah_run, "fit_response_dkl",
                    side_effect=AssertionError("pending replay must not refit DKL")
                ))
                propose = stack.enter_context(patch.object(
                    ah_run, "propose_informative",
                    side_effect=AssertionError("pending replay must not recompute acquisition")
                ))
                random_propose = stack.enter_context(patch.object(
                    ah_run, "propose_random",
                    side_effect=AssertionError("pending replay must not create a random substitute")
                ))
                seed_design = stack.enter_context(patch.object(
                    ah_run, "seed_programs",
                    side_effect=AssertionError("resume must use the saved campaign design")
                ))
                stack.enter_context(patch.object(
                    ah_run, "preflight_publish", return_value={"status": "disabled"}
                ))
                stack.enter_context(patch.object(
                    ah_run, "publish_results", return_value={"status": "disabled"}
                ))
                stack.enter_context(patch.object(
                    ah_run, "make_results_zip", return_value=run_dir / "unused_test_archive.zip"
                ))
                stack.enter_context(patch.object(
                    RunJournal, "save_observation", new=append_then_interrupt
                ))
                with self.assertRaises(StopAfterDurableReplay):
                    ah_run.execute_study(cfg, run_dir, resume=True)

            build.assert_called_once()
            evaluate.assert_called_once()
            fit.assert_not_called()
            propose.assert_not_called()
            random_propose.assert_not_called()
            seed_design.assert_not_called()
            new_records = read_jsonl(run_dir / "evaluations.jsonl")
            self.assertEqual(len(new_records), 35)
            self.assertEqual(new_records[:34], old_records)
            self.assertTrue((run_dir / "evaluations.jsonl").read_bytes().startswith(
                original_evaluation_bytes
            ))
            self.assertEqual((run_dir / "planned_experiments.jsonl").read_bytes(),
                             original_plan_bytes)
            row = new_records[-1]
            self.assertEqual(row["candidate_id"], pending_id)
            self.assertEqual(row["protocol"], plan["protocol"])
            self.assertEqual(row["action_key"], plan["action_key"])
            self.assertEqual(row["observation_time_s"], 600.0)
            self.assertEqual(row["acquisition"], plan["selection"]["acquisition"])
            self.assertEqual(row["selection_reason"], plan["selection"]["selection_reason"])
            self.assertEqual(row["operator"], plan["selection"]["operator"])
            self.assertTrue(row["used_for_learning"])
            self.assertFalse(row["cache_hit"])
            manifest = json.loads((run_dir / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(manifest["observations"], 35)
            self.assertEqual(manifest["learning_observations"], 21)


if __name__ == "__main__":
    unittest.main()
