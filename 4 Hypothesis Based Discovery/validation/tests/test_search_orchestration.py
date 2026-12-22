"""Exercise interruption/resume and cached-anchor integration without a DFN run."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"modules"))
from ah_grammar import exact_command_features, physical_program_key
from ah_hypotheses import HypothesisBank
from ah_reporting import RunJournal
from ah_run import make_config, execute_study, _fit_bank
from ah_search import fit_response_dkl


class OrchestrationIntegration(unittest.TestCase):
    def test_resume_source_mismatch_does_not_mutate_saved_run(self):
        cfg=make_config("LIGHT",run_id="source_identity_test")
        cfg["github"]["mode"]="off"
        with tempfile.TemporaryDirectory(prefix="active_source_test_") as tmp:
            folder=Path(tmp)/"run";folder.mkdir()
            source=Path(tmp)/"source";source.mkdir()
            (source/"ah_example.py").write_text("CHANGED = True\n")
            (folder/"config.json").write_text(json.dumps(cfg))
            (folder/"source_hashes.json").write_text(json.dumps({"ah_example.py":"previous_source_hash"}))
            (folder/"manifest.json").write_text('{"status":"interrupted","calibration_calls":2}\n')
            before={p.name:p.read_bytes() for p in folder.iterdir()}
            with patch("ah_run.RunJournal") as journal:
                with self.assertRaisesRegex(ValueError,"source code differs"):
                    execute_study(cfg,folder,source_dir=source,resume=True)
                journal.assert_not_called()
            after={p.name:p.read_bytes() for p in folder.iterdir()}
            self.assertEqual(before,after)

    def test_interrupted_resume_and_cross_campaign_cached_anchors(self):
        cfg=make_config("LIGHT",run_id="synthetic_integration")
        cfg["seeds"]=[42,43]
        cfg["search"].update(initial_size=6,rounds=1,heldout_size=1,
                             population_size=6,ga_generations=1,dkl_steps=8,
                             response_draws=2,info_samples=12,focus="threshold")
        cfg["github"]["mode"]="off"
        calls=[]

        def fake_evaluate(program, context, cid):
            calls.append(cid)
            p=copy.deepcopy(program)
            for s in p["segments"]:
                if s["mode"]=="V":
                    s["mode"]="I"
                    s["coeff"]=[-15.*(v-3.4) for v in s["coeff"]]
            f=exact_command_features(p,cfg)
            y=.1+.3*f[3]+.02*f[0]
            d=cfg["inference"]["damage_scale_mAh"]*np.expm1(y)
            return dict(completed=True,eligible_damage=True,validity=True,
                        features=f.tolist(),dead_mAh=float(d),status="synthetic_complete",
                        wall_s=.001,physical_program_key=physical_program_key(program)),{}

        original_save=RunJournal.save_posterior
        interrupted=[False]
        def fail_after_durable_observation(journal,snapshot):
            if snapshot["campaign"]=="hold_seed42" and snapshot["round"]==1 and not interrupted[0]:
                interrupted[0]=True
                raise KeyboardInterrupt("Deliberate test after observation, before posterior")
            return original_save(journal,snapshot)

        with tempfile.TemporaryDirectory(prefix="active_resume_test_") as tmp:
            folder=Path(tmp)/"run"
            with patch("ah_run.build_physics",return_value=SimpleNamespace(calibration={"simulator_calls":2},mechanisms={})), \
                 patch("ah_run.evaluate_protocol",side_effect=fake_evaluate), \
                 patch("ah_run.preflight_publish",return_value={"status":"disabled"}), \
                 patch("ah_run.publish_results",return_value={"status":"disabled"}), \
                 patch("ah_run.report_run",return_value={"synthetic_integration_only":True}):
                with patch.object(RunJournal,"save_posterior",new=fail_after_durable_observation):
                    with self.assertRaises(KeyboardInterrupt):
                        execute_study(cfg,folder)
                self.assertEqual(len(calls),7)
                result=execute_study(cfg,folder,resume=True)
            rows=result["records"]
            self.assertEqual(len(rows),16)
            self.assertEqual(len({r["candidate_id"] for r in rows}),16)
            # Six common anchors are re-used once in each separately fitted
            # campaign, while expensive execution and within-campaign evidence
            # remain unique. A cached record must still train the second DKL.
            self.assertEqual(len(calls),10)
            self.assertEqual(result["manifest"]["calibration_calls"],4)
            second=[r for r in rows if r["campaign"]=="hold_seed43" and r["stage"]=="initial"]
            self.assertTrue(all(r["cache_hit"] for r in second))
            self.assertTrue(all("hypothesis_predictions_before" not in r for r in second))
            self.assertTrue(all("acquisition" not in r for r in second))
            active=[r for r in rows if r["stage"]=="active"]
            self.assertTrue(all("predicted_feature_std" in r for r in active))
            self.assertTrue(all(r["acquisition_focus"]=="threshold" for r in active))
            self.assertTrue(all(np.isfinite(r["realized_target_information_nats"]) for r in active))
            self.assertTrue(all(r["realized_target_information_nats"] <= r["realized_information_nats"]+1e-9 for r in active))
            heldout=[r for r in rows if r["stage"]=="heldout"]
            self.assertTrue(all(r["response_prediction_before"]["samples"]==256 for r in heldout))
            self.assertTrue(all(len(r["response_prediction_before"]["q05"])==4 for r in heldout))
            self.assertTrue(all(0<r["predicted_validity"]<1 for r in heldout))
            restored=next(h for h in result["history"] if h["campaign"]=="hold_seed42" and h["round"]==1)
            self.assertTrue(restored["reconstructed_from_saved_observations"])
            self.assertEqual(restored["n_learning"],7)
            # Independent prefix reconstruction must agree with the history.
            journal=SimpleNamespace(records=rows)
            prefix=_fit_bank(journal,"hold_seed42",cfg,max_round=1)
            np.testing.assert_allclose(restored["weights"],prefix.weights,rtol=1e-12,atol=1e-12)
            initial=_fit_bank(journal,"hold_seed42",cfg,max_round=0)
            self.assertEqual(initial.n_observations,6)


if __name__=="__main__":
    unittest.main(verbosity=2)
