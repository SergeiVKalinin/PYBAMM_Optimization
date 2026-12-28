"""Independent recovery review: deadline replay and missing posterior writes."""
from __future__ import annotations
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import ah_run as run
from ah_reporting import read_jsonl, RunJournal
from test_run_contract import Harness, config, source_dir


class RecoveryScheduleReview(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.root=Path(self.temporary.name)
        self.source=source_dir(self.root)
        self.config=config()
        self.patchers=[]
        owner=self
        class Patcher:
            def setattr(self,obj,name,value):
                handle=patch.object(obj,name,value)
                handle.start();owner.patchers.append(handle)
        self.patcher=Patcher()

    def tearDown(self):
        for handle in reversed(self.patchers):
            handle.stop()
        self.temporary.cleanup()

    def execute(self,path,resume=False):
        with redirect_stdout(io.StringIO()):
            return run.execute_study(self.config,path,source_dir=self.source,resume=resume)

    def test_durable_pending_action_is_replayed_after_deadline_before_validation(self):
        path=self.root/"expired_pending"
        harness=Harness(self.patcher,path,self.config)
        harness.interrupt_cid="hold_seed42_epsilon_mixture_round001"
        clock=[0.]
        self.patcher.setattr(run.time,"perf_counter",lambda:clock[0])
        evaluator=harness.evaluate
        def expire_during_interrupt(program,context,cid):
            if cid==harness.interrupt_cid and not harness.interrupted:
                clock[0]=self.config["runtime"]["budget_seconds"]
            return evaluator(program,context,cid)
        self.patcher.setattr(run,"evaluate_protocol",expire_during_interrupt)
        with self.assertRaises(KeyboardInterrupt):
            self.execute(path)
        pending=read_jsonl(path/"planned_experiments.jsonl")[-1]
        self.assertEqual(pending["candidate_id"],harness.interrupt_cid)
        count=len(harness.proposals)
        clock[0]=0.  # A new session's monotonic clock starts afresh.
        result=self.execute(path,resume=True)
        self.assertEqual(len(harness.proposals),count)
        active=[r for r in result["records"] if r["stage"]=="active"]
        self.assertEqual(len(active),1)
        self.assertEqual(active[0]["candidate_id"],pending["candidate_id"])
        self.assertEqual(active[0]["protocol"],pending["protocol"])
        self.assertEqual(result["manifest"]["completion_reason"],"time_budget")
        self.assertEqual(result["manifest"]["campaign_rounds"],{
            "hold_seed42_epsilon_mixture":1,"ramp_seed42_epsilon_mixture":0})
        self.assertEqual(result["manifest"]["status"],"completed")
        self.assertEqual(sum(r["stage"]=="heldout" and r["actual_simulation"] for r in result["records"]),8)
        self.assertTrue(all(not r["used_for_learning"] for r in result["records"] if r["stage"]=="heldout"))

    def test_durable_outcome_with_missing_posterior_is_reconstructed_without_resimulation(self):
        path=self.root/"posterior_interrupt"
        harness=Harness(self.patcher,path,self.config)
        save_posterior=RunJournal.save_posterior
        triggered=[False]
        def interrupt_once(journal,snapshot):
            if (snapshot["campaign"]=="hold_seed42_epsilon_mixture"
                    and snapshot["round"]==1 and not triggered[0]):
                triggered[0]=True
                raise KeyboardInterrupt("fixture crash after durable outcome before posterior")
            return save_posterior(journal,snapshot)
        self.patcher.setattr(RunJournal,"save_posterior",interrupt_once)
        with self.assertRaises(KeyboardInterrupt):
            self.execute(path)
        cid="hold_seed42_epsilon_mixture_round001"
        records=read_jsonl(path/"evaluations.jsonl")
        self.assertTrue(any(r["candidate_id"]==cid for r in records))
        self.assertFalse(any(r["campaign"]=="hold_seed42_epsilon_mixture" and r["round"]==1
                             for r in read_jsonl(path/"posterior_history.jsonl")))
        result=self.execute(path,resume=True)
        self.assertEqual(sum(c==cid for c,_ in harness.calls),1)
        self.assertEqual(result["manifest"]["physical_attempts_total"],18)
        self.assertEqual(result["manifest"]["physical_outcomes_durable"],18)
        reconstructed=next(r for r in result["history"]
            if r["campaign"]=="hold_seed42_epsilon_mixture" and r["round"]==1)
        self.assertTrue(reconstructed["reconstructed_from_saved_observations"])
        self.assertEqual(reconstructed["n_learning"],7)
        self.assertEqual(result["manifest"]["status"],"completed")


if __name__=="__main__":
    unittest.main(verbosity=2)
