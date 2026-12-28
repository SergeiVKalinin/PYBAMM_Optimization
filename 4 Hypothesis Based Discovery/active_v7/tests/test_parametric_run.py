"""V7 end-to-end inference/persistence contracts using electrical trace fixtures."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import numpy as np
from scipy.integrate import cumulative_trapezoid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import ah_run as run
from ah_actions import observation_time
from ah_features import manuscript_rates,extract_hypothesis_features
from ah_grammar import segment_value
from ah_parameters import parameter_grid
from ah_parametric import PARAMETER_DESIGN_METHOD,PARAMETER_DESIGN_PERMUTATION_SALT
from ah_parameter_io import (persist_parameter_features,load_parameter_features,
                             verify_parameter_sidecars)
from ah_reporting import read_jsonl
from test_run_contract import Harness,source_dir


class ParameterHarness(Harness):
    def __init__(self,patcher,path,cfg):
        super().__init__(patcher,path,cfg)
        self.posterior_seen_before_selection=[]

    def evaluate(self,program,context,cid):
        # Keep the original harness's prospective-plan and frozen-test assertions.
        record,_=super().evaluate(program,context,cid)
        if not record["eligible_damage"]:
            return record,{}
        times=[];volts=[];currents=[];start=0.
        for segment in program["segments"]:
            width=float(segment["duration_s"])
            u=np.linspace(0,1,7)
            command=segment_value(segment,program["grammar"],u)
            t=start+width*u
            if segment["mode"]=="I":
                current=np.asarray(command,float)
                voltage=3.45+.04*np.maximum(-current,0.)+.0002*t
            else:
                voltage=np.asarray(command,float)
                current=-4.-10*np.maximum(voltage-3.7,0.)
            times.extend(t);volts.extend(voltage);currents.extend(current);start+=width
        t=np.asarray(times);v=np.asarray(volts);current=np.asarray(currents)
        _,rate=manuscript_rates(v,current)
        raw=cumulative_trapezoid(rate,t,initial=0.)/3.6
        gross=np.expm1(1.15*np.log1p(raw))
        trace={"t_s":t,"V_V":v,"I_A":current,"gross_mAh":gross,"soc":np.linspace(.2,.4,len(t))}
        values=extract_hypothesis_features(trace,self.config,observation_time(program,self.config))
        record.update(values,completed=True,probe_completed=True,final_soc=.4)
        return record,trace

    def fit(self,records,cfg,seed,parameter_design=None):
        assert all(r["stage"]!="heldout" for r in records)
        good=[r for r in records if r.get("eligible_damage")]
        grid=parameter_grid(cfg)
        assert parameter_design is not None
        assert np.asarray(parameter_design).shape==(4,cfg["functional_parameters"]["design_nodes_per_hypothesis"])
        for row in good:
            assert row["parameter_grid_id"]==grid["grid_id"]
            assert np.asarray(row["parameter_features"]).shape==(4,grid["nodes_per_hypothesis"])
        self.fits.append([r["candidate_id"] for r in records])
        fixture=np.stack([good[-1]["parameter_features"][h,parameter_design[h]] for h in range(4)])
        class Response:
            diagnostics={"stub":True,"n_train":len(good),"parameter_grid_id":grid["grid_id"]}
            parameter_design_indices=np.asarray(parameter_design)
            parameter_grid_id=grid["grid_id"]
            def sample_features(self,programs,n,rng):
                return np.tile(np.array([.8,1.,.1,.08]),(len(programs),n,1))
            def sample_parameter_features(self,programs,n,rng):
                return np.tile(fixture,(len(programs),n,1,1))
            def valid_probability(self,programs):return np.ones(len(programs))
        return Response()

    def proposal(self,family,cfg,seed,round_index,bank,blocked):
        campaign=f"{family}_seed{seed}_{cfg['active_policy']}"
        previous=next(r for r in read_jsonl(self.path/"posterior_history.jsonl")
                      if r["campaign"]==campaign and r["round"]==round_index-1)
        with np.load(self.path/previous["parameter_posterior_path"],allow_pickle=False) as data:
            weights=data["weights"]
        M=cfg["functional_parameters"]["design_nodes_per_hypothesis"]
        expected=[]
        # Reconstruct the declared V7 compression from the persisted scientific
        # posterior, independently of design_view. Permuting before the CDF
        # prevents systematic midpoints from aliasing Sobol row-order bits.
        for h,w in enumerate(weights):
            seed=np.random.SeedSequence([int(cfg["functional_parameters"]["prior_seed"]),
                PARAMETER_DESIGN_PERMUTATION_SALT,h])
            permutation=np.random.default_rng(seed).permutation(len(w))
            cumulative=np.cumsum(w[permutation]);cumulative[-1]=1.
            positions=np.minimum(np.searchsorted(cumulative,(np.arange(M)+.5)/M),len(w)-1)
            expected.append(permutation[positions])
        np.testing.assert_array_equal(bank.design_indices,np.asarray(expected))
        assert bank.design_method==PARAMETER_DESIGN_METHOD
        assert bank.n_observations==previous["n_learning"]
        assert bank.is_design_view
        self.posterior_seen_before_selection.append((campaign,round_index,previous["n_learning"]))
        return super().proposal(family,cfg,seed,round_index,bank,blocked)


class ParametricRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.source=source_dir(self.root)
        self.patchers=[];owner=self
        class Patcher:
            def setattr(self,obj,name,value):
                p=patch.object(obj,name,value);p.start();owner.patchers.append(p)
        self.patcher=Patcher()
        self.cfg=run.make_config("LIGHT")
        self.cfg["github"]["mode"]="off"
        self.cfg["search"].update(initial_size=6,heldout_size=16,rounds=2)
        self.cfg["functional_parameters"].update(nodes_per_hypothesis=32,design_nodes_per_hypothesis=4)

    def tearDown(self):
        for p in reversed(self.patchers):p.stop()
        self.tmp.cleanup()

    def execute(self,cfg,path,resume=False):
        with redirect_stdout(io.StringIO()):
            return run.execute_study(cfg,path,source_dir=self.source,resume=resume)

    def test_all_four_campaigns_update_parameters_and_share_physical_sidecars(self):
        path=self.root/"four"
        harness=ParameterHarness(self.patcher,path,self.cfg)
        harness.failed_cid="fourier_seed42_epsilon_mixture_round001"
        result=self.execute(self.cfg,path)
        self.assertEqual(len(harness.calls),30)
        self.assertEqual(len(result["records"]),96)
        self.assertEqual(len(result["history"]),16)
        self.assertEqual(len(harness.posterior_seen_before_selection),8)
        self.assertEqual(result["manifest"]["physical_attempts_total"],30)
        self.assertEqual(len(list((path/"parameter_features").glob("*.npz"))),29)
        self.assertEqual(len(list((path/"parameter_posteriors").glob("*.npz"))),16)
        for row in result["records"]:
            self.assertNotIn("parameter_features",row)
            if row.get("eligible_damage"):
                tensor=load_parameter_features(row,path,self.cfg)
                self.assertEqual(tensor.shape,(4,32))
            if row["stage"]=="heldout":
                self.assertFalse(row["used_for_learning"])
                self.assertTrue(row["forecast_frozen_before_shared_test"])
        initial={r["parameter_feature_path"] for r in result["records"] if r["stage"]=="initial"}
        self.assertEqual(len(initial),6)
        grid=parameter_grid(self.cfg)
        for snapshot in result["history"]:
            self.assertNotIn("_parameter_weights",snapshot)
            self.assertEqual(snapshot["parameter_grid_id"],grid["grid_id"])
            with np.load(path/snapshot["parameter_posterior_path"],allow_pickle=False) as saved:
                weights=saved["weights"]
            if snapshot["round"]==0:
                self.assertGreater(np.max(np.abs(weights-1/32)),.001)
        # No reserved outcome changes any posterior, and completed resume does no work.
        history=copy.deepcopy(result["history"]);calls=len(harness.calls);fits=len(harness.fits)
        resumed=self.execute(self.cfg,path,resume=True)
        self.assertEqual(calls,len(harness.calls));self.assertEqual(fits,len(harness.fits))
        self.assertEqual(history,resumed["history"])
        verify_parameter_sidecars(path,resumed["records"],resumed["history"],self.cfg)

    def test_pending_parameter_action_replays_without_reselecting(self):
        cfg=copy.deepcopy(self.cfg);cfg["grammars"]=["hold"];cfg["policies"]=["epsilon_mixture"]
        cfg["search"]["heldout_size"]=4
        path=self.root/"resume"
        harness=ParameterHarness(self.patcher,path,cfg)
        harness.interrupt_cid="hold_seed42_epsilon_mixture_round002"
        with self.assertRaises(KeyboardInterrupt):self.execute(cfg,path)
        count=len(harness.proposals)
        pending=read_jsonl(path/"planned_experiments.jsonl")[-1]
        previous=read_jsonl(path/"posterior_history.jsonl")[-1]
        self.assertEqual(previous["round"],1)
        self.assertEqual(pending["hypothesis_state_before_simulation"]["parameter_grid_id"],parameter_grid(cfg)["grid_id"])
        result=self.execute(cfg,path,resume=True)
        self.assertEqual(count,len(harness.proposals))
        self.assertEqual(result["history"][-1]["n_learning"],8)
        self.assertTrue(result["history"][-1]["replayed_saved_prospective_plan"])
        self.assertEqual(result["manifest"]["attempts_without_durable_outcome"],1)

    def test_cached_tensor_tampering_is_detected(self):
        path=self.root/"cache";path.mkdir()
        record={"candidate_id":"one","physical_observation_id":"one","eligible_damage":True,"observation_time_s":600.}
        trace={"t_s":np.array([0.,600.]),"V_V":np.array([3.7,4.1]),"I_A":np.array([-6.,-6.])}
        persist_parameter_features(record,trace,path,self.cfg)
        load_parameter_features(record,path,self.cfg)
        sidecar=path/record["parameter_feature_path"]
        content=bytearray(sidecar.read_bytes());content[-1]^=1;sidecar.write_bytes(content)
        with self.assertRaisesRegex(ValueError,"checksum mismatch"):
            load_parameter_features(record,path,self.cfg)


if __name__=="__main__":unittest.main()


