"""Functional-parameter inference contracts; synthetic traces, no physics/network."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ah_parameters import (default_parameter_config,parameter_grid,parameter_grid_manifest,
                           functional_parameter_features,_charge_gates,_memory_doses)
from ah_parametric import ParametricHypothesisBank,parameter_learning_checks
from ah_hypotheses import HypothesisBank
from ah_features import charge_gated_dose,voltage_memory_doses


def config(nodes=32):
    cfg={"profile":"LIGHT","functional_parameters":default_parameter_config("LIGHT"),
         "search":{"design_epsilon":.2}}
    cfg["functional_parameters"]["nodes_per_hypothesis"]=nodes
    return cfg


class ParameterInferenceTests(unittest.TestCase):
    def test_declared_grid_reproducible_and_prior_sensitive(self):
        cfg=config();a=parameter_grid(cfg);b=parameter_grid(copy.deepcopy(cfg))
        self.assertEqual(a["grid_id"],b["grid_id"])
        for h in a["names"]:
            np.testing.assert_array_equal(a["parameters"][h]["values"],b["parameters"][h]["values"])
        modified=copy.deepcopy(cfg)
        modified["functional_parameters"]["priors"]["memory"][1]["bounds"]=[20.,900.]
        self.assertNotEqual(a["grid_id"],parameter_grid(modified)["grid_id"])
        json.dumps(parameter_grid_manifest(cfg),allow_nan=False)

    def test_parameter_prior_validation(self):
        for bad in [3,0,-4]:
            cfg=config(bad)
            with self.assertRaises(ValueError):parameter_grid(cfg)
        cfg=config();cfg["functional_parameters"]["priors"]["memory"][1]["bounds"]=[0.,10.]
        with self.assertRaises(ValueError):parameter_grid(cfg)
        cfg=config();cfg["functional_parameters"]["priors"]["c008"][1]["bounds"]=[3.,4.]
        with self.assertRaises(ValueError):parameter_grid(cfg)

    def test_exact_charge_gates_include_reverse_current_and_duplicates(self):
        t=np.array([0.,60.,60.,170.,400.,600.]);current=np.array([-6.,-6.,3.,-10.,-2.,-8.])
        gates=np.array([0.,.05,.3,.7,1.1,2.5])
        expected=np.array([charge_gated_dose(t,current,5.,g)[0] for g in gates])
        np.testing.assert_allclose(_charge_gates(t,current,gates,5.),expected,rtol=1e-12,atol=1e-14)

    def test_memory_matches_independent_quadrature_across_onsets_and_taus(self):
        t=np.array([0.,60.,60.,170.,400.,600.]);v=np.array([3.7,4.1,4.1,3.8,4.15,3.6])
        onsets=np.array([3.5,3.7,3.9,4.1,4.2]);taus=np.array([25.,15.,120.,1200.,50.])
        got=_memory_doses(t,v,onsets,taus,.2)
        expected=np.array([voltage_memory_doses(t,v,tau,onset,.2)[1] for onset,tau in zip(onsets,taus)])
        np.testing.assert_allclose(got,expected,rtol=1e-9,atol=1e-12)

    def test_memory_small_intervals_and_boundary_continuity(self):
        t=np.linspace(0,600,1001);v=np.linspace(3.7,4.1,len(t))
        dense=_memory_doses(t,v,np.array([3.8]),np.array([1200.]),.2)
        sparse=_memory_doses(np.array([0.,600.]),np.array([3.7,4.1]),np.array([3.8]),np.array([1200.]),.2)
        np.testing.assert_allclose(dense,sparse,rtol=2e-12,atol=1e-14)

    def test_feature_prefix_is_causal(self):
        cfg=config();trace={"t_s":np.array([0.,300.,300.,600.]),
                            "V_V":np.array([3.7,4.1,4.1,3.7]),"I_A":np.array([-6.,-6.,-6.,-6.])}
        before=functional_parameter_features(trace,cfg,300.)
        trace["V_V"][-1]=4.2;trace["I_A"][-1]=-14.
        after=functional_parameter_features(trace,cfg,300.)
        np.testing.assert_array_equal(before,after)
        self.assertEqual(before.shape,(4,32))

    def test_degenerate_grid_matches_existing_nig_law(self):
        cfg=config();rng=np.random.default_rng(88)
        F=rng.uniform(.2,2,(18,4))*[1,1,.1,.1];y=1.2*np.log1p(F[:,1])
        old=HypothesisBank(cfg).fit(F,y)
        tensor=np.repeat(F[:,:,None],32,axis=2)
        new=ParametricHypothesisBank(cfg).fit(tensor,y)
        np.testing.assert_allclose(old.log_evidence,new.log_evidence,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(old.weights,new.weights,rtol=1e-12,atol=1e-12)
        for a,b in zip(old.predict(F),new.predict(tensor)):
            np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(old.log_predictive(F,y),new.log_predictive(tensor,y),rtol=1e-11,atol=1e-12)
        for a,b in zip(old.snapshot()["models"],new.snapshot()["models"]):
            np.testing.assert_allclose(a["positive_slope_95pct_interval"],b["positive_slope_95pct_interval"],atol=1e-9)

    def test_marginal_evidence_equals_explicit_prior_node_average(self):
        cfg=config(8);rng=np.random.default_rng(89)
        F=rng.uniform(.05,2,(12,4,8))*np.array([1,1,.1,.1])[None,:,None]
        y=.8*np.log1p(F[:,0,2])
        new=ParametricHypothesisBank(cfg).fit(F,y)
        scalar=np.array([HypothesisBank(cfg).fit(F[:,:,k],y).log_evidence for k in range(8)])
        np.testing.assert_allclose(new.log_evidence,logsumexp(scalar,axis=0)-np.log(8),atol=1e-11)
        np.testing.assert_allclose(new.parameter_weights,np.exp(scalar.T-logsumexp(scalar.T,axis=1)[:,None]),atol=1e-12)

    def test_sequential_predictive_identity_and_idempotent_resume(self):
        cfg=config(16);rng=np.random.default_rng(90)
        F=rng.uniform(.05,2,(13,4,16))*np.array([1,1,.1,.1])[None,:,None]
        y=np.log1p(F[:,1,3]);bank=ParametricHypothesisBank(cfg).fit(F[:-1],y[:-1])
        predicted=bank.log_predictive(F[-1:],y[-1:])[0]
        old_logz=bank.log_evidence.copy()
        bank.fit(F,y)
        np.testing.assert_allclose(bank.log_evidence-old_logz,predicted,atol=1e-11)
        weights=bank.parameter_weights.copy();loge=bank.log_evidence.copy()
        bank.fit(F,y)
        np.testing.assert_array_equal(weights,bank.parameter_weights)
        np.testing.assert_array_equal(loge,bank.log_evidence)

    def test_design_view_cannot_overwrite_full_evidence(self):
        cfg=config(16);rng=np.random.default_rng(91)
        F=rng.uniform(.05,2,(10,4,16))*np.array([1,1,.1,.1])[None,:,None]
        y=np.log1p(F[:,1,3]);bank=ParametricHypothesisBank(cfg).fit(F,y)
        original=bank.parameter_weights.copy();view=bank.design_view(5)
        self.assertEqual(view.design_indices.shape,(4,5))
        np.testing.assert_array_equal(view.weights,bank.weights)
        chosen=np.stack([F[:,h,view.design_indices[h]] for h in range(4)],axis=1)
        self.assertEqual(view.predict(chosen)[0].shape,(10,4))
        with self.assertRaises(RuntimeError):view.fit(chosen,y)
        with self.assertRaises(RuntimeError):view.snapshot()
        details=view.information_gain(chosen[:2],n_samples=24,design_weights=view.design_weights(.2),return_details=True)
        self.assertEqual(details["parameter_nodes_full"],16)
        self.assertTrue(details["parameter_design_compression"])
        self.assertTrue(np.all(details["information_nats"]>=0))
        self.assertTrue(np.all(details["information_nats"]<=details["design_entropy_nats"]+1e-12))
        np.testing.assert_array_equal(original,bank.parameter_weights)

    def test_frozen_features_rejected_and_snapshot_json_complete(self):
        bank=ParametricHypothesisBank(config(16))
        with self.assertRaises(ValueError):bank.predict(np.ones((3,4)))
        snapshot=bank.snapshot();json.dumps(snapshot,allow_nan=False)
        self.assertEqual(snapshot["parameter_nodes_per_hypothesis"],16)
        for model in snapshot["models"]:
            self.assertIn("functional_parameters",model)
            self.assertGreater(model["parameter_ess"],15.9)
        self.assertNotIn("parameter_weights",snapshot["models"][0])

    def test_planted_threshold_and_memory_learning(self):
        result=parameter_learning_checks(config())
        self.assertTrue(result["passed"])
        self.assertEqual(result["physical_solver_calls"],0)
        for check in result["checks"].values():
            self.assertGreater(check["posterior_neighborhood_mass"],check["prior_neighborhood_mass"])


if __name__=="__main__":unittest.main()


