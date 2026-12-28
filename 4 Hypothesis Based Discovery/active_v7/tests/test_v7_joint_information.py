"""V7 identity/structural information contracts; synthetic only, no PyBaMM calls."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"active_v7"))
from ah_hypotheses import HypothesisBank, categorical_entropy
from ah_parameters import default_parameter_config
from ah_parametric import ParametricHypothesisBank, joint_information_checks


def config(nodes=8,weight=0.):
    cfg={"profile":"LIGHT","functional_parameters":default_parameter_config("LIGHT"),
         "search":{"design_epsilon":.2,"parameter_information_weight":weight}}
    cfg["functional_parameters"]["nodes_per_hypothesis"]=nodes
    return cfg


def common_calibration_bank(nodes=2,weight=.25):
    """All structural nodes/families share nuisance calibration, not test features."""
    bank=ParametricHypothesisBank(config(nodes,weight))
    z=np.linspace(.05,1.1,48)
    F=np.broadcast_to(np.expm1(z[:,None,None])*bank.feature_scales[None,:,None],
                      (len(z),4,nodes)).copy()
    y=1.2*z
    bank.fit(F,y)
    return bank,F,y


def candidate_from_x(bank,x):
    values=np.asarray(x,float)
    if values.ndim==1:
        values=np.broadcast_to(values,(4,len(values)))
    return np.expm1(values[None,:,:])*bank.feature_scales[None,:,None]


class JointInformationTests(unittest.TestCase):
    def test_lambda_zero_preserves_v6_score_and_rng_stream(self):
        # Golden V6 result from the same declared fixture, before V7 changes.
        bank=ParametricHypothesisBank(config(8,0.))
        rng=np.random.default_rng(121)
        F=rng.uniform(.05,2.,(18,4,8))*bank.feature_scales[None,:,None]
        y=.9*np.log1p(F[:,0,2]/bank.feature_scales[0])
        bank.fit(F,y)
        score_rng=np.random.default_rng(987)
        details=bank.information_gain(F[:2],rng=score_rng,n_samples=96,
            design_weights=bank.design_weights(.2),return_details=True)
        expected=np.array([.09321562757409431,.16844023387561918])
        expected_terms=np.array([
            [.026819805677303115,.01353274099880364,.03611219112682735,.016750889771160196],
            [.02689967151961509,.042580868663624746,.07924696694754484,.019712726744834506]])
        np.testing.assert_allclose(details["information_nats"],expected,rtol=0,atol=2e-14)
        np.testing.assert_allclose(details["per_hypothesis_contributions_nats"],expected_terms,rtol=0,atol=2e-14)
        np.testing.assert_array_equal(details["combined_information_nats"],details["information_nats"])
        np.testing.assert_array_equal(details["parameter_information_nats"],np.zeros(2))
        np.testing.assert_array_equal(details["per_hypothesis_parameter_contributions_nats"],np.zeros((2,4)))
        self.assertFalse(details["parameter_information_evaluated"])
        self.assertEqual(details["sample_counts"],[72,8,8,8])
        self.assertEqual(score_rng.integers(0,2**62,size=4).tolist(),
            [961973813936832241,1380148429863565772,1985766111532191032,2482377942768514715])

    def test_config_weight_explicit_override_and_scientific_separation(self):
        bank,_,_=common_calibration_bank(8,.25)
        F=candidate_from_x(bank,np.linspace(.1,1.4,8))
        old_family=bank.weights.copy();old_nodes=bank.parameter_weights.copy()
        q=np.array([.1,.2,.3,.4])
        default=bank.information_gain(F,rng=np.random.default_rng(12),n_samples=512,
            design_weights=q,return_details=True)
        explicit=bank.information_gain(F,rng=np.random.default_rng(12),n_samples=512,
            design_weights=q,parameter_information_weight=.25,return_details=True)
        zero=bank.information_gain(F,rng=np.random.default_rng(12),n_samples=512,
            design_weights=q,parameter_information_weight=0.,return_details=True)
        np.testing.assert_array_equal(default["combined_information_nats"],explicit["combined_information_nats"])
        np.testing.assert_array_equal(default["information_nats"],zero["information_nats"])
        np.testing.assert_array_equal(default["per_hypothesis_contributions_nats"],zero["per_hypothesis_contributions_nats"])
        np.testing.assert_array_equal(bank.weights,old_family)
        np.testing.assert_array_equal(bank.parameter_weights,old_nodes)
        np.testing.assert_allclose(default["design_weights"],q)
        self.assertEqual(default["parameter_information_weight"],.25)
        score=bank.information_gain(F,rng=np.random.default_rng(12),n_samples=512,design_weights=q)
        np.testing.assert_array_equal(score,default["combined_information_nats"])

    def test_collapsed_hypothesis_still_selects_structural_discrimination(self):
        bank,_,_=common_calibration_bank()
        F=candidate_from_x(bank,[.1,1.3])
        q=np.array([0.,0.,0.,1.])
        result=bank.information_gain(F,rng=np.random.default_rng(71),n_samples=4096,
            design_weights=q,return_details=True)
        self.assertEqual(result["information_nats"][0],0.)
        self.assertGreater(result["parameter_information_nats"][0],.4)
        self.assertGreater(result["combined_information_nats"][0],.1)
        self.assertAlmostEqual(result["parameter_entropy_nats"],np.log(2),places=12)
        np.testing.assert_array_equal(result["per_hypothesis_parameter_contributions_nats"][0,:3],np.zeros(3))
        np.testing.assert_allclose(result["parameter_information_nats"],
            result["per_hypothesis_parameter_information_nats"][:,3],atol=1e-12)
        zero_rng=np.random.default_rng(71);untouched=np.random.default_rng(71)
        zero=bank.information_gain(F,rng=zero_rng,n_samples=4096,
            design_weights=q,parameter_information_weight=0.,return_details=True)
        self.assertEqual(zero["n_samples_used"],0)
        np.testing.assert_array_equal(zero_rng.integers(0,2**62,4),untouched.integers(0,2**62,4))

    def test_identical_family_mixtures_can_have_positive_parameter_information(self):
        bank,_,_=common_calibration_bank()
        F=candidate_from_x(bank,[.1,1.3])
        d=bank.information_gain(F,rng=np.random.default_rng(73),n_samples=4096,return_details=True)
        self.assertEqual(d["information_nats"][0],0.)
        self.assertGreater(d["parameter_information_nats"][0],.4)
        self.assertTrue(np.all(d["per_hypothesis_parameter_information_nats"]>.3))

    def test_nuisance_uncertainty_does_not_count_as_structural_information(self):
        # No training: positive slope and variance remain broad, but every
        # structural node produces exactly the same conditional predictive law.
        bank=ParametricHypothesisBank(config(8,.25))
        F=candidate_from_x(bank,np.full(8,.7))
        self.assertTrue(np.all(bank.predict(F)[1]>.2))
        for q in (np.ones(4)/4,np.array([0.,0.,1.,0.])):
            d=bank.information_gain(F,rng=np.random.default_rng(74),n_samples=512,
                design_weights=q,return_details=True)
            self.assertEqual(d["parameter_information_nats"][0],0.)
            self.assertEqual(d["combined_information_nats"][0],0.)

    def test_pointmass_and_duplicate_representatives_have_zero_theta_entropy(self):
        bank,_,_=common_calibration_bank(8)
        bank.parameter_weights[:]=0.;bank.parameter_weights[:,3]=1.
        bank.parameter_log_weights[:]=-np.inf;bank.parameter_log_weights[:,3]=0.
        F=candidate_from_x(bank,np.linspace(.1,1.3,8))
        q=np.array([0.,0.,0.,1.])
        full=bank.information_gain(F,rng=np.random.default_rng(75),n_samples=128,
            design_weights=q,return_details=True)
        self.assertEqual(full["parameter_entropy_nats"],0.)
        self.assertEqual(full["parameter_information_nats"][0],0.)
        view=bank.design_view(8)
        features=np.stack([F[:,h,view.design_indices[h]] for h in range(4)],axis=1)
        np.testing.assert_array_equal(view.design_indices,np.full((4,8),3))
        duplicate=view.information_gain(features,rng=np.random.default_rng(76),n_samples=128,
            design_weights=q,return_details=True)
        np.testing.assert_array_equal(duplicate["per_hypothesis_parameter_entropy_nats"],np.zeros(4))
        self.assertEqual(duplicate["parameter_information_nats"][0],0.)
        self.assertEqual(duplicate["combined_information_nats"][0],0.)

    def test_design_entropy_aggregates_repeated_structural_identities(self):
        bank,_,_=common_calibration_bank(2)
        bank.parameter_weights[:]=[.75,.25]
        bank.parameter_log_weights[:]=np.log([.75,.25])
        view=bank.design_view(8)
        F=candidate_from_x(bank,[.1,1.3])
        features=np.stack([F[:,h,view.design_indices[h]] for h in range(4)],axis=1)
        d=view.information_gain(features,rng=np.random.default_rng(77),n_samples=512,return_details=True)
        expected=categorical_entropy([.75,.25])
        np.testing.assert_allclose(d["per_hypothesis_parameter_entropy_nats"],np.full(4,expected),atol=1e-14)
        self.assertEqual(d["parameter_nodes_used"],8)
        self.assertEqual(d["parameter_nodes_full"],2)
        self.assertLess(d["parameter_entropy_nats"],np.log(8))

    def test_retained_node_density_matches_independent_analytic_calibration(self):
        cfg=config(2,.25);rng=np.random.default_rng(78)
        F=rng.uniform(.1,1.8,(14,4,2))*np.array([1,1,.1,.1])[None,:,None]
        y=1.1*np.log1p(F[:,2,1]/.1)
        bank=ParametricHypothesisBank(cfg).fit(F,y)
        candidate=F[:2]
        outcomes=np.array([[-.3,.4,1.4],[.1,.8,1.9]])
        indices=np.array([0,1,0])
        family,node=bank._log_predictive_many(candidate,outcomes,sampled_h=2,sampled_node_indices=indices)
        plain=bank._log_predictive_many(candidate,outcomes)
        np.testing.assert_array_equal(family,plain)
        independent=[]
        for index in range(2):
            scalar=HypothesisBank(cfg).fit(F[:,:,index],y)
            independent.append(scalar._log_predictive_many(candidate[:,:,index],outcomes)[:,2,:])
        expected=np.stack(independent,axis=1)[:,indices,np.arange(3)]
        np.testing.assert_allclose(node,expected,rtol=1e-11,atol=1e-12)

    def test_high_sample_chain_rule_against_independent_outcome_quadrature(self):
        bank,training,y=common_calibration_bank(2,1.)
        F=candidate_from_x(bank,[[.15,.60],[.35,.80],[.55,1.00],[.75,1.20]])
        q=np.array([.1,.2,.3,.4])
        outcomes=np.linspace(-2.,5.,16001)
        # Independent scalar NIG implementation and deterministic integration
        # over outcomes supply the reference; no Monte Carlo nuisance values
        # are substituted for a node likelihood.
        node_logs=[]
        for k in range(2):
            scalar=HypothesisBank(bank.config).fit(training[:,:,k],y)
            features=np.broadcast_to(F[0,:,k],(len(outcomes),4))
            node_logs.append(scalar.log_predictive(features,outcomes).T)
        node_logs=np.stack(node_logs,axis=1)
        log_w=bank.parameter_log_weights
        family_log=logsumexp(node_logs+log_w[:,:,None],axis=1)
        global_log=logsumexp(family_log+np.log(q)[:,None],axis=0)
        node_pdf=np.exp(node_logs);family_pdf=np.exp(family_log)
        np.testing.assert_allclose(trapezoid(node_pdf,outcomes,axis=2),np.ones((4,2)),atol=1e-8)
        h_information=float(np.sum(q*trapezoid(family_pdf*(family_log-global_log),outcomes,axis=1)))
        theta_information=float(np.sum(q[:,None]*bank.parameter_weights*
            trapezoid(node_pdf*(node_logs-family_log[:,None,:]),outcomes,axis=2)))
        joint_information=float(np.sum(q[:,None]*bank.parameter_weights*
            trapezoid(node_pdf*(node_logs-global_log),outcomes,axis=2)))
        self.assertAlmostEqual(joint_information,h_information+theta_information,places=12)
        d=bank.information_gain(F,rng=np.random.default_rng(79),n_samples=32768,
            design_weights=q,return_details=True)
        self.assertAlmostEqual(d["information_nats"][0],h_information,delta=.02)
        self.assertAlmostEqual(d["parameter_information_nats"][0],theta_information,delta=.02)
        self.assertAlmostEqual(d["combined_information_nats"][0],joint_information,delta=.02)
        self.assertLessEqual(d["combined_information_nats"][0],d["joint_entropy_nats"]+1e-12)

    def test_split_diagnostics_close_and_entropy_caps_hold(self):
        bank,_,_=common_calibration_bank(8,.25)
        F=candidate_from_x(bank,np.linspace(.1,1.2,8))
        d=bank.information_gain(F,rng=np.random.default_rng(80),n_samples=4,return_details=True)
        np.testing.assert_allclose(d["per_hypothesis_parameter_contributions_nats"].sum(1),d["raw_parameter_information_nats"])
        np.testing.assert_allclose(d["raw_parameter_information_nats"]+d["parameter_clipping_delta_nats"],d["parameter_information_nats"])
        np.testing.assert_allclose(d["per_hypothesis_combined_contributions_nats"].sum(1),d["raw_combined_information_nats"])
        np.testing.assert_allclose(d["raw_combined_information_nats"]+d["combined_clipping_delta_nats"],d["combined_information_nats"])
        np.testing.assert_allclose(d["combined_information_nats"],d["information_nats"]+.25*d["parameter_information_nats"])
        self.assertGreaterEqual(d["parameter_information_nats"][0],0.)
        self.assertLessEqual(d["parameter_information_nats"][0],d["parameter_entropy_nats"])
        self.assertLessEqual(d["combined_information_nats"][0],d["combined_information_upper_bound_nats"])

    def test_invalid_weights_and_nonfinite_candidate_features_are_rejected(self):
        bank,_,_=common_calibration_bank()
        F=candidate_from_x(bank,[.1,1.3])
        for bad in (-.01,np.nan,np.inf,-np.inf,"invalid"):
            with self.subTest(weight=bad),self.assertRaises(ValueError):
                bank.information_gain(F,parameter_information_weight=bad)
        for bad in (np.nan,np.inf,-np.inf,-1.):
            corrupt=F.copy();corrupt[0,1,0]=bad
            with self.subTest(feature=bad),self.assertRaises(ValueError):
                bank.information_gain(corrupt)

    def test_empty_candidates_and_preflight_helper(self):
        bank,_,_=common_calibration_bank()
        rng=np.random.default_rng(81);untouched=np.random.default_rng(81)
        d=bank.information_gain(np.empty((0,4,2)),rng=rng,return_details=True)
        self.assertEqual(d["combined_information_nats"].shape,(0,))
        self.assertEqual(d["per_hypothesis_parameter_contributions_nats"].shape,(0,4))
        self.assertEqual(d["n_samples_used"],0)
        np.testing.assert_array_equal(rng.integers(0,2**62,4),untouched.integers(0,2**62,4))
        check=joint_information_checks(config())
        json.dumps(check,allow_nan=False)
        self.assertTrue(check["passed"])
        self.assertEqual(check["physical_solver_calls"],0)


if __name__=="__main__":
    unittest.main()
