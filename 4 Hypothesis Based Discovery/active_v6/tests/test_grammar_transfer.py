"""Scientific algebra/contract regression tests; no physical simulations."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import ah_grammar as grammar
from ah_actions import action_key, observation_key, observation_time, encode_action, action_encoding_spec
from ah_features import known_current_gate
from ah_physics import _command_value, _readout_tolerance_s


def configuration(full=False):
    return dict(grammar=dict(max_segments=8,min_duration_s=60.,max_duration_s=600.,max_horizon_s=600.,
                current_bounds_A=[-15.,0.],voltage_bounds_V=[3.4,4.2],allowed_modes=["I","V"],
                lagrange_degree=5 if full else 3,fourier_harmonics=4 if full else 2,
                operator_regime="structural"),
                experiment=dict(probe_duration_s=600.,readout_times_s=[150.,300.,450.,600.],
                current_ref_A=5.,time_ref_s=600.,threshold=1.,charge_gate_Ah=1.5),
                search=dict(initial_size=32,encoder_segment_samples=64 if full else 32))


def segment(family,cfg,rng,mode="I",width=600.):
    value=grammar.random_segment(family,cfg,rng,mode=mode)
    value["duration_s"]=width
    return value


class ExactRestrictionTests(unittest.TestCase):
    def test_every_family_and_order_preserves_restricted_command(self):
        rng=np.random.default_rng(3817)
        grid=np.linspace(0.,1.,1001)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                for _ in range(8):
                    source=segment(family,cfg,rng)
                    left,right=sorted(rng.uniform(.01,.99,2))
                    child=grammar.restrict_segment(source,family,left,right,cfg)
                    np.testing.assert_allclose(grammar.segment_value(child,family,grid),
                        grammar.segment_value(source,family,left+(right-left)*grid),rtol=0,atol=2e-12)
                    self.assertAlmostEqual(child["duration_s"],source["duration_s"]*(right-left),places=12)

    def test_short_prefix_is_not_repaired_or_mutated(self):
        cfg=configuration(True);rng=np.random.default_rng(17)
        source=segment("fourier",cfg,rng)
        program=dict(grammar="fourier",segments=[source],observation_time_s=3.)
        original=copy.deepcopy(program)
        prefix=grammar.truncate_protocol(program,3.,cfg)
        self.assertEqual(program,original)
        self.assertEqual(grammar.duration(prefix),3.)
        self.assertTrue(grammar.validate_protocol(prefix,cfg,executed=True))
        with self.assertRaises(ValueError): grammar.validate_protocol(prefix,cfg)
        np.testing.assert_allclose(grammar.segment_value(prefix["segments"][0],"fourier",np.linspace(0,1,41)),
            grammar.segment_value(source,"fourier",np.linspace(0,3/600,41)),rtol=0,atol=2e-12)
        encoded=encode_action(program,cfg)
        self.assertEqual(encoded[3],3/600)
        self.assertEqual(encoded[-1],3/600)

    def test_compatible_fourier_split_merge_is_exact(self):
        cfg=configuration(True);rng=np.random.default_rng(2)
        source=segment("fourier",cfg,rng)
        source["phase"]=[.11,.89]
        left=grammar.restrict_segment(source,"fourier",0.,.31,cfg)
        right=grammar.restrict_segment(source,"fourier",.31,1.,cfg)
        merged,error=grammar.merge_segments(left,right,"fourier",cfg)
        self.assertEqual(error,0.)
        np.testing.assert_allclose(grammar.segment_value(merged,"fourier",np.linspace(0,1,1001)),
                                   grammar.segment_value(source,"fourier",np.linspace(0,1,1001)),rtol=0,atol=1e-13)

    def test_incompatible_merge_exposes_approximation(self):
        cfg=configuration()
        a=grammar.constant_segment("I",300.,-3.,"hold",cfg)
        b=grammar.constant_segment("I",300.,-9.,"hold",cfg)
        _,error=grammar.merge_segments(a,b,"hold",cfg)
        self.assertGreater(error,2.)
        with self.assertRaises(ValueError):
            grammar.merge_segments(a,grammar.constant_segment("V",300.,4.,"hold",cfg),"hold",cfg)


class IdentityAndEncodingTests(unittest.TestCase):
    def test_shared_hold_anchors_are_cross_family_identical(self):
        for full in (False,True):
            cfg=configuration(full)
            pools={family:grammar.make_initial_protocols(family,cfg,np.random.default_rng(42))
                   for family in grammar.GRAMMARS}
            for index in range(cfg["search"]["initial_size"]):
                reference=pools["hold"][index]
                reference["observation_time_s"]=[150.,300.,450.,600.][index%4]
                for family in grammar.GRAMMARS:
                    candidate=pools[family][index]
                    candidate["observation_time_s"]=reference["observation_time_s"]
                    self.assertEqual(grammar.physical_program_key(reference),grammar.physical_program_key(candidate))
                    self.assertEqual(observation_key(reference,cfg),observation_key(candidate,cfg))
                    np.testing.assert_array_equal(encode_action(reference,cfg),encode_action(candidate,cfg))

    def test_split_does_not_create_a_new_physical_command(self):
        rng=np.random.default_rng(981)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                source=segment(family,cfg,rng)
                original=dict(grammar=family,segments=[source])
                split=dict(grammar=family,segments=[grammar.restrict_segment(source,family,0.,.42,cfg),
                                                   grammar.restrict_segment(source,family,.42,1.,cfg)])
                self.assertNotEqual(grammar.protocol_key(original),grammar.protocol_key(split))
                self.assertEqual(grammar.physical_program_key(original),grammar.physical_program_key(split))
                for stop in (100.,252.,450.,600.):
                    self.assertEqual(grammar.physical_program_key(original,until_s=stop),
                                     grammar.physical_program_key(split,until_s=stop))

    def test_explicit_prefix_and_implicit_prefix_have_same_identity(self):
        cfg=configuration(True);rng=np.random.default_rng(14)
        for family in grammar.GRAMMARS:
            p=dict(grammar=family,segments=[segment(family,cfg,rng,width=280.),segment(family,cfg,rng,width=320.)])
            for stop in (3.,150.,280.,300.,599.9999999999999):
                prefix=grammar.truncate_protocol(p,stop,cfg)
                self.assertEqual(grammar.physical_program_key(p,until_s=stop),grammar.physical_program_key(prefix))

    def test_phase_variants_are_not_identity_collisions(self):
        cfg=configuration();s=dict(mode="I",duration_s=600.,coeff=[-10.,-8.,.4,.1,.2,-.1],phase=[0.,1.])
        a=dict(grammar="fourier",segments=[s]);b=copy.deepcopy(a);b["segments"][0]["phase"]=[.2,.7]
        self.assertNotEqual(grammar.physical_program_key(a),grammar.physical_program_key(b))
        self.assertFalse(np.array_equal(encode_action(a,cfg),encode_action(b,cfg)))

    def test_future_suffix_does_not_affect_observation_or_encoder(self):
        cfg=configuration(True);rng=np.random.default_rng(44)
        for family in grammar.GRAMMARS:
            a=dict(grammar=family,segments=[segment(family,cfg,rng,width=150.),segment(family,cfg,rng,width=450.)],observation_time_s=150.)
            b=copy.deepcopy(a);b["segments"][1]=segment(family,cfg,rng,mode="V",width=450.)
            self.assertEqual(observation_key(a,cfg),observation_key(b,cfg))
            self.assertNotEqual(action_key(a,cfg),action_key(b,cfg))
            np.testing.assert_array_equal(encode_action(a,cfg),encode_action(b,cfg))

    def test_encoder_dimensions_and_short_terminal_piece(self):
        for full in (False,True):
            cfg=configuration(full);rng=np.random.default_rng(109)
            expected=545 if full else 289
            self.assertEqual(action_encoding_spec(cfg)["input_dimension"],expected)
            for family in grammar.GRAMMARS:
                p=dict(grammar=family,segments=[segment(family,cfg,rng,width=140.),segment(family,cfg,rng,width=460.)],observation_time_s=150.)
                encoded=encode_action(p,cfg);n=cfg["search"]["encoder_segment_samples"]
                self.assertEqual(encoded.shape,(expected,))
                self.assertEqual(encoded[n+4+3],10/600)
                np.testing.assert_array_equal(encoded[2*(n+4):-1],0.)

    def test_binary_endpoint_tolerance_keeps_requested_readout(self):
        cfg=configuration();p=dict(grammar="hold",segments=[dict(mode="I",duration_s=599.9999999999999,coeff=[-12.])],observation_time_s=600.)
        before=copy.deepcopy(p)
        self.assertEqual(observation_time(p,cfg),600.)
        self.assertLess(600.-grammar.duration(p),_readout_tolerance_s(grammar.duration(p)))
        self.assertEqual(encode_action(p,cfg)[-1],1.)
        self.assertIsNotNone(known_current_gate(p,cfg))
        self.assertEqual(p,before)
        bad=copy.deepcopy(p);bad["observation_time_s"]=600.01
        with self.assertRaises(ValueError): observation_time(bad,cfg)


class BoundsAndIntegrationTests(unittest.TestCase):
    def test_continuous_overshoot_is_rejected(self):
        cfg=configuration()
        for mode,coeff in [("I",[-15.,0.,0.,-15.]),("V",[3.4,4.2,4.2,3.4])]:
            p=dict(grammar="lagrange",segments=[dict(mode=mode,duration_s=600.,coeff=coeff)])
            self.assertTrue(grammar.validate_protocol(p,cfg))
            self.assertFalse(grammar.admissible_program(p,cfg))

    def test_conservative_phase_bounds_enclose_dense_realization(self):
        rng=np.random.default_rng(771)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                for _ in range(12):
                    s=segment(family,cfg,rng)
                    if family=="fourier":
                        left,right=sorted(rng.uniform(.01,.99,2));s["phase"]=[left,right]
                    values=grammar.segment_value(s,family,np.linspace(0.,1.,6001))
                    lower,upper=grammar.segment_bounds(s,family)
                    self.assertLessEqual(lower,float(values.min())+1e-10)
                    self.assertGreaterEqual(upper,float(values.max())-1e-10)
                    exact_lower,exact_upper=grammar.segment_bounds(s,family,conservative_fourier=False)
                    self.assertLessEqual(exact_lower,float(values.min())+1e-10)
                    self.assertGreaterEqual(exact_upper,float(values.max())-1e-10)

    def test_analytic_integrals_match_independent_quadrature(self):
        rng=np.random.default_rng(59)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                s=segment(family,cfg,rng)
                if family=="fourier": s["phase"]=[.21,.83]
                for left,right in [(0.,1.),(.11,.72),(.4,.40000001)]:
                    expected=quad(lambda t:_command_value(s,family,t),left,right,epsabs=1e-12,epsrel=1e-12)[0]
                    self.assertAlmostEqual(grammar.segment_integral(s,family,left,right),expected,delta=2e-11)

    def test_physics_decoder_tracks_every_phase_aware_grammar(self):
        rng=np.random.default_rng(63);grid=np.linspace(0.,1.,257)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                s=segment(family,cfg,rng)
                if family=="fourier":s["phase"]=[.13,.76]
                np.testing.assert_allclose(_command_value(s,family,grid),grammar.segment_value(s,family,grid),rtol=0,atol=2e-12)

    def test_phase_aware_known_gate_matches_time_domain_integral(self):
        cfg=configuration(True)
        coeff=[-12.,-8.,.7,.3,-.2,.1,.08,-.04,.02,.03]
        a,b=.15,.8
        s=dict(mode="I",duration_s=600.,coeff=coeff,phase=[a,b])
        p=dict(grammar="fourier",segments=[s],observation_time_s=600.)
        def current(t):
            u=a+(b-a)*t/600
            result=coeff[0]+(coeff[1]-coeff[0])*u
            for k in range(1,5):result+=coeff[2*k]*np.sin(2*np.pi*k*u)+coeff[2*k+1]*(np.cos(2*np.pi*k*u)-1)
            return result
        self.assertTrue(grammar.admissible_program(p,cfg))
        crossing=brentq(lambda t:quad(lambda z:-current(z)/3600,0.,t,epsabs=1e-12)[0]-1.5,0.,600.)
        expected=quad(lambda t:(-current(t)/5)**2/3600,crossing,600.,epsabs=1e-12)[0]
        self.assertAlmostEqual(known_current_gate(p,cfg),expected,delta=1e-10)
        p["observation_time_s"]=150.
        self.assertEqual(known_current_gate(p,cfg),0.)

    def test_legacy_current_functionals_respect_restriction(self):
        cfg=configuration(True);rng=np.random.default_rng(191)
        for family in grammar.GRAMMARS:
            s=segment(family,cfg,rng)
            prefix=grammar.restrict_segment(s,family,0.,.37,cfg)
            first=grammar.command_segment_features(s,family,cfg,start_s=20.,executed_duration_s=222.)
            second=grammar.command_segment_features(prefix,family,cfg,start_s=20.)
            np.testing.assert_allclose(first,second,rtol=1e-10,atol=1e-10)


class OperatorsTests(unittest.TestCase):
    def test_all_eligible_operators_preserve_fixed_proposal_contract(self):
        rng=np.random.default_rng(817)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                p=dict(grammar=family,segments=[segment(family,cfg,rng,mode=m,width=200.) for m in ("V","V","I")],observation_time_s=450.)
                original=copy.deepcopy(p)
                operators=["levels","duration","mode","insert","extend","delete","split","merge","reorder"]
                if family=="fourier":operators.append("phase")
                for operator in operators:
                    child,metadata=grammar.mutate_protocol(p,cfg,rng,operator=operator)
                    self.assertEqual(metadata["operator"],operator)
                    self.assertTrue(grammar.validate_protocol(child,cfg))
                    self.assertAlmostEqual(grammar.duration(child),600.,places=9)
                    self.assertEqual(child["observation_time_s"],450.)
                    self.assertTrue(metadata["operator_events"])
                    self.assertIn("duration_repair",metadata)
                for operator in ("block","within","coefficients"):
                    child,metadata=grammar.crossover_protocol(p,p,cfg,rng,operator=operator)
                    self.assertEqual(metadata["operator"],"crossover_"+operator)
                    self.assertTrue(grammar.validate_protocol(child,cfg))
                    self.assertAlmostEqual(grammar.duration(child),600.,places=9)
                    self.assertTrue(metadata["operator_events"])
                self.assertEqual(p,original)
                with self.assertRaises(ValueError):grammar.mutate_protocol(p,cfg,rng,operator="global_duration")

    def test_random_proposals_have_continuous_certificates(self):
        rng=np.random.default_rng(93)
        for full in (False,True):
            cfg=configuration(full)
            for family in grammar.GRAMMARS:
                for _ in range(15):
                    p=grammar.sample_protocol(family,cfg,rng)
                    self.assertTrue(grammar.admissible_program(p,cfg),(family,p))
                    self.assertAlmostEqual(grammar.duration(p),600.,places=9)
                    self.assertTrue(all(0.<s.get("parameter_sampling_scale",1.)<=1. for s in p["segments"]))

    def test_crossover_repairs_are_visible_and_not_claimed_as_exact_time_inheritance(self):
        cfg=configuration();rng=np.random.default_rng(0)
        p=dict(grammar="ramp",segments=[dict(mode="I",duration_s=60.,coeff=[-3.,-5.]),
                                          dict(mode="I",duration_s=540.,coeff=[-5.,-2.])])
        seen_repair=False
        for _ in range(12):
            child,metadata=grammar.crossover_protocol(p,p,cfg,rng,operator="within")
            self.assertTrue(metadata["exact_restriction_before_repair"])
            self.assertAlmostEqual(grammar.duration(child),600.,places=9)
            seen_repair |= metadata["duration_bounds_applied"]
        self.assertTrue(seen_repair)


if __name__=="__main__":
    unittest.main(verbosity=2)


