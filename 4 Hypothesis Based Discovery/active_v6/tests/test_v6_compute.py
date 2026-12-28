"""Cache correctness: causal identities, mutable inputs, and independent outputs."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.polynomial import Polynomial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ah_grammar as grammar
from ah_actions import encode_action, observation_key


def config():
    return dict(grammar=dict(max_segments=8, min_duration_s=60., max_duration_s=600.,
        max_horizon_s=600., current_bounds_A=[-15.,0.], voltage_bounds_V=[3.4,4.2],
        lagrange_degree=5, fourier_harmonics=4),
        experiment=dict(probe_duration_s=600.), search=dict(encoder_segment_samples=64))


def lagrange_segment():
    return dict(mode="I", duration_s=600., coeff=[-4.,-4.8,-5.2,-4.3,-3.8,-4.5])


class CacheCorrectnessTests(unittest.TestCase):
    def test_lagrange_cached_polynomial_matches_original_basis_arithmetic(self):
        segment=lagrange_segment(); coefficients=segment["coeff"]
        nodes=grammar.chebyshev_nodes(len(coefficients)-1)
        expected=Polynomial([0.])
        for j, value in enumerate(coefficients):
            basis=Polynomial([1.])
            for k in range(len(coefficients)):
                if k != j:
                    basis *= Polynomial([-nodes[k],1.])/(nodes[j]-nodes[k])
            expected += value*basis
        actual=grammar._segment_polynomial(segment,"lagrange")
        np.testing.assert_array_equal(actual.coef,expected.coef)
        actual.coef[:] = 999.  # A caller cannot modify a shared Polynomial.
        np.testing.assert_array_equal(grammar._segment_polynomial(segment,"lagrange").coef,expected.coef)

    def test_mutating_a_waveform_does_not_reuse_stale_identity_bounds_or_roots(self):
        segment=lagrange_segment(); program=dict(grammar="lagrange",segments=[segment])
        key=grammar.physical_program_key(program)
        bounds=grammar.segment_bounds(segment,"lagrange")
        points=grammar.segment_critical_points(segment,"lagrange")
        points.append(.1234567)
        self.assertNotIn(.1234567,grammar.segment_critical_points(segment,"lagrange"))
        segment["coeff"][0]-=1.
        self.assertNotEqual(key,grammar.physical_program_key(program))
        self.assertNotEqual(bounds,grammar.segment_bounds(segment,"lagrange"))
        segment["coeff"][0]+=1.
        self.assertEqual(key,grammar.physical_program_key(program))

    def test_encoding_cache_tracks_readout_bounds_and_samples_and_cannot_be_poisoned(self):
        cfg=config(); program=dict(grammar="lagrange",segments=[lagrange_segment()],observation_time_s=300.)
        reference=encode_action(program,cfg)
        changed=encode_action(program,cfg); changed[:]=-99.
        np.testing.assert_array_equal(encode_action(program,cfg),reference)
        program["observation_time_s"]=150.
        self.assertEqual(encode_action(program,cfg)[-1],.25)
        self.assertFalse(np.array_equal(encode_action(program,cfg),reference))
        program["observation_time_s"]=300.
        cfg["grammar"]["current_bounds_A"]=[-30.,0.]
        self.assertFalse(np.array_equal(encode_action(program,cfg),reference))
        cfg["search"]["encoder_segment_samples"]=32
        self.assertEqual(len(encode_action(program,cfg)),8*36+1)

    def test_cached_fourier_phase_and_prefix_identity_remain_distinct(self):
        cfg=config()
        p=dict(grammar="fourier",segments=[dict(mode="I",duration_s=150.,
            coeff=[-8.,-7.,.1,.2,.03,-.02,.01,.02,.01,0.],phase=[.1,.8]),
            grammar.constant_segment("I",450.,-5.,"fourier",cfg)],observation_time_s=150.)
        q=copy.deepcopy(p); q["segments"][1]["coeff"][0]=-6.
        self.assertNotEqual(grammar.physical_program_key(p),grammar.physical_program_key(q))
        self.assertEqual(observation_key(p,cfg),observation_key(q,cfg))
        np.testing.assert_array_equal(encode_action(p,cfg),encode_action(q,cfg))
        q=copy.deepcopy(p); q["segments"][0]["phase"]=[.2,.8]
        self.assertNotEqual(observation_key(p,cfg),observation_key(q,cfg))
        self.assertFalse(np.array_equal(encode_action(p,cfg),encode_action(q,cfg)))

    def test_invalid_mutated_waveform_is_checked_after_valid_cache_hit(self):
        cfg=config(); p=dict(grammar="lagrange",segments=[lagrange_segment()],observation_time_s=600.)
        self.assertTrue(grammar.admissible_program(p,cfg))
        grammar.physical_program_key(p); encode_action(p,cfg)
        p["segments"][0]["coeff"][0]=100.
        self.assertFalse(grammar.admissible_program(p,cfg))
        p["segments"][0]["duration_s"]=0.
        with self.assertRaises(ValueError):
            grammar.physical_program_key(p)
        with self.assertRaises(ValueError):
            encode_action(p,cfg)


if __name__=="__main__":
    unittest.main(verbosity=2)
