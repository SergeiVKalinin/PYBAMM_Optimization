"""Meaningful numerical checks of the active GA/DKL integration on synthetic responses.

These checks are not battery experiments or evidence for any physical hypothesis.
"""
import copy
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"modules"))
from ah_grammar import (sample_protocol, normalize_program, admissible_program,
                        physical_program_key, exact_command_features)
from ah_search import fit_response_dkl, propose_informative
from ah_hypotheses import HypothesisBank


def config():
    return dict(
        experiment=dict(probe_duration_s=600., current_ref_A=5., time_ref_s=600., threshold=1.),
        grammar=dict(max_segments=5, min_duration_s=30., max_duration_s=600., max_horizon_s=600.,
                     current_bounds_A=[-12.,0.],voltage_bounds_V=[3.4,4.2],
                     lagrange_degree=3,fourier_harmonics=2,allowed_modes=["I","V"]),
        search=dict(population_size=12,ga_generations=1,batch_size=1,dkl_steps=20,
                    response_draws=3,info_samples=20,dkl_min_train=4),
    )


def synthetic_records(cfg, seed=123):
    rng=np.random.default_rng(seed)
    rows=[]
    while len(rows)<22:
        p=normalize_program(sample_protocol("hold",cfg,rng),cfg)
        if not admissible_program(p,cfg):
            continue
        # A cheap correlated response toy for exercising DKL. It is explicitly
        # not presented as an electrochemical or physical damage model.
        current=copy.deepcopy(p)
        for s in current["segments"]:
            if s["mode"]=="V":
                s["mode"]="I"
                s["coeff"]=[-15.*(s["coeff"][0]-3.4)]
        f=exact_command_features(current,cfg)
        valid=(len(rows)%7!=0)
        rows.append(dict(protocol=p, features=f.tolist() if valid else None,
                         completed=valid,eligible_damage=valid,validity=valid,
                         physical_program_key=physical_program_key(p)))
    return rows


class SearchIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=config();cls.records=synthetic_records(cls.cfg)
        cls.model=fit_response_dkl(cls.records,cls.cfg,19)

    def test_joint_training_and_correlated_covariance(self):
        d=self.model.diagnostics
        self.assertGreater(d["encoder_parameter_change_l2"],1e-5)
        self.assertLess(d["best_nll"],d["nll"][0])
        b=np.array(d["output_correlation"])
        self.assertGreater(np.linalg.eigvalsh(b).min(),0.)
        self.assertGreater(np.max(np.abs(b-np.eye(4))),1e-3)
        self.assertEqual(d["invalid_count"],4)

    def test_command_override_and_validity_labels(self):
        p=dict(grammar="hold",segments=[dict(mode="I",duration_s=200.,coeff=[-10.]),
                                         dict(mode="I",duration_s=400.,coeff=[-2.])])
        truth=exact_command_features(p,self.cfg)
        mean,std=self.model.predict([p])
        np.testing.assert_allclose(mean[0],truth,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(std,np.zeros((1,4)))
        samples=self.model.sample_features([p],7,np.random.default_rng(1))
        np.testing.assert_allclose(samples[0],np.repeat(truth[None,:],7,axis=0))
        probs=self.model.valid_probability([r["protocol"] for r in self.records])
        self.assertTrue(np.all((probs>0)&(probs<1)))
        self.assertLess(probs[0],1.)

    def test_ga_information_selection_and_reproducibility(self):
        complete=[r for r in self.records if r["completed"]]
        F=np.array([r["features"] for r in complete])
        y=.1+.4*F[:,3]+.025*np.random.default_rng(4).normal(size=len(F))
        bank=HypothesisBank(self.cfg).fit(F,y)
        archive=[r["protocol"] for r in self.records]
        observed={physical_program_key(p) for p in archive}
        selected,rows=propose_informative(archive,observed,self.model,bank,"hold",self.cfg,42,1)
        self.assertEqual(len(selected),1)
        key=physical_program_key(selected[0])
        self.assertNotIn(key,observed)
        chosen=[r for r in rows if r["selected"]]
        self.assertEqual(len(chosen),1)
        self.assertEqual(chosen[0]["selected_rank"],1)
        self.assertTrue(chosen[0]["dkl_active"])
        self.assertGreaterEqual(chosen[0]["expected_information_nats"],0.)
        self.assertTrue(any(r["operator"]=="archive_rescore" for r in rows))
        selected2,rows2=propose_informative(archive,observed,self.model,bank,"hold",self.cfg,42,1)
        self.assertEqual(physical_program_key(selected2[0]),key)
        np.testing.assert_allclose([r["acquisition"] for r in rows],
                                   [r["acquisition"] for r in rows2],atol=1e-12,rtol=1e-12)

    def test_no_silent_warmup_fallback(self):
        with self.assertRaisesRegex(ValueError,"valid completed responses"):
            fit_response_dkl(self.records[:2],self.cfg,9)


if __name__=="__main__":
    unittest.main(verbosity=2)
