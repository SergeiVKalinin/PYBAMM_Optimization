"""Focused synthetic checks; no battery simulation or scientific results."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "posthoc_features.py"
spec = importlib.util.spec_from_file_location("posthoc_features", MODULE)
features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)


def protocol(grammar="hold", mode="I", level=-2., seconds=60.):
    coefficients = {"hold":[level], "ramp":[level,level], "lagrange":[level]*4,
                    "fourier":[level,level,0.,0.,0.,0.]}[grammar]
    return {"grammar":grammar,"segments":[{"mode":mode,"duration_s":seconds,"coeff":coefficients}]}


def trace_blocks(voltage, current=None, seconds=60., mode=0):
    if current is None:
        current = [-2.]*len(voltage)
    t, v, i, seg, soc = [],[],[],[],[]
    for j,(vv,ii) in enumerate(zip(voltage,current)):
        t.extend([j*seconds,(j+1)*seconds]);v.extend([vv,vv]);i.extend([ii,ii]);seg.extend([j,j])
        soc.extend([.2+.6*j/len(voltage),.2+.6*(j+1)/len(voltage)])
    data = dict(t_s=np.array(t),I_A=np.array(i),V_V=np.array(v),soc=np.array(soc),
                mode=np.full(len(t),mode),segment_index=np.array(seg))
    data["command"] = data["I_A"].copy() if mode==0 else data["V_V"].copy()
    return data


class FeatureTests(unittest.TestCase):
    def test_charge_sign_and_current_squared_integral(self):
        d=trace_blocks([3.9,4.1],[-2.,4.],seconds=10.)
        f,_,_=features.extract_features(d,protocol())
        self.assertAlmostEqual(f["desc__charge_Ah"],20/3600)
        self.assertAlmostEqual(f["desc__discharge_Ah"],40/3600)
        self.assertAlmostEqual(f["desc__current_dose_A2min"],40/60)
        self.assertAlmostEqual(f["base__duration_min"],20/60)

    def test_boundary_is_not_an_interpolation_interval(self):
        d=trace_blocks([3.8,4.2],[-2.,-4.],seconds=10.)
        f,_,info=features.extract_features(d,protocol())
        self.assertEqual(info["valid_intervals"],2)
        self.assertAlmostEqual(f["desc__current_dose_A2min"],200/60)
        self.assertAlmostEqual(f["a__squared_dose_4p0"],.2**2*10/60)
        self.assertAlmostEqual(f["desc__above4_min"],10/60)

    def test_exact_memory_for_constant_interval_signal(self):
        dt=np.array([10.,20.]);x=np.ones(2)*3.;tau=15.
        avg=features.memory_interval_average(x,dt,tau)
        expected=3*(30-tau*(1-np.exp(-30/tau)))
        self.assertAlmostEqual(np.dot(avg,dt),expected,places=12)

    def test_memory_distinguishes_order_at_equal_dose(self):
        a=features.extract_features(trace_blocks([4.2,4.2,3.8,3.8]),protocol())[0]
        b=features.extract_features(trace_blocks([4.2,3.8,4.2,3.8]),protocol())[0]
        self.assertAlmostEqual(a["a__squared_dose_4p0"],b["a__squared_dose_4p0"])
        self.assertGreater(a["a__memory_4p0_60"],b["a__memory_4p0_60"])

    def test_damage_channels_are_never_predictors(self):
        d=trace_blocks([3.9,4.1])
        first=features.extract_features(d,protocol())[0]
        for name in ("gross_rate_mAh_s","gross_mAh","net_rate_mAh_s","plated_mAh", "dead_mAh",
                     "local_plating_peak_mol_m3","negative_surface_potential_V"):
            d[name]=np.full(len(d["t_s"]),np.nan)
        second=features.extract_features(d,protocol())[0]
        self.assertEqual(first,second)

    def test_command_features_do_not_use_realized_duration(self):
        p=protocol(seconds=120.)
        a=features.extract_features(trace_blocks([3.9],seconds=20.),p)[0]
        b=features.extract_features(trace_blocks([3.9],seconds=40.),p)[0]
        self.assertEqual({k:v for k,v in a.items() if k.startswith("cmd__")},
                         {k:v for k,v in b.items() if k.startswith("cmd__")})
        self.assertNotEqual(a["base__duration_min"],b["base__duration_min"])

    def test_constant_special_cases_have_identical_command_features(self):
        for mode,level in (("I",-2.),("V",4.05)):
            reference=features.command_features(protocol("hold",mode,level))[0]
            for grammar in ("ramp","lagrange","fourier"):
                actual=features.command_features(protocol(grammar,mode,level))[0]
                self.assertEqual(set(reference),set(actual))
                np.testing.assert_allclose(list(reference.values()),list(actual.values()),atol=1e-10,rtol=1e-10)

    def test_equivalence_key_retains_narrow_motif(self):
        d=trace_blocks([4.0],seconds=1.)
        d={k:np.interp([0,.1,.2,.3,1],d["t_s"],v) for k,v in d.items()}
        flat=features.executed_command_key(d)
        d["command"][2]=-10.
        self.assertNotEqual(flat,features.executed_command_key(d))

    def test_constant_splitting_and_tiny_boundary_gap_are_grouped(self):
        a=trace_blocks([4.0],seconds=20.)
        b=trace_blocks([4.0,4.0],seconds=10.)
        b["t_s"]=b["t_s"].astype(float)
        b["t_s"][2]+=1e-8
        self.assertEqual(features.executed_command_key(a),features.executed_command_key(b))

    def test_bad_electrical_trace_is_rejected(self):
        d=trace_blocks([4.0]);d["V_V"][0]=np.nan
        with self.assertRaises(ValueError):features.extract_features(d,protocol())
        d=trace_blocks([4.0,4.0]);d["t_s"][2:]+=1.
        with self.assertRaises(ValueError):features.extract_features(d,protocol())

    def test_catalog_has_declared_groups_and_non_temporal_baseline(self):
        f,catalog,_=features.extract_features(trace_blocks([3.9,4.1]),protocol())
        self.assertEqual(len(f),len(catalog));self.assertEqual(set(f),{x["name"] for x in catalog})
        counts={group:sum(c["group"]==group for c in catalog) for group in
                ("baseline","descriptor","A","B","C","command")}
        self.assertEqual(counts,dict(baseline=1,descriptor=16,A=43,B=44,C=88,command=15))
        chosen=[x for x in catalog if x.get("exposure_baseline")]
        self.assertEqual(len(chosen),8)
        self.assertTrue(all(x["group"]=="descriptor" for x in chosen))


if __name__ == "__main__":
    unittest.main()
