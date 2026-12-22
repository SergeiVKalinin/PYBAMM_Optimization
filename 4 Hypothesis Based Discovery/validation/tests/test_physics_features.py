"""Meaningful feature/grammar checks and a real DFN diagnostic smoke campaign."""
from pathlib import Path
import json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'modules'))
from ah_grammar import (constant_segment,exact_command_features,normalize_program,
    admissible_program,physical_program_key,segment_value,command_segment_features,
    segment_bounds,fit_segment,chebyshev_nodes)
from ah_physics import observed_current_features,build_physics,evaluate_protocol


def configuration():
    return {
        'physics':{'initial_soc':.5,'target_soc':.8,'mesh_points':10,'period_s':5.,
                   'rtol':1e-6,'atol':1e-8,'diagnostic_current_A':30.,
                   'diagnostic_voltage_V':[3.4,4.2]},
        'grammar':{'max_segments':8,'min_duration_s':30.,'max_duration_s':600.,
                   'max_horizon_s':600.,'current_bounds_A':[-15.,0.],
                   'voltage_bounds_V':[3.8,4.2],'lagrange_degree':3,
                   'fourier_harmonics':2,'allowed_modes':['I','V']},
        'experiment':{'probe_duration_s':600.,'time_ref_s':600.,'current_ref_A':5.,
                      'threshold':1.,'observation_rest_s':0.,'enforce_response_limits':True},
    }


def check_features():
    cfg=configuration()
    def holds(spec):
        return {'grammar':'hold','segments':[constant_segment('I',600*d,-5*s,'hold',cfg) for d,s in spec]}
    cases=[([(0.1,3),(.9,0)],[3,.3,.2,.015]),
           ([(.3,2.5),(.7,0)],[2.5,.75,.45,.1125]),
           ([(1,.9)],[.9,.9,0,.45]),
           ([(.7,0),(.3,2)],[2,.6,.3,.51])]
    for spec,expected in cases:
        assert np.allclose(exact_command_features(holds(spec),cfg),expected,atol=1e-12)
    early=holds([(.1,3),(.9,0)]); split=holds([(.05,3),(.05,3),(.9,0)])
    assert physical_program_key(early)==physical_program_key(split)
    assert np.allclose(exact_command_features(early,cfg),exact_command_features(split,cfg),atol=1e-12)
    assert np.allclose(observed_current_features([0,60,60,600],[-15,-15,0,0],cfg),[3,.3,.2,.015])
    assert np.allclose(observed_current_features([0,600],[0,-10],cfg),[2,1,.25,2/3])
    assert np.allclose(observed_current_features([0,600],[5,-5],cfg),[1,.25,0,5/24])
    p=holds([(.2,1),(.1,2),(.3,.5)])
    normalized=normalize_program(p,cfg)
    assert sum(s['duration_s'] for s in normalized['segments'])==600.
    assert admissible_program(normalized,cfg)
    assert [s['coeff'] for s in normalized['segments']]==[s['coeff'] for s in p['segments']]
    # Ramp and Lagrange exact features agree with high-density independent integration.
    for family,coeff in [('ramp',[-2.,-12.]),('lagrange',[-2.,-5.,-10.,-12.]),
                         ('fourier',[-8.,-8.,1.,.2,.3,.1])]:
        segment={'mode':'I','duration_s':600.,'coeff':coeff}
        t=np.linspace(0,600,20001); values=segment_value(segment,family,t/600.)
        expected=observed_current_features(t,values,cfg)
        actual=command_segment_features(segment,family,cfg)
        assert np.allclose(actual,expected,rtol=2e-6,atol=2e-6),(family,actual,expected)
    # Interior overshoot is rejected even when nodal values are within the bounds.
    bad={'grammar':'lagrange','segments':[{'mode':'I','duration_s':600.,'coeff':[0.,-15.,0.,0.]}]}
    assert not admissible_program(bad,cfg)
    print('Feature, discontinuity, duration, polynomial/Fourier and identity checks passed.',flush=True)


def check_numerical_command_identity():
    cfg=configuration()
    first={'grammar':'hold','segments':[
        {'mode':'I','duration_s':212.7516342102842,'coeff':[-7.164501036894567]},
        {'mode':'I','duration_s':387.24836578971576,'coeff':[-7.164501036894567]}]}
    second={'grammar':'hold','segments':[
        {'mode':'I','duration_s':152.79784002674023,'coeff':[-7.164501036894564]},
        {'mode':'I','duration_s':447.20215997325977,'coeff':[-7.164501036894567]}]}
    unsplit={'grammar':'hold','segments':[constant_segment('I',600.,-7.164501036894567,'hold',cfg)]}
    assert physical_program_key(first)==physical_program_key(second)==physical_program_key(unsplit)
    changed={'grammar':'hold','segments':[constant_segment('I',600.,-7.1646,'hold',cfg)]}
    assert physical_program_key(changed)!=physical_program_key(unsplit)
    sharp={'grammar':'hold','segments':[constant_segment('I',.000001,-10.,'hold',cfg),
        constant_segment('I',599.999999,-7.164501036894567,'hold',cfg)]}
    assert physical_program_key(sharp)!=physical_program_key(unsplit)
    different_mode={'grammar':'hold','segments':[constant_segment('V',600.,-7.164501036894567,'hold',cfg)]}
    assert physical_program_key(different_mode)!=physical_program_key(unsplit)
    # A whole ramp and its exactly represented split version share identity.
    for family,coeff in [('ramp',[-2.,-5.]),('lagrange',[-2.,-5.,-4.,-5.])]:
        original={'mode':'I','duration_s':600.,'coeff':coeff}
        whole={'grammar':family,'segments':[original]}
        for fraction in [.05,.3545860570171403,.5,.95]:
            a,_=fit_segment('I',600*fraction,family,lambda x:segment_value(original,family,np.asarray(x)*fraction),cfg)
            b,_=fit_segment('I',600*(1-fraction),family,lambda x:segment_value(original,family,fraction+np.asarray(x)*(1-fraction)),cfg)
            split={'grammar':family,'segments':[a,b]}
            assert physical_program_key(whole)==physical_program_key(split),(family,fraction)
    # All four fixed representations use the same key for a physical affine ramp.
    reference={'grammar':'ramp','segments':[{'mode':'I','duration_s':600.,'coeff':[-2.,-5.]}]}
    for family,coeff in [('lagrange',(-2-3*chebyshev_nodes(3)).tolist()),
                         ('fourier',[-2.,-5.,0.,0.,0.,0.])]:
        p={'grammar':family,'segments':[{'mode':'I','duration_s':600.,'coeff':coeff}]}
        assert physical_program_key(p)==physical_program_key(reference)
    # Fourier harmonic-2 over a whole interval equals harmonic-1 in each half.
    whole={'grammar':'fourier','segments':[{'mode':'I','duration_s':600.,'coeff':[-5.,-5.,0.,0.,.4,0.]}]}
    split={'grammar':'fourier','segments':[{'mode':'I','duration_s':300.,'coeff':[-5.,-5.,.4,0.,0.,0.]},
                                         {'mode':'I','duration_s':300.,'coeff':[-5.,-5.,.4,0.,0.,0.]}]}
    assert physical_program_key(whole)==physical_program_key(split)
    print('Analytic numerical identity checks passed, including observed jitter regression.',flush=True)


def real_smoke():
    cfg=configuration(); ctx=build_physics(cfg)
    rows=[]
    programs={
        'I5':[('I',600.,-5.)],
        'I10':[('I',600.,-10.)],
        'I15':[('I',600.,-15.)],
        'V405':[('V',600.,4.05)],
        'mixed':[('I',300.,-5.),('V',300.,4.05)],
    }
    for name,spec in programs.items():
        p={'grammar':'hold','segments':[constant_segment(m,d,v,'hold',cfg) for m,d,v in spec]}
        rec,trace=evaluate_protocol(p,ctx,name)
        row={k:rec.get(k) for k in ['candidate_id','status','completed','eligible_damage','elapsed_s','dead_mAh','features','max_A','min_V','max_V','final_soc','wall_s','error','max_soc_boundary_jump','max_current_command_error_A','max_voltage_command_error_V']}
        rows.append(row); print(json.dumps(row),flush=True)
        if name=='I5':
            assert rec['completed'] and rec['eligible_damage'],rec
            assert np.allclose(rec['features'],[1,1,0,.5],atol=1e-7)
        if name=='mixed' and rec['completed']:
            assert rec['max_soc_boundary_jump']<1e-5
            assert rec['max_voltage_command_error_V']<1e-5
            assert len(np.unique(trace['segment_index']))==2
        if name in ('I10','I15'):
            assert not rec['completed'] and not rec['eligible_damage']
            assert rec['status']=='physical_event' and rec['elapsed_s']<600.
            assert rec['max_V']<4.20001
    print('Calibration solves:',ctx.calibration['simulator_calls'],flush=True)
    return rows


def real_mixed_grammars():
    cfg=configuration();context=build_physics(cfg)
    programs={
        'ramp':[[-2.,-5.],[3.95,4.05]],
        'lagrange':[[-2.,-5.,-4.,-5.],[3.95,4.,4.02,4.05]],
        'fourier':[[-4.,-4.,.5,.1,.2,.1],[4.,4.05,.005,.002,0.,.001]],
    }
    for family,coeffs in programs.items():
        p={'grammar':family,'segments':[{'mode':m,'duration_s':300.,'coeff':c} for m,c in zip(['I','V'],coeffs)]}
        assert admissible_program(p,cfg)
        r,t=evaluate_protocol(p,context,family+'_mixed')
        print(json.dumps({k:r.get(k) for k in ['candidate_id','status','completed','eligible_damage','elapsed_s','dead_mAh','features','wall_s','max_soc_boundary_jump','max_current_command_error_A','max_voltage_command_error_V']}),flush=True)
        assert r['completed'] and r['eligible_damage'],r
        assert r['max_soc_boundary_jump']<1e-7
        assert r['max_current_command_error_A']<1e-7
        assert r['max_voltage_command_error_V']<1e-7
        assert set(t['mode'])=={0,1}
    print('Nonconstant mixed I/V execution passed for ramps, Lagrange and Fourier.',flush=True)


if __name__=='__main__':
    check_features()
    check_numerical_command_identity()
    if '--real' in sys.argv: real_smoke()
    if '--mixed' in sys.argv: real_mixed_grammars()
