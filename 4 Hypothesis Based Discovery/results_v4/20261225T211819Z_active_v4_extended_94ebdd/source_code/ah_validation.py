"""Preflight checks and clearly labeled synthetic feature-oracle evaluation."""
from __future__ import annotations
import copy
import json
import time
from pathlib import Path
import numpy as np


def algebra_checks(config, repetitions=24):
    from ah_grammar import (GRAMMARS, sample_protocol, restrict_segment, segment_value,
                            physical_program_key, constant_segment, mutate_protocol,
                            crossover_protocol, admissible_program)
    from ah_actions import with_readout, observation_key, encode_action
    rng=np.random.default_rng(20261225)
    errors=[]; checked=0
    for degree,harmonics in [(3,2),(5,4)]:
        cfg=copy.deepcopy(config);cfg['grammar'].update(lagrange_degree=degree,fourier_harmonics=harmonics)
        for family in GRAMMARS:
            for _ in range(repetitions):
                p=sample_protocol(family,cfg,rng)
                s=p['segments'][0];a,b=sorted(rng.uniform(0,1,2))
                piece=restrict_segment(s,family,a,b,cfg)
                u=np.linspace(0,1,201)
                error=float(np.max(np.abs(segment_value(piece,family,u)-segment_value(s,family,a+(b-a)*u))))
                errors.append(error)
                if error>1e-9:raise AssertionError('Exact restriction changed the command')
                child,_=mutate_protocol(p,cfg,rng)
                other=sample_protocol(family,cfg,rng)
                cross,_=crossover_protocol(p,other,cfg,rng)
                for proposed in (p,child,cross):
                    if abs(sum(s['duration_s'] for s in proposed['segments'])-600)>1e-8:
                        raise AssertionError('Fixed-horizon operator changed the probe duration')
                checked+=1
    cfg=copy.deepcopy(config)
    a={'grammar':'hold','segments':[constant_segment('I',600.,-4.,'hold',cfg)]}
    b={'grammar':'hold','segments':[constant_segment('I',300.,-4.,'hold',cfg),constant_segment('I',300.,-4.,'hold',cfg)]}
    if physical_program_key(a)!=physical_program_key(b):raise AssertionError('Equivalent hold splits have different physical identity')
    b=with_readout(b,cfg,value=150.)
    c=copy.deepcopy(b);c['segments'][-1]['coeff']=[-7.]
    if observation_key(b,cfg)!=observation_key(c,cfg):raise AssertionError('Future suffix changed observation identity')
    if not np.allclose(encode_action(b,cfg),encode_action(c,cfg),atol=0,rtol=0):
        raise AssertionError('Future suffix leaked into causal encoder')
    return dict(status='passed',cases=checked,orders_tested=[[3,2],[5,4]],
                maximum_restriction_error=max(errors),physical_and_prefix_identity=True)


def inference_checks(config):
    from ah_hypotheses import HypothesisBank
    rng=np.random.default_rng(1979)
    bank=HypothesisBank(config)
    original=bank.weights.copy()
    q=bank.design_weights(.2)
    np.testing.assert_allclose(q,.8*original+.05)
    np.testing.assert_array_equal(bank.weights,original)
    zero=bank.information_gain(np.zeros((3,4)),rng,n_samples=48,design_weights=q)
    np.testing.assert_allclose(zero,0.,atol=1e-10)
    scales=np.asarray(bank.feature_scales)
    x=rng.uniform(.2,2.,(24,4)); F=scales*np.expm1(x);y=1.2*x[:,1]
    bank.fit(F,y);p=bank.weights.copy();q=bank.design_weights(.2)
    if np.any(q<.05-1e-14):raise AssertionError('Design floor failed')
    candidates=scales*np.expm1(rng.uniform(.2,2.,(12,4)))
    value=bank.information_gain(candidates,np.random.default_rng(9),n_samples=48,design_weights=q)
    if not np.all(np.isfinite(value)) or np.any(value<0):raise AssertionError('Invalid acquisition')
    np.testing.assert_array_equal(bank.weights,p)
    eps0=bank.information_gain(candidates,np.random.default_rng(10),n_samples=48,design_weights=bank.design_weights(0.))
    original0=bank.information_gain(candidates,np.random.default_rng(10),n_samples=48)
    np.testing.assert_allclose(eps0,original0,atol=1e-12)
    return dict(status='passed',zero_information_for_identical_predictions=True,
                design_does_not_mutate_scientific_posterior=True,epsilon_zero_equivalence=True,
                planted_c008_probability=float(p[1]),minimum_design_weight=float(q.min()),
                largest_design_information=float(value.max()))


def synthetic_recovery(config, output_dir):
    """Abstract descriptor-oracle tests; no PyBaMM calls and no DKL claim.

    The independently varied synthetic feature matrix is not asserted to be
    realizable by a battery. This isolates selection/evidence logic and tests
    four planted mean laws plus a deliberately missing mean law.
    """
    from ah_hypotheses import HypothesisBank, HYPOTHESIS_NAMES
    from ah_reporting import save_json
    full=config['profile'] in {'EXTENDED','FULL'}
    repetitions=int(config.get('validation',{}).get('synthetic_seeds',10 if full else 1))
    rounds=int(config.get('validation',{}).get('synthetic_rounds',40 if full else 8))
    candidates=128 if full else 64
    results=[];started=time.perf_counter()
    for seed in range(repetitions):
        rng=np.random.default_rng(1800+seed)
        x=rng.uniform(.3,2.5,(candidates+48,4))
        scales=np.asarray([1.,1.,.1,.1]);F=scales*np.expm1(x)
        initial=np.arange(8);pool=np.arange(8,candidates);test=np.arange(candidates,candidates+48)
        for truth in [*range(4),None]:
            y=(1.2*x[:,truth] if truth is not None else
               2.+.75*np.sin(5*x[:,0])+.75*np.cos(5*x[:,1]))
            y=y+rng.uniform(-.03,.03,len(y))
            for policy,epsilon in [('epsilon_mixture',.2),('posterior_information',0.),('random',0.)]:
                chosen=list(initial);available=list(pool)
                bank=HypothesisBank(config).fit(F[chosen],y[chosen])
                for t in range(min(rounds,len(available))):
                    if policy=='random':
                        index=int(np.random.default_rng(50000+seed*100+t).choice(available))
                    else:
                        scores=bank.information_gain(F[available],np.random.default_rng(seed*100+t),
                            n_samples=32,design_weights=bank.design_weights(epsilon))
                        # Explicit deterministic tie rule; no hidden outcome access.
                        index=available[int(np.argmax(scores))]
                    available.remove(index);chosen.append(index)
                    bank.fit(F[chosen],y[chosen])
                mean,_=bank.predict(F[test])
                rmse=np.sqrt(np.mean((mean-y[test,None])**2,axis=0))
                leader=int(np.argmax(bank.weights));adequate=np.flatnonzero(rmse<=.5)
                results.append(dict(seed=seed,truth='none' if truth is None else HYPOTHESIS_NAMES[truth],
                    policy=policy,rounds=len(chosen)-8,leader=HYPOTHESIS_NAMES[leader],
                    scientific_probabilities=bank.weights.tolist(),rmse_log_response=rmse.tolist(),
                    correct_leader=None if truth is None else leader==truth,
                    none_adequate=bool(len(adequate)==0)))
    result=dict(scope='Synthetic descriptor-oracle diagnostic; features are not claimed physically realizable; no DKL or PyBaMM used.',
                seeds=repetitions,rounds=rounds,wall_s=time.perf_counter()-started,cases=results)
    save_json(Path(output_dir)/'synthetic_recovery.json',result)
    return result


def physical_checks(config, output_dir):
    from ah_physics import build_physics,evaluate_protocol
    from ah_grammar import constant_segment,normalize_program
    from ah_actions import with_readout
    from ah_reporting import save_json
    cfg=copy.deepcopy(config);cfg['grammar'].update(lagrange_degree=5,fourier_harmonics=4)
    context=build_physics(cfg);cases=[]
    for family,readout in [('hold',150.),('ramp',300.),('lagrange',450.),('fourier',600.)]:
        s=constant_segment('I',600.,-4.,family,cfg)
        if family=='ramp':s['coeff']=[-3.,-5.]
        elif family=='lagrange':s['coeff']=[-4.,-4.1,-3.9,-4.2,-3.8,-4.]
        elif family=='fourier':s.update(coeff=[-4.,-4.2,.15,-.08,.06,.03,.04,-.02,.02,.01],phase=[.17,.83])
        p=with_readout({'grammar':family,'segments':[s]},cfg,value=readout)
        r,z=evaluate_protocol(p,context,'validation_'+family)
        if not r.get('eligible_damage'):raise AssertionError(f"Physical {family} smoke failed: {r.get('status')}: {r.get('error')}")
        if not np.any(np.isclose(z['t_s'],readout,atol=1e-8,rtol=0)):
            raise AssertionError('Scheduled physical readout was not explicitly sampled')
        cases.append(dict(name=family,status=r['status'],eligible=True,
                          readout_s=readout,gross_mAh=r['gross_observation_mAh'],
                          command_error_A=r.get('max_current_command_error_A')))
    p=normalize_program({'grammar':'hold','segments':[constant_segment('I',360.,-6.,'hold',cfg),
                         constant_segment('V',240.,3.90,'hold',cfg)]},cfg)
    p=with_readout(p,cfg,value=450.)
    r,z=evaluate_protocol(p,context,'validation_mixed')
    if not r.get('eligible_damage'):raise AssertionError(f"Mixed physical smoke failed: {r.get('status')}")
    cases.append(dict(name='mixed_control',status=r['status'],eligible=True,readout_s=450.,gross_mAh=r['gross_observation_mAh']))
    result=dict(status='passed',candidate_calls=len(cases),calibration_calls=context.calibration.get('simulator_calls',2),
                full_orders_tested=True,cases=cases)
    save_json(Path(output_dir)/'physical_validation.json',result)
    return result


def validate_all(config, output_dir, include_physics=True):
    from ah_reporting import save_json
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    result={'algebra':algebra_checks(config),'inference':inference_checks(config)}
    save_json(folder/'mechanism_validation.json',result)
    result['synthetic']=synthetic_recovery(config,folder)
    if include_physics:result['physical']=physical_checks(config,folder)
    return result
