"""Pre-run reproducibility tests: exact algebra, continuous replay and physics."""
import copy, time
import numpy as np
from grammar import *
from physics import _command_value, applied_command, build_physics, evaluate_protocol
from flow import FlowPolicy, encode_actions, decode_actions, action_match
from search import METHODS, run_campaign, score_record
from initialization import make_anchor_groups,anchor_group,initialization_checks

def algebra_tests(cfg, iterations=50):
    rng=np.random.default_rng(1973); counts={}; maximum_error=0.; phase_tests=0; nmut=0; ncross=0; nreplay=0
    for f in GRAMMARS:
        counts[f]={}
        for _ in range(iterations):
            s=random_segment(f,cfg,rng); s["duration_s"]=max(s["duration_s"],120.)
            x=np.linspace(0,1,501); a,b=sorted(rng.uniform(0,1,2))
            z=restrict_segment(s,f,a,b,cfg)
            err=float(np.max(np.abs(segment_value(z,f,x)-segment_value(s,f,a+(b-a)*x))))
            assert err<1e-9,(f,err); maximum_error=max(maximum_error,err)
            for tau in (0.,.34,1.):
                assert np.isclose(segment_value(z,f,tau),_command_value(z,f,tau),atol=1e-10,rtol=0)
            q=float(rng.uniform(.1,.9)); left=restrict_segment(s,f,0,q,cfg); right=restrict_segment(s,f,q,1,cfg)
            assert np.allclose(segment_value(left,f,x),segment_value(s,f,q*x),rtol=0,atol=1e-9)
            assert np.allclose(segment_value(right,f,x),segment_value(s,f,q+(1-q)*x),rtol=0,atol=1e-9)
            if f=="fourier":
                merged,error=merge_segments(left,right,f,cfg); assert error<1e-10
                assert np.allclose(segment_value(merged,f,x),segment_value(s,f,x),atol=1e-10); phase_tests+=1
            p=sample_protocol(f,cfg,rng); ex=truncate_protocol(p,.5*duration(p),cfg)
            assert np.isclose(duration(ex),.5*duration(p),atol=1e-6)
            p2,m=mutate_protocol(ex,cfg,rng); validate_protocol(p2,cfg); counts[f][m["operator"]]=counts[f].get(m["operator"],0)+1;nmut+=1
            p3,m=crossover_protocol(ex,p,cfg,rng); validate_protocol(p3,cfg);ncross+=1
            actions=encode_actions(p,cfg); assert action_match(p,decode_actions(f,actions,cfg));nreplay+=1
    # Every requested operator has a deterministic eligible parent.
    tested_ops={}
    for f in GRAMMARS:
        ss=[constant_segment("V",600.,3.8,f,cfg),constant_segment("V",600.,4.1,f,cfg),constant_segment("I",600.,-3,f,cfg)]
        if grammar_config(cfg)["max_segments"]<4 or grammar_config(cfg)["max_horizon_s"]<1800: continue
        parent=dict(grammar=f,segments=ss); tested_ops[f]=[]
        for op in ["levels","duration","global_duration","mode","insert","extend","split","merge","delete","reorder"]+(["phase"] if f=="fourier" else []):
            child,m=mutate_protocol(parent,cfg,rng,operator=op); validate_protocol(child,cfg); assert m["operator"]==op;tested_ops[f].append(op)
        for op in ["block","within","coefficients"]:
            child,m=crossover_protocol(parent,parent,cfg,rng,operator=op); validate_protocol(child,cfg); assert m["operator"]=="crossover_"+op;tested_ops[f].append(m["operator"])
    # Short target-truncated terminal segment: valid as executed, not as a new candidate.
    f="fourier"; lo=grammar_config(cfg)["min_duration_s"]; p=dict(grammar=f,segments=[constant_segment("V",2*lo,4.,f,cfg)])
    ex=truncate_protocol(p,lo/20,cfg); validate_protocol(ex,cfg,executed=True)
    try: validate_protocol(ex,cfg)
    except ValueError: pass
    else: raise AssertionError("Short proposed segment was erroneously accepted")
    p,_=repair_durations(ex,cfg); validate_protocol(p,cfg)
    # Pointwise Vmax cap (only actual voltage command).
    cap=grammar_config(cfg)["voltage_max_V"]; s=constant_segment("V",60,cap+.5,"hold",cfg)
    assert np.all(applied_command(s,"hold",np.linspace(0,1,11),cap)==cap)
    return dict(status="passed",maximum_restriction_error=maximum_error,restriction_count=len(GRAMMARS)*iterations,
                exact_fourier_merge=phase_tests,random_mutations=nmut,random_crossovers=ncross,exact_action_roundtrips=nreplay,operator_coverage=tested_ops,random_operator_counts=counts)

def synthetic_search_tests(cfg):
    """Control-flow test only; synthetic observations NEVER enter physical results."""
    from orchestration import make_config
    cfg=copy.deepcopy(cfg); cfg["grammars"]=list(GRAMMARS); cfg["seeds"]=[42]; cfg["search"].update(initial_size=8,generations=1,pool_size=8,batch_size=2,n_priority=1,dkl_min_train=4,dkl_steps=3,flow_steps=3)
    cfg["metrics"]["hypervolume_reference"][0]=grammar_config(cfg)["max_horizon_s"]/60
    def fake(p,cid):
        # Deterministic dummy outcomes for exercising all code paths.
        x=encode_protocol(p,cfg); z=abs(float(x.sum())); h=duration(p); reached=(int(z*1000)%7!=0)
        t=h*.6 if reached else h; final=.8 if reached else .53
        d=1.+abs(z)%12
        return dict(candidate_id=cid,grammar=p["grammar"],target_reached=reached,status="target_reached" if reached else "waveform_exhausted",elapsed_s=t,
                    final_soc=final,time_min=t/60 if reached else np.nan,gross_mAh=d,peak_mAh=d*.8,dead_mAh=d*.001,exposure_mAh_min=d*10,wall_s=0.,
                    executed_protocol=truncate_protocol(p,t,cfg)),{}
    initials={}
    for group,entries in make_anchor_groups(cfg,42).items():
        initial=[]
        for i,(p,meta) in enumerate(entries):
            r,_=fake(p,f"mock_{group}_initial{i}"); r.update(protocol=p,**meta);r["reward"],r["reward_status"],r["charge_progress"]=score_record(r,cfg);initial.append(r)
        initials[group]=initial
    checks=[]
    for f in GRAMMARS:
        for m in METHODS:
            result=run_campaign(f,m,cfg,fake,42,initials[anchor_group(cfg,f)])
            assert len(result["history"])==10
            gen=result["generations"][-1]
            if m.startswith("DKL-"): assert gen["dkl_active"],gen["fit_diagnostics"]
            if "GFlowNet" in m: assert gen["flow_active"] and gen["flow_diagnostics"]["replay_count"]>0
            checks.append(dict(grammar=f,method=m,dkl_active=gen["dkl_active"],flow_active=gen["flow_active"]))
    return dict(status="passed",synthetic_only=True,campaigns=checks)

def physics_smoke_tests(context):
    """Small physical solves before study; report their costs separately."""
    cfg=context.config; h=grammar_config(cfg)["max_horizon_s"]
    # Physical constant voltage targets on all grammars, plus one mixed-mode
    # transfer case and unfinished waveform. User-changeable horizons may be
    # too short; only assert the event semantics if the target is reached.
    cases=[]
    for f in GRAMMARS:
        tail=600. if h>=1200 and grammar_config(cfg)["max_segments"]>=2 else 0.
        s=constant_segment("V",h-tail,4.2,f,cfg)
        if f=="lagrange":
            # A genuine nonconstant highest-order polynomial at the configured nodes.
            d=grammar_config(cfg)["lagrange_degree"]
            nodes=chebyshev_nodes(d)
            s["coeff"]=(4.2+.012*(2*nodes-1)**d).tolist()
        if f=="fourier":
            s["phase"]=[.15,.8]
            s["coeff"][2]=.015; s["coeff"][3]=.01
            if len(s["coeff"])>4:
                s["coeff"][-2]=.004; s["coeff"][-1]=.003
        ss=[s]+([constant_segment("I",tail,-1.,f,cfg)] if tail else [])
        cases.append((f+"_target",dict(grammar=f,segments=ss)))
    if h>=2400 and grammar_config(cfg)["max_segments"]>=2:
        cases.append(("mixed_state_transfer",dict(grammar="hold",segments=[constant_segment("I",1800,-3.,"hold",cfg),constant_segment("V",h-1800,4.1,"hold",cfg)])))
    cases.append(("short_incomplete",dict(grammar="hold",segments=[constant_segment("I",grammar_config(cfg)["min_duration_s"],0.,"hold",cfg)])))
    results=[]
    for name,p in cases:
        r,tr=evaluate_protocol(p,context,"validation_"+name)
        assert not r["status"]=="numerical_failure", (name,r["error"])
        assert r["elapsed_s"]<=duration(p)+.01
        assert np.isclose(duration(r["executed_protocol"]),r["elapsed_s"],atol=.01)
        if tr:
            if len(p["segments"])>1 and r.get("max_soc_boundary_jump") is not None: assert r["max_soc_boundary_jump"]<1e-5
            assert np.nanmax(tr["V_V"])<=context.settings["upper_voltage_cutoff_V"]+1e-5
            if r["target_reached"]: assert abs(r["final_soc"]-context.settings["target_soc"])<2e-5
        restriction_error=0.
        if tr:
            for index,seg in enumerate(r["executed_protocol"]["segments"]):
                mask=tr["segment_index"]==index
                if mask.any():
                    times=tr["t_s"][mask]; decoded=segment_value(seg,p["grammar"],(times-times[0])/seg["duration_s"])
                    restriction_error=max(restriction_error,float(np.max(np.abs(decoded-tr["raw_command"][mask]))))
            assert restriction_error<1e-6,(name,restriction_error)
        r["executed_command_replay_max_error"]=restriction_error
        results.append({k:v for k,v in r.items() if k not in ("executed_protocol","step_records")}|{"case":name,"executed_protocol":r["executed_protocol"]})
    if cfg["physics"]["initial_soc"]==.2 and cfg["physics"]["target_soc"]==.8 and h>=10800 and grammar_config(cfg)["max_segments"]>=2 and context.settings["upper_voltage_cutoff_V"]>=4.2:
        assert all(r["target_reached"] for r in results if r["case"].endswith("_target")),results
        assert not results[-1]["target_reached"]
        assert all(r["segments_discarded"]>=1 for r in results if r["case"].endswith("_target"))
    return dict(status="passed",validation_candidate_calls=len(results),records=results)
