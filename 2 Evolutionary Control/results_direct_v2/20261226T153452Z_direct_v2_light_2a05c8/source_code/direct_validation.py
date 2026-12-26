"""Exact sampled algebra and physical validation separate from research rows."""
import copy
import numpy as np
from direct_space import *
from physics import build_physics,evaluate_protocol,_command_value

def operator_tests(c,trials=40):
    rng=np.random.default_rng(1973); maxerr=0.; counts={}
    for _ in range(trials):
        p=sample_protocol("direct",c,rng);D=duration(p);end=float(rng.uniform(.01,1)*D)
        q=truncate_protocol(p,end,c)
        validate_protocol(q,c,executed=True)
        for z in np.linspace(0,end,101):
            from direct_space import _at
            a,u=_at(p,z if z<end else np.nextafter(z,0))
            b,v=_at(q,z if z<end else np.nextafter(z,0))
            if a==b:maxerr=max(maxerr,abs(u-v))
        assert abs(duration(q)-end)<1e-6
        assert np.isfinite(encode_protocol(p,c)).all()
    assert maxerr<1e-7,maxerr
    # Nonconstant, one-mode parents with room for insertion/extension.
    H=grammar_config(c)["max_horizon_s"]
    b1=grid(.55*H,c);b2=grid(.7*H,c)
    p=protocol([block("V",b1,physical("V",.5+.35*np.sin(2*np.pi*b1/b1[-1]),c),c)])
    q=protocol([block("V",b2,physical("V",.5+.35*np.cos(2*np.pi*b2/b2[-1]),c),c)])
    for op in MUTATIONS:
        good=0
        for _ in range(10):
            r,m=mutate_protocol(p,c,rng,op);validate_protocol(r,c)
            assert protocol_key(r)!=protocol_key(p)
            good+=int(m["operator"]==op)
        assert good>0,(op,good);counts["mut:"+op]=good
    for op in CROSSOVERS:
        good=0
        for _ in range(10):
            r,m=crossover_protocol(p,q,c,rng,op);validate_protocol(r,c)
            assert protocol_key(r) not in (protocol_key(p),protocol_key(q))
            good+=int(m["operator"]=="crossover_"+op)
        assert good>0,(op,good);counts["cross:"+op]=good
    anchors=make_initial_protocols(c,int(c["seeds"][0]))
    assert len(anchors)==c["search"]["initial_size"]
    return dict(status="passed",restriction_cases=trials,maximum_restriction_error=maxerr,
                operator_trials=10*(len(MUTATIONS)+len(CROSSOVERS)),exact_operator_successes=counts,
                distinct_initial_anchors=len(anchors))

def physical_tests(ctx):
    c=ctx.config;H=grammar_config(c)["max_horizon_s"];t=grid(H,c)
    tests=[
      ("constant_voltage",protocol([block("V",t,np.full(len(t),4.2),c)]),True),
      ("initial_ramp",protocol([block("V",t,np.interp(t/H,[0,.08,1],[3.85,4.2,4.15]),c)]),True),
      ("mixed_control",protocol([normalized_block("I",1800,.2,c),normalized_block("V",H-1800,.5,c)]),True),
      ("incomplete_zero_current",protocol([normalized_block("I",grammar_config(c)["sample_spacing_s"],0.,c)]),False),
    ];out=[]
    for name,p,reached in tests:
        r,tr=evaluate_protocol(p,ctx,"validation_"+name)
        assert r["target_reached"]==reached,(name,r["status"],r.get("error"))
        assert r["status"]!="numerical_failure",r.get("error")
        assert abs(duration(r["executed_protocol"])-r["elapsed_s"])<.01
        if reached:assert abs(r["final_soc"]-ctx.settings["target_soc"])<2e-5
        err=0.
        if tr:
            for i,b in enumerate(r["executed_protocol"]["segments"]):
                mask=tr["segment_index"]==i
                if mask.any():
                    ts=tr["t_s"][mask]; u=segment_value(b,"direct",(ts-ts[0])/b["duration_s"])
                    err=max(err,float(np.max(np.abs(u-tr["raw_command"][mask]))))
        assert err<1e-6,(name,err)
        out.append(dict(case=name,status=r["status"],target_reached=r["target_reached"],final_soc=r["final_soc"],time_min=r["time_min"],gross_mAh=r["gross_mAh"],max_replay_error=err,wall_s=r["wall_s"]))
    return dict(status="passed",validation_candidate_calls=len(out),records=out)

def flow_tests(c):
    """Small exact-support/retention/trajectory-balance test; no physical claims."""
    import math
    from masked_flow import MaskedFlow,layout,values,to_protocol
    from search import retained_failures,active_parent_pool,score_record,campaign_config
    from direct_space import duration
    cfg=copy.deepcopy(c);cfg["search"].update(flow_steps=3,flow_replay_batch=4,flow_fresh_layouts=6)
    rng=np.random.default_rng(918);hist=[]
    for i in range(10):
        p=sample_protocol("direct",cfg,rng);reached=i<5;ex=truncate_protocol(p,.65*duration(p),cfg) if reached else p
        r=dict(candidate_id=f"synthetic{i}",protocol=p,executed_protocol=ex,target_reached=reached,final_soc=.8 if reached else .3+.07*(i-5),
               time_min=duration(ex)/60,gross_mAh=5+i,status="target_reached" if reached else "waveform_exhausted")
        r["reward"],r["reward_status"],r["charge_progress"]=score_record(r,cfg);hist.append(r)
    kept=retained_failures(hist,cfg);assert len(kept)==1 and kept[0]["candidate_id"]=="synthetic9"
    parents=active_parent_pool(hist,{r["candidate_id"] for r in kept});assert len(parents)==6
    mf=MaskedFlow(cfg,918);mf.freeze_catalog(hist,parents,rng)
    diag=mf.train_replay(hist,rng);assert np.isfinite(diag["tb_loss"])
    for l in mf.catalog:
        assert sorted(sum(l["groups"],[]))==list(range(len(l["features"])))
        p=to_protocol(l,values(l["p"],cfg),cfg);validate_protocol(p,cfg)
        assert np.max(np.abs(values(p,cfg)-values(l["p"],cfg)))<1e-8
    n=0
    for kind in ("global","local","large"):
        for _ in range(4):
            p,m=mf.propose(kind,rng,parents[1] if kind!="global" else None);validate_protocol(p,cfg)
            assert m["operator"]=="flow_"+kind and m["flow_regenerated_fraction"]>0
            assert len(m["flow_group_order"])+len(m["flow_initial_groups"])==m["flow_group_count"]
            if kind!="global":
                from direct_space import proposal_parent
                pa=proposal_parent(parents[1]["executed_protocol"],cfg);L=layout(pa,cfg);a=values(pa,cfg);b=values(p,cfg)
                for j in m["flow_initial_groups"]:assert np.max(np.abs(a[L["groups"][j]]-b[L["groups"][j]]))<1e-8
            n+=1
    for method,expected in [("GFlowNet-L05",(1,1)),("DKL-GFlowNet-L10",(2,0))]:
        a=campaign_config(cfg,method)["search"];assert (a["time_weight"],a["damage_weight"])==expected
    return dict(status="passed",validated_proposals=n,retained_failed=1,failed_cohort=5,diag=diag)
