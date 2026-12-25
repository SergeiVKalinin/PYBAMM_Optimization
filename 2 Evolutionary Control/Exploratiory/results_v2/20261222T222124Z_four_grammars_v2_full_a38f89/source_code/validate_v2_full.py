from pathlib import Path
import json
import numpy as np
import pybamm
from grammar import *
from physics import build_physics,evaluate_protocol,applied_command
from orchestration import make_config,physical_program_key
from collections import Counter
cfg=make_config("FULL");rng=np.random.default_rng(2026)
# Exercise genotype, CV-only baselines, mutation/crossover and encoding independently of simulator.
ops=Counter()
for family in GRAMMARS:
    anchors=make_initial_protocols(family,cfg,rng)
    assert len(anchors)==24 and any(not x["segments"] for x in anchors)
    for p in anchors:
        validate_protocol(p,cfg)
        assert abs(sum(s["duration_s"] for s in execution_segments(p,cfg))-10800)<1e-7
        assert execution_segments(p,cfg)[-1]["stage"]=="cv_finish"
    for _ in range(300):
        pa=sample_protocol(family,cfg,rng);pb=sample_protocol(family,cfg,rng)
        pc,meta=crossover_protocol(pa,pb,cfg,rng);pm,m=mutate_protocol(pc,cfg,rng);ops[m["operator"]]+=1
        for p in [pa,pb,pc,pm]:
            validate_protocol(p,cfg)
            assert len(encode_protocol(p,cfg))==114
            assert abs(sum(s["duration_s"] for s in execution_segments(p,cfg))-10800)<1e-7
            assert execution_segments(p,cfg)[-1]["duration_s"]>=60-1e-6
        if m["operator"]=="finish_voltage":
            assert pc["segments"]==pm["segments"]
    a=dict(grammar=family,segments=[],finish_voltage_V=4.1)
    b=dict(grammar=family,segments=[],finish_voltage_V=4.2)
    assert protocol_key(a)!=protocol_key(b) and physical_program_key(a)!=physical_program_key(b)
    assert np.any(encode_protocol(a,cfg)!=encode_protocol(b,cfg))
    # Independent CV constant represented by every grammar; exact cap at Vmax for raw overshoot
    v=constant_segment("V",60,5.4,family,cfg)
    assert np.all(applied_command(v,family,np.linspace(0,1,100),5.)<=5.)
    sym=applied_command(v,family,pybamm.t,5.,pybamm)
    assert all(abs(float(np.asarray(sym.evaluate(t=t)).item())-5.)<1e-8 for t in (0.,.3,.9))
assert ops["finish_voltage"]>0
print("Grammar tests passed; mutations:",dict(ops),flush=True)
context=build_physics(cfg)
cases=[
    ("cv_only",{"grammar":"hold","segments":[],"finish_voltage_V":4.2}),
    ("mixed",{"grammar":"hold","segments":[constant_segment("I",1800,-3,"hold",cfg)],"finish_voltage_V":4.1}),
    ("clipped",{"grammar":"ramp","segments":[{"mode":"V","duration_s":300.,"coeff":[3.7,5.5]}],"finish_voltage_V":4.5}),
    ("time_expiry",{"grammar":"hold","segments":[],"finish_voltage_V":3.7}),
    ("current_ceiling",{"grammar":"hold","segments":[constant_segment("I",10740,-15,"hold",cfg)],"finish_voltage_V":4.2}),
]
results=[]
validation_traces=Path(__file__).with_name("validation_traces_full");validation_traces.mkdir(exist_ok=True)
for name,proto in cases:
    rec,trace=evaluate_protocol(proto,context,name)
    if trace:
        np.savez_compressed(validation_traces/(name+".npz"),**trace)
        assert rec["elapsed_s"]<=10800+1e-4, (name,rec["elapsed_s"])
        assert float(np.max(trace["V_V"]))<=5.00001,(name,rec["max_V"],rec["status"])
        assert "raw_command" in trace and "is_cv_finish" in trace
        if rec["finish_entered"]:
            cv=trace["is_cv_finish"].astype(bool)
            assert np.allclose(trace["command"][cv],proto["finish_voltage_V"],atol=1e-8)
            assert np.all(trace["mode"][cv]==1)
    print(name,rec["status"],"elapsed",rec["elapsed_s"],"CV",rec["finish_duration_executed_s"],"max V",rec["max_V"],"clipped",rec["clipped_voltage_samples"],rec["error"][:200],flush=True)
    results.append({k:rec[k] for k in ["candidate_id","status","elapsed_s","finish_entered","finish_duration_executed_s","max_V","clipped_voltage_samples","max_raw_voltage_command_V","max_applied_voltage_command_V","target_reached","error"]})
assert results[0]["target_reached"] and results[0]["finish_entered"]
assert results[1]["target_reached"] and results[1]["finish_entered"]
assert results[2]["clipped_voltage_samples"]>0
assert results[2]["max_raw_voltage_command_V"]>5 and results[2]["max_applied_voltage_command_V"]<=5+1e-8
assert results[4]["status"]=="voltage_ceiling_reached"
assert results[3]["status"]=="horizon_exhausted" and abs(results[3]["elapsed_s"]-10800)<1e-3
from reporting import save_json
save_json(Path(__file__).with_name("validation_v2_full.json"),{"passed":True,"genetic_mutation_counts":dict(ops),"physics_cases":results})
