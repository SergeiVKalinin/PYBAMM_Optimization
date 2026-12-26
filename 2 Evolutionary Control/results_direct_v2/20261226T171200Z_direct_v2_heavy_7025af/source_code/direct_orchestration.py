"""Direct-space execution and V4-compatible durable campaign recovery."""
from __future__ import annotations
import copy, hashlib, json, shutil, time
from pathlib import Path
from direct_space import GRAMMARS,make_initial_protocols
from physics import build_physics,evaluate_protocol
from search import run_campaign,score_record,METHODS,prepare_initial_records
from reporting import RunJournal,save_json,make_results_zip
from durability import begin,offsets,commit_unit,restore_from_github,publish_completed,read_manifest
from direct_report import report_run,initial_gallery
from direct_validation import operator_tests,physical_tests,flow_tests

def make_config(profile="LIGHT", *, run_id=None):
    profile = str(profile).upper()
    if profile not in {"LIGHT", "FULL", "HEAVY"}:
        raise ValueError("Choose LIGHT, FULL or HEAVY.")
    heavy = profile == "HEAVY"
    full = profile != "LIGHT"
    return {
        "schema_version": "direct_2.0", "notebook_version": "2.0.0", "profile": profile,
        "run_id": run_id, "grammars": list(GRAMMARS),
        "methods": list(METHODS), "seeds": [42, 12345, 67890] if heavy else [42],
        "physics": {
            "model": "DFN", "parameter_set": "OKane2022", "initial_soc": .2,
            "target_soc": .8, "temperature_K": 298.15, "mesh_points": 20 if full else 12,
            "period_s": 2.0 if full else 5.0, "rtol": 1e-6, "atol": 1e-8,
            "upper_voltage_cutoff_V": 5.0, "lower_voltage_cutoff_V": 2.5,
            "diagnostic_current_A": 15.0, "diagnostic_voltage_V": [3.4, 4.2],
        },
        "grammar": {
            "max_segments": 12 if heavy else 8, "min_duration_s": 60.0,
            "max_duration_s": 10800.0, "max_horizon_s": 10800.0,
            "current_bounds_A": [-15.0, 0.0], "voltage_bounds_V": [3.4, 5.0],
            "voltage_max_V": 5.0,
            "sample_spacing_s": 120. if full else 300., "max_sample_factor":3.,
        },
        "search": {
            "initial_size": 96 if heavy else (64 if full else 32), "initialization": "broad_direct", "parent_policy": "reward_tournament", "generations": 40 if heavy else (20 if full else 3),
            "pool_size": 96 if full else 24, "batch_size": 6 if full else 2, "n_priority": 4 if full else 1, "beta": 1.0,
            "dkl_min_train": 6, "dkl_steps": 60 if full else 25,
            "flow_bins":12,"flow_steps":35 if full else 20,"flow_lr":.003,"flow_beta":1.,"flow_epsilon":.12,"flow_fresh_layouts":64 if full else 32,"flow_replay_batch":8,"flow_proposal_mix":[.30,.40,.30],"failed_retention_fraction":.20,"incomplete_parent_fraction":.20,
            "time_ref_min": 180.0, "damage_ref_mAh": 50.0,
            "time_weight": 1.0, "damage_weight": 1.0,
            "incomplete_penalty": 10.0, "failure_penalty": 20.0,
        },
        "github": {
            "mode": "required", "checkpoint_unit": "campaign", "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "2 Evolutionary Control/results_direct_v2",
        },
        "metrics": {"hypervolume_reference": [180.0, 100.0], "risk_references":{"peak_mAh":100.,"dead_mAh":1.,"exposure_mAh_min":10000.}},
    }



def budget_summary(c):
    n=int(c["search"]["initial_size"]);g=int(c["search"]["generations"]);b=int(c["search"]["batch_size"]);p=int(c["search"]["pool_size"])
    s=len(c["seeds"]);a=len(c["methods"])
    return dict(campaigns=a*s,shared_initial_calls=n*s,new_selected_calls=s*a*g*b,
                candidate_simulator_attempts=s*(n+a*g*b),logical_campaign_records=s*a*(n+g*b),
                proposal_rows=s*a*g*p,calibration_solves=2,physical_validation_candidates=4)

def execute_study(c,run_dir,source_dir=None,resume=False):
    c=copy.deepcopy(c);run_dir=Path(run_dir);started=time.perf_counter()
    g=c["grammar"];h=g["max_horizon_s"];g["max_duration_s"]=min(g["max_duration_s"],h)
    c["physics"]["upper_voltage_cutoff_V"]=g["voltage_max_V"]
    c["search"]["time_ref_min"]=h/60;c["metrics"]["hypervolume_reference"][0]=h/60
    if resume:
        restore_from_github(run_dir,c,source_dir)
    elif (run_dir/"manifest.json").exists() or (run_dir/"evaluations.jsonl").exists():
        raise ValueError("Run exists; choose new ID or resume from verified GitHub in a fresh runtime")
    journal=RunJournal(run_dir,c)
    if source_dir is not None:
        target=run_dir/"source_code";target.mkdir(exist_ok=True);hashes={}
        for f in sorted(Path(source_dir).glob("*.py")):
            shutil.copyfile(f,target/f.name);hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        save_json(run_dir/"source_hashes.json",hashes)
    save_json(run_dir/"budget.json",budget_summary(c))
    checks=operator_tests(c);checks["masked_flow"]=flow_tests(c);save_json(run_dir/"initialization_validation.json",checks)
    print("Direct operator tests passed:",checks["operator_trials"],"max exact truncation error",checks["maximum_restriction_error"],flush=True)
    manifest=begin(run_dir,c,resuming=resume);done={u["id"] for u in manifest["durable_units"]}
    all_history=[];campaigns=[]
    def evaluate(p,cid):
        r,tr=evaluate_protocol(p,ctx,cid);r.update(cache_hit=False,actual_simulation=True);return r,tr
    try:
        ctx=build_physics(c);save_json(run_dir/"calibration.json",ctx.calibration);save_json(run_dir/"mechanisms.json",ctx.mechanisms)
        validation_calls=0
        if c.get("validate_physics",True):
            vpath=run_dir/"physics_validation.json"
            v=json.loads(vpath.read_text()) if resume and vpath.exists() else physical_tests(ctx)
            save_json(vpath,v);validation_calls=v["validation_candidate_calls"]
            print("Physical validation passed:",validation_calls,"cases",flush=True)
        for seed in map(int,c["seeds"]):
            entries=make_initial_protocols(c,seed);initial_gallery(entries,seed,c,run_dir)
            unit=f"anchors_{seed}_direct"
            if unit not in done:
                mark=offsets(run_dir);start=len(journal.records);ps=len(journal.proposals)
                for i,(p,meta) in enumerate(entries):
                    cid=f"shared_seed{seed}_direct_initial{i:03d}"
                    r,tr=evaluate(p,cid);r.update(protocol=p,grammar="direct",method="initial",seed=seed,generation=0,
                          sourceStage="initial",selection_reason="shared_initial",initial_group="direct",**meta)
                    r["reward"],r["reward_status"],r["charge_progress"]=score_record(r,c)
                    journal.save_evaluation(r,tr,p)
                    print(f"Anchor {i+1:02d}/{len(entries)} {meta['initial_template']:22s} {meta['initial_mode']} | {r['status']} | SOC {r['final_soc']:.4f} | {r['wall_s']:.1f}s",flush=True)
                commit_unit(run_dir,c,journal,unit,mark,start,ps,"anchors",seed,family="direct")
                done.add(unit)
            initial=[r for r in journal.records if r.get("seed")==seed and r.get("generation")==0 and r.get("method")=="initial"]
            if len(initial)!=len(entries):raise RuntimeError("Anchor count mismatch")
            for m in c["methods"]:
                unit=f"campaign_{seed}_direct_{m}"
                if unit not in done:
                    mark=offsets(run_dir);start=len(journal.records);ps=len(journal.proposals)
                    result=run_campaign("direct",m,c,evaluate,seed,initial,journal)
                    commit_unit(run_dir,c,journal,unit,mark,start,ps,"campaign",seed,"direct",m,
                                summary={"last_generation":result["generations"][-1]["generation"],"hypervolume_gross":result["generations"][-1]["hypervolume_gross"]})
                    done.add(unit)
                else:print("Skipped verified campaign",unit,flush=True)
                new=[r for r in journal.records if r.get("seed")==seed and r.get("method")==m and r.get("generation",0)>0]
                gens=[r for r in journal.generations if r["seed"]==seed and r["method"]==m]
                if len(new)!=c["search"]["generations"]*c["search"]["batch_size"] or len(gens)!=c["search"]["generations"]+1:raise RuntimeError("Committed campaign count mismatch")
                hist=prepare_initial_records(initial,"direct",m,c)+new;all_history.extend(hist)
                campaigns.append(dict(grammar="direct",method=m,seed=seed))
                save_json(run_dir/"completed_campaigns.json",campaigns)
        summary=report_run(run_dir,journal.records,journal.proposals,journal.protocols,c,all_history)
    except BaseException as exc:
        save_json(run_dir/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        journal.finalize("interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",
                         current_session_wall_s=time.perf_counter()-started,actual_candidate_simulator_calls=len(journal.records))
        print("Partial local data preserved; resume last verified GitHub unit if runtime is lost",flush=True);raise
    journal.finalize("completed",completed_campaigns=len(campaigns),actual_candidate_simulator_calls=len(journal.records),logical_campaign_records=len(all_history),
                     total_wall_s=None if resume else time.perf_counter()-started,current_session_wall_s=time.perf_counter()-started,
                     calibration_simulator_calls=ctx.calibration["simulator_calls"],validation_candidate_calls=validation_calls,
                     campaign_generation_wall_s=sum(float(r.get("generation_wall_s",0) or 0) for r in journal.generations))
    try:publication=publish_completed(run_dir,c)
    except Exception as e:publication=dict(status="failed",error=str(e),local_results=str(run_dir))
    save_json(run_dir/"publication_receipt.json",publication)
    archive=make_results_zip(run_dir)
    print("Complete. Physical candidates:",len(journal.records),"publication:",publication.get("status"),flush=True)
    return dict(run_dir=str(run_dir),manifest=read_manifest(run_dir),summary=summary,publication=publication,archive=str(archive))
