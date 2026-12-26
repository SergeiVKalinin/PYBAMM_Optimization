"""V4 resumable orchestration for the fixed-grammar experiment.

Initial protocols are generated from the configured seed and strategy. Shared
physical evaluations are explicit and counted separately from logical rows.
"""
from __future__ import annotations
import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from grammar import GRAMMARS, make_initial_protocols, segment_value, validate_protocol, grammar_config
from physics import build_physics, evaluate_protocol
from search import run_campaign, score_record, METHODS, prepare_initial_records
from reporting import RunJournal, save_json, json_safe, report_run, make_results_zip, refresh_manifest
from initialization import anchor_groups, anchor_group, make_anchor_groups, save_initialization_figures, init_mode
from durability import begin, offsets, commit_unit, restore_from_github, publish_completed, read_manifest


def make_config(profile="LIGHT", *, run_id=None):
    profile = str(profile).upper()
    if profile not in {"LIGHT", "FULL", "HEAVY"}:
        raise ValueError("Choose LIGHT, FULL or HEAVY.")
    heavy = profile == "HEAVY"
    full = profile != "LIGHT"
    return {
        "schema_version": "4.0", "notebook_version": "4.0.0", "profile": profile,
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
            "lagrange_degree": 7 if heavy else (5 if full else 3), "fourier_harmonics": 6 if heavy else (4 if full else 2),
            "fourier_amplitude_fraction": .20,
            "parameter_mutation_fraction": .10, "operator_regime": "structural",
        },
        "search": {
            "initial_size": 24 if full else 12, "initialization": "diverse", "generations": 40 if heavy else (20 if full else 3),
            "pool_size": 96 if full else 24, "batch_size": 6 if full else 2, "n_priority": 4 if full else 1, "beta": 1.0,
            "dkl_min_train": 6, "dkl_steps": 60 if full else 25,
            "flow_bins":12,"flow_steps":35 if full else 20,"flow_lr":.003,"flow_beta":1.,"flow_epsilon":.12,
            "time_ref_min": 180.0, "damage_ref_mAh": 50.0,
            "time_weight": 1.0, "damage_weight": 1.0,
            "incomplete_penalty": 10.0, "failure_penalty": 20.0,
        },
        "github": {
            "mode": "required", "checkpoint_unit": "campaign", "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "2 Evolutionary Control/results_v4",
        },
        "metrics": {"hypervolume_reference": [180.0, 100.0], "risk_references":{"peak_mAh":100.,"dead_mAh":1.,"exposure_mAh_min":10000.}},
    }


def budget_summary(cfg):
    a = len(cfg["grammars"]) * len(cfg["methods"])
    n, g, b, p = (int(cfg["search"][k]) for k in
                   ("initial_size", "generations", "batch_size", "pool_size"))
    s = len(cfg["seeds"])
    groups=len(anchor_groups(cfg))
    return {"campaigns": a*s, "initialization_strategy":init_mode(cfg),
            "initial_anchors_per_campaign":n,"initial_evaluation_groups_per_seed":groups,
            "shared_initial_evaluations": n*s*groups,
            "new_selected_evaluations": a*g*b*s,
            "candidate_simulator_attempts": (n*groups+a*g*b)*s,
            "calibration_simulator_calls": 2,
            "physical_validation_calls": "up to six separate smoke attempts (if enabled)",
            "logical_campaign_records": a*(n+g*b)*s,
            "eligible_candidate_proposals": a*g*p*s,
            "selected_fraction": b/p,
            "notes": "Anchors shared among algorithms; diverse mode separately evaluates hold and continuous reference groups. All selected new candidates are simulated (no cross-campaign cache). Calibration calls separate."}


def make_cached_evaluator(context, journal):
    def evaluator(protocol, candidate_id):
        record, trace = evaluate_protocol(protocol, context, candidate_id)
        record.update(cache_hit=False, actual_simulation=True)
        return record, trace
    return evaluator

def grammar_gallery(cfg, run_dir):
    import matplotlib.pyplot as plt
    from grammar import random_segment
    rng = np.random.default_rng(12222)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
    tau = np.linspace(0, 1, 301)
    for j, family in enumerate(cfg["grammars"]):
        for i, mode in enumerate(("I", "V")):
            segment = random_segment(family, cfg, rng)
            # Generate in the intended mode, using bounds of that physical unit.
            from grammar import mode_bounds, coefficient_count
            lo, hi = mode_bounds(mode, cfg)
            count = coefficient_count(family, cfg)
            if family == "fourier":
                coeff = [lo+.35*(hi-lo), lo+.65*(hi-lo)]
                coeff += [v for k in range(cfg["grammar"]["fourier_harmonics"])
                          for v in ((hi-lo)*.07/(k+1), (hi-lo)*.04/(k+1))]
            else:
                coeff = np.linspace(lo+.3*(hi-lo), lo+.7*(hi-lo), count).tolist()
                if family == "lagrange": coeff[1] += .12*(hi-lo)
            segment.update(mode=mode, coeff=coeff, duration_s=600.)
            ax = axes[i, j]
            ax.set_facecolor("#e0edfa" if mode == "I" else "#e1f3e5")
            raw=segment_value(segment, family, tau)
            if mode=="V":
                capped=np.minimum(raw,cfg["grammar"]["voltage_max_V"])
                ax.plot(tau,raw,lw=1,ls="--",alpha=.6,label="Raw")
                ax.plot(tau,capped,lw=2,label="Applied")
                ax.axhline(cfg["grammar"]["voltage_max_V"],color="#a62d35",ls=":",lw=1,label="Vmax")
                ax.legend(fontsize=7)
            else: ax.plot(tau,raw,lw=2)
            ax.set_title(f"{family}: {mode} control")
            ax.set_xlabel("Local segment time / duration")
            ax.set_ylabel("Current [A]; negative = charging" if mode == "I" else "Voltage [V]")
            ax.grid(alpha=.2)
    fig.tight_layout()
    path = Path(run_dir)/"figures"/"grammar_gallery.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def execute_study(cfg, run_dir, source_dir=None, resume=False):
    """Fresh or verified campaign-boundary restart of V4."""
    cfg=copy.deepcopy(cfg)
    g=cfg["grammar"]; h=float(g["max_horizon_s"]); vmax=float(g["voltage_max_V"])
    g["max_duration_s"]=min(float(g["max_duration_s"]),h)
    cfg["physics"]["upper_voltage_cutoff_V"]=vmax
    cfg["search"]["time_ref_min"]=h/60.
    cfg["metrics"]["hypervolume_reference"][0]=h/60.
    run_dir=Path(run_dir); started=time.perf_counter()
    if resume:
        if source_dir is None: raise ValueError("Resume requires embedded source to verify revision")
        restore_from_github(run_dir,cfg,source_dir)
    elif (run_dir/"evaluations.jsonl").exists() or (run_dir/"manifest.json").exists():
        raise ValueError("Existing run_id; use a new run_id or restore from GitHub in a fresh runtime.")
    journal=RunJournal(run_dir,cfg)
    if source_dir is not None:
        import shutil
        target=run_dir/"source_code"; target.mkdir(exist_ok=True)
        hashes={}
        for f in sorted(Path(source_dir).glob("*.py")):
            shutil.copyfile(f,target/f.name); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        save_json(run_dir/"source_hashes.json",hashes)
    save_json(run_dir/"budget.json",budget_summary(cfg))
    manifest=begin(run_dir,cfg,resuming=resume)
    done={u["id"]:u for u in manifest["durable_units"]}
    campaigns=[]; all_history=[]
    def committed(unit):
        m=read_manifest(run_dir)
        done[unit]=next(u for u in m["durable_units"] if u["id"]==unit)
    def init_records(seed,group):
        return [r for r in journal.records if r.get("seed")==seed and r.get("generation")==0
                and r.get("method")=="initial" and r.get("initial_group")==group]
    def campaign_records(seed,family,method):
        return [r for r in journal.records if r.get("seed")==seed and r.get("grammar")==family and r.get("method")==method and r.get("generation",0)>0]
    try:
        context=build_physics(cfg)
        save_json(run_dir/"calibration.json",context.calibration)
        save_json(run_dir/"mechanisms.json",context.mechanisms)
        validation_calls=0
        if cfg.get("validate_physics",True):
            path=run_dir/"physics_validation.json"
            if path.exists() and resume:
                validation=json.loads(path.read_text())
            else:
                from validation import physics_smoke_tests
                validation=physics_smoke_tests(context)
                save_json(path,validation)
            validation_calls=validation["validation_candidate_calls"]
            print("Physical smoke validation passed:",validation_calls,"separate candidate calls",flush=True)
        print("Physics: DFN/OKane2022, isothermal, partially reversible plating.",flush=True)
        print("Target: calibrated stored-SOC",cfg["physics"]["initial_soc"],"to",cfg["physics"]["target_soc"],flush=True)
        evaluate=make_cached_evaluator(context,journal)
        grammar_gallery(cfg,run_dir)
        for seed in map(int,cfg["seeds"]):
            groups=make_anchor_groups(cfg,seed)
            save_initialization_figures(cfg,seed,groups,run_dir)
            for group,entries in groups.items():
                unit=f"anchors_{seed}_{group}"
                if unit not in done:
                    mark=offsets(run_dir); start=len(journal.records); pstart=len(journal.proposals)
                    for i,(protocol,meta) in enumerate(entries):
                        cid=f"shared_seed{seed}_{group}_initial{i:03d}"
                        record,trace=evaluate(protocol,cid)
                        record.update(protocol=protocol,grammar=group,method="initial",seed=seed,
                                      generation=0,selection_reason="shared_initial",sourceStage="initial",
                                      initial_group=group,**meta)
                        record["reward"],record["reward_status"],record["charge_progress"]=score_record(record,cfg)
                        journal.save_evaluation(record,trace,protocol)
                    commit_unit(run_dir,cfg,journal,unit,mark,start,pstart,"anchors",seed,family=group)
                    committed(unit)
                initial=init_records(seed,group)
                if len(initial)!=len(entries): raise RuntimeError("Restored anchor count mismatch: "+unit)
                print(f"Seed {seed} {group}: initial target reached {sum(bool(r['target_reached']) for r in initial)}/{len(initial)}",flush=True)
            for family in cfg["grammars"]:
                initial=init_records(seed,anchor_group(cfg,family))
                for method in cfg["methods"]:
                    unit=f"campaign_{seed}_{family}_{method}"
                    if unit not in done:
                        mark=offsets(run_dir); start=len(journal.records); pstart=len(journal.proposals)
                        result=run_campaign(family,method,cfg,evaluate,seed,initial_records=initial,journal=journal)
                        commit_unit(run_dir,cfg,journal,unit,mark,start,pstart,"campaign",seed,family,method,
                                    summary={"last_generation":result["generations"][-1]["generation"],
                                             "hypervolume_gross":result["generations"][-1]["hypervolume_gross"]})
                        committed(unit); del result
                    else:
                        print("Skipping committed campaign",unit,flush=True)
                    # Identical ledger-based reconstruction for uninterrupted
                    # and resumed runs; only the assigned anchors are included.
                    new=campaign_records(seed,family,method)
                    if len(new)!=cfg["search"]["generations"]*cfg["search"]["batch_size"]:
                        raise RuntimeError("Committed campaign physical count mismatch: "+unit)
                    gen=[r for r in journal.generations if r.get("seed")==seed and r.get("grammar")==family and r.get("method")==method]
                    if len(gen)!=cfg["search"]["generations"]+1: raise RuntimeError("Committed generation count mismatch: "+unit)
                    history=prepare_initial_records(initial,family,method,cfg)+new
                    campaigns.append(dict(grammar=family,method=method,seed=seed,history=history,generations=gen))
                    all_history.extend(history)
                    save_json(run_dir/"completed_campaigns.json",
                              [{k:r[k] for k in ("grammar","method","seed")} for r in campaigns])
        import pandas as pd
        anchors=[r for r in journal.records if r.get("generation")==0]
        fields=["candidate_id","seed","grammar","initial_group","initialization_strategy","initial_template",
                "initial_reference_index","initial_mode","initial_projection_rmse","target_reached","status",
                "time_min","gross_mAh","peak_mAh","dead_mAh","exposure_mAh_min","elapsed_s","final_soc","wall_s"]
        anchor_table=pd.DataFrame([{k:r.get(k) for k in fields} for r in anchors])
        anchor_table.to_csv(run_dir/"initialization_metrics.csv",index=False)
        init_stats=[]
        for (group,template,mode),a in anchor_table.groupby(["initial_group","initial_template","initial_mode"]):
            good=a[a.target_reached.astype(bool)]
            init_stats.append(dict(initial_group=group,initial_template=template,initial_mode=mode,
                attempts=len(a),successes=len(good),completion_rate=len(good)/len(a),
                mean_time_min=pd.to_numeric(good.time_min,errors="coerce").mean(),
                mean_gross_mAh=pd.to_numeric(good.gross_mAh,errors="coerce").mean(),
                mean_projection_rmse=pd.to_numeric(a.initial_projection_rmse,errors="coerce").mean()))
        pd.DataFrame(init_stats).to_csv(run_dir/"initialization_summary.csv",index=False)
        save_json(run_dir/"campaigns.json",[{k:v for k,v in r.items() if k not in {"history","proposals","generations"}} for r in campaigns])
        summary=report_run(run_dir,journal.records,journal.proposals,journal.protocols,cfg,campaign_history=all_history)
    except BaseException as exc:
        status="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed"
        save_json(run_dir/"failure.json",{"type":type(exc).__name__,"message":str(exc),"status":status})
        # Do not publish partial ledger rows: remote index describes only
        # completed transactions. The local raw files remain for inspection.
        journal.finalize(status,current_session_wall_s=time.perf_counter()-started,
                         actual_candidate_simulator_calls=len(journal.records))
        print("Local partial results:",run_dir,". Resume from last verified GitHub campaign using RESUME_RUN_ID.",flush=True)
        raise
    wall=time.perf_counter()-started
    manifest=journal.finalize("completed",total_wall_s=wall if not resume else None,current_session_wall_s=wall,
        campaign_generation_wall_s=sum(float(r.get("generation_wall_s",0) or 0) for r in journal.generations),
        actual_candidate_simulator_calls=len(journal.records),cache_hits=0,
        calibration_simulator_calls=context.calibration["simulator_calls"],
        validation_candidate_calls=validation_calls,logical_campaign_records=len(all_history),
        completed_campaigns=len(campaigns),resumed=bool(resume))
    try:
        publication=publish_completed(run_dir,cfg)
    except Exception as exc:
        publication={"status":"failed","error":str(exc),"local_results":str(run_dir)}
    save_json(run_dir/"publication_receipt.json",publication)
    manifest=read_manifest(run_dir)
    archive=make_results_zip(run_dir)
    print("Scientific execution: completed; current-session seconds:",round(wall,2),flush=True)
    print("Actual candidate simulator calls:",manifest["actual_candidate_simulator_calls"],flush=True)
    print("GitHub publication:",publication.get("status",publication),flush=True)
    if cfg["github"].get("mode")=="required" and publication.get("status")!="published":
        print("ERROR: final publication NOT verified. Resume from GitHub or retry locally before disconnecting.",flush=True)
    return dict(run_dir=str(run_dir),campaigns=campaigns,records=journal.records,campaign_history=all_history,
                proposals=journal.proposals,summary=summary,manifest=manifest,archive=str(archive),publication=publication)
