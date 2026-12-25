"""Fresh-run orchestration for the fixed-grammar experiment.

All initial protocols are generated and simulated in this execution. Shared
deterministic evaluations are explicit and counted separately from logical rows.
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
from search import run_campaign, score_record, METHODS
from reporting import RunJournal, save_json, json_safe, report_run, make_results_zip, refresh_manifest
from github_export import preflight_publish, publish_results


def make_config(profile="LIGHT", *, run_id=None):
    profile = str(profile).upper()
    if profile not in {"LIGHT", "FULL", "HEAVY"}:
        raise ValueError("Choose LIGHT, FULL or HEAVY.")
    heavy = profile == "HEAVY"
    full = profile != "LIGHT"
    return {
        "schema_version": "3.0", "notebook_version": "3.2.0", "profile": profile,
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
            "initial_size": 24 if full else 12, "generations": 40 if heavy else (20 if full else 3),
            "pool_size": 96 if full else 24, "batch_size": 6 if full else 2, "n_priority": 4 if full else 1, "beta": 1.0,
            "dkl_min_train": 6, "dkl_steps": 60 if full else 25,
            "flow_bins":12,"flow_steps":35 if full else 20,"flow_lr":.003,"flow_beta":1.,"flow_epsilon":.12,
            "time_ref_min": 180.0, "damage_ref_mAh": 50.0,
            "time_weight": 1.0, "damage_weight": 1.0,
            "incomplete_penalty": 10.0, "failure_penalty": 20.0,
        },
        "github": {
            "mode": "required", "checkpoint_each_grammar": True, "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "2 Evolutionary Control/results_v3",
        },
        "metrics": {"hypervolume_reference": [180.0, 100.0], "risk_references":{"peak_mAh":100.,"dead_mAh":1.,"exposure_mAh_min":10000.}},
    }


def budget_summary(cfg):
    a = len(cfg["grammars"]) * len(cfg["methods"])
    n, g, b, p = (int(cfg["search"][k]) for k in
                   ("initial_size", "generations", "batch_size", "pool_size"))
    s = len(cfg["seeds"])
    return {"campaigns": a*s, "shared_initial_evaluations": n*s,
            "new_selected_evaluations": a*g*b*s,
            "candidate_simulator_attempts": (n+a*g*b)*s,
            "calibration_simulator_calls": 2,
            "physical_validation_calls": "up to six separate smoke attempts (if enabled)",
            "logical_campaign_records": a*(n+g*b)*s,
            "eligible_candidate_proposals": a*g*p*s,
            "selected_fraction": b/p,
            "notes": "Shared anchors evaluated once per seed; all selected new candidates are simulated (no cross-campaign cache). Calibration calls separate."}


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


def execute_study(cfg, run_dir, source_dir=None):
    """Run complete fresh study; previously saved numerical data are never loaded."""
    cfg = copy.deepcopy(cfg)
    g=cfg["grammar"]; h=float(g["max_horizon_s"]); vmax=float(g["voltage_max_V"])
    g["max_duration_s"]=min(float(g["max_duration_s"]),h)
    cfg["physics"]["upper_voltage_cutoff_V"]=vmax
    cfg["search"]["time_ref_min"]=h/60.
    cfg["metrics"]["hypervolume_reference"][0]=h/60.
    run_dir = Path(run_dir)
    if (run_dir/"evaluations.jsonl").exists():
        raise ValueError("This run_id already has results. Use a new run_id for a fresh study.")
    started = time.perf_counter()
    journal = RunJournal(run_dir, cfg)
    if source_dir is not None:
        import shutil
        target = run_dir/"source_code"
        target.mkdir(exist_ok=True)
        source_files = sorted(Path(source_dir).glob("*.py"))
        hashes = {}
        for f in source_files:
            shutil.copyfile(f, target/f.name)
            hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        save_json(run_dir/"source_hashes.json", hashes)
    save_json(run_dir/"budget.json", budget_summary(cfg))
    publish_start = preflight_publish(run_dir, cfg)
    print("GitHub preflight:", publish_start.get("status", publish_start), flush=True)
    campaigns = []
    all_history = []
    status = "completed"
    checkpoints = []
    def checkpoint(seed, family):
        if not cfg["github"].get("checkpoint_each_grammar", True) or cfg["github"].get("mode") == "off":
            return
        refresh_manifest(run_dir, status="running", completed_campaigns=len(campaigns),
                         actual_candidate_simulator_calls=sum(bool(r.get("actual_simulation", True)) for r in journal.records))
        try:
            receipt = publish_results(run_dir, cfg, stage="checkpoint")
        except Exception as exc:
            receipt = {"status": "failed", "error": str(exc)}
        checkpoints.append({"seed": int(seed), "grammar": family, **receipt})
        if receipt.get("status") != "published":
            print("WARNING: checkpoint not published. Local data are intact; publication will be attempted again.", flush=True)
    try:
        context = build_physics(cfg)
        save_json(run_dir/"calibration.json", context.calibration)
        save_json(run_dir/"mechanisms.json", context.mechanisms)
        validation_calls=0
        if cfg.get("validate_physics",True):
            from validation import physics_smoke_tests
            validation=physics_smoke_tests(context)
            validation_calls=validation["validation_candidate_calls"]
            save_json(run_dir/"physics_validation.json",validation)
            print("Physical smoke validation passed:",validation_calls,"separate candidate calls",flush=True)
        print("Physics: DFN/OKane2022, isothermal, partially reversible plating.", flush=True)
        print("Target: calibrated stored-SOC", cfg["physics"]["initial_soc"], "to", cfg["physics"]["target_soc"], flush=True)
        evaluate = make_cached_evaluator(context, journal)
        grammar_gallery(cfg, run_dir)
        for seed in cfg["seeds"]:
            initial = []
            anchors = make_initial_protocols("hold", cfg, np.random.default_rng(int(seed)))
            for i, protocol in enumerate(anchors):
                cid = f"shared_seed{seed}_initial{i:03d}"
                record, trace = evaluate(protocol, cid)
                record.update(protocol=protocol, grammar="hold", method="initial",
                              seed=int(seed), generation=0, selection_reason="shared_initial", sourceStage="initial")
                record["reward"], record["reward_status"], record["charge_progress"] = score_record(record, cfg)
                initial.append(record)
                journal.save_evaluation(record, trace, protocol)
            print(f"Seed {seed}: initial target reached {sum(bool(r['target_reached']) for r in initial)}/{len(initial)}", flush=True)
            for family in cfg["grammars"]:
                for method in cfg["methods"]:
                    result = run_campaign(family, method, cfg, evaluate, int(seed),
                                          initial_records=initial, journal=journal)
                    campaigns.append(result)
                    all_history.extend(result["history"])
                    save_json(run_dir/"completed_campaigns.json", [{"grammar":r["grammar"],"method":r["method"],"seed":r["seed"]} for r in campaigns])
                checkpoint(seed, family)
        save_json(run_dir/"campaigns.json", [{k:v for k,v in r.items() if k not in {"history", "proposals", "generations"}} for r in campaigns])
        summary = report_run(run_dir, journal.records, journal.proposals, journal.protocols,
                             cfg, campaign_history=all_history)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        save_json(run_dir/"failure.json", {"type": type(exc).__name__, "message": str(exc), "status":status})
        save_json(run_dir/"checkpoint_publications.json", checkpoints)
        journal.finalize(status, total_wall_s=time.perf_counter()-started,
                         actual_candidate_simulator_calls=sum(r.get("actual_simulation", True) for r in journal.records))
        make_results_zip(run_dir)
        print("Partial results preserved:", run_dir, flush=True)
        # Already published checkpoints remain reachable after interruption.
        raise
    wall = time.perf_counter()-started
    save_json(run_dir/"checkpoint_publications.json", checkpoints)
    manifest = journal.finalize(status, total_wall_s=wall,
        actual_candidate_simulator_calls=sum(bool(r.get("actual_simulation", True)) for r in journal.records),
        cache_hits=sum(bool(r.get("cache_hit", False)) for r in journal.records),
        calibration_simulator_calls=context.calibration["simulator_calls"],
        validation_candidate_calls=validation_calls,
        logical_campaign_records=len(all_history), completed_campaigns=len(campaigns))
    archive = make_results_zip(run_dir)
    # Publishing failure cannot erase completed scientific results or require re-simulation.
    try:
        publication = publish_results(run_dir, cfg, stage="completed")
    except Exception as exc:
        publication = {"status":"failed","error":str(exc),"local_results":str(run_dir)}
    save_json(run_dir/"publication_receipt.json", publication)
    archive = make_results_zip(run_dir)
    print("Scientific execution:", status, "wall seconds:", round(wall, 2), flush=True)
    print("Actual candidate simulator calls:", manifest["actual_candidate_simulator_calls"], flush=True)
    print("GitHub publication:", publication.get("status", publication), flush=True)
    if cfg["github"].get("mode") == "required" and publication.get("status") != "published":
        print("ERROR: GitHub final publication NOT verified. Keep this runtime and run the publication retry cell.", flush=True)
    return dict(run_dir=str(run_dir), campaigns=campaigns, records=journal.records,
                campaign_history=all_history, proposals=journal.proposals,
                summary=summary, manifest=manifest, archive=str(archive), publication=publication)
