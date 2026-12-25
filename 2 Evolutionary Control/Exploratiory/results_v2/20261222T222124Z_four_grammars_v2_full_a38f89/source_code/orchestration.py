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
from search import run_campaign, score_record
from reporting import RunJournal, save_json, json_safe, report_run, make_results_zip
from github_export import preflight_publish, publish_results


def make_config(profile="LIGHT", *, run_id=None):
    profile = str(profile).upper()
    if profile not in {"LIGHT", "FULL"}:
        raise ValueError("Choose LIGHT or FULL.")
    full = profile == "FULL"
    return {
        "schema_version": "2.0", "notebook_version": "2.0.0", "profile": profile,
        "run_id": run_id, "grammars": list(GRAMMARS),
        "methods": ["Random", "GA", "DKL-GA"], "seeds": [42],
        "physics": {
            "model": "DFN", "parameter_set": "OKane2022", "initial_soc": .2,
            "target_soc": .8, "temperature_K": 298.15, "mesh_points": 20 if full else 12,
            "period_s": 2.0 if full else 5.0, "rtol": 1e-6, "atol": 1e-8,
            "upper_voltage_cutoff_V": 5.0, "lower_voltage_cutoff_V": 2.5,
            "diagnostic_current_A": 15.0, "diagnostic_voltage_V": [3.4, 4.2],
        },
        "grammar": {
            "max_segments": 8, "min_duration_s": 60.0,
            "max_duration_s": 10800.0, "max_horizon_s": 10800.0,
            "current_bounds_A": [-15.0, 0.0], "voltage_bounds_V": [3.4, 5.0],
            "voltage_max_V": 5.0, "finish_voltage_min_V": 3.4, "min_finish_budget_s": 60.0,
            "lagrange_degree": 3, "fourier_harmonics": 2,
            "fourier_amplitude_fraction": .20,
            "parameter_mutation_fraction": .10, "operator_regime": "structural",
        },
        "search": {
            "initial_size": 24 if full else 12, "generations": 20 if full else 2,
            "pool_size": 96, "batch_size": 6, "n_priority": 4, "beta": 1.0,
            "dkl_min_train": 6, "dkl_steps": 60 if full else 35,
            "time_ref_min": 180.0, "damage_ref_mAh": 50.0,
            "time_weight": 1.0, "damage_weight": 1.0,
            "incomplete_penalty": 10.0, "failure_penalty": 20.0,
        },
        "github": {
            "mode": "auto", "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "2 Evolutionary Control/results_v2",
        },
        "metrics": {"hypervolume_reference": [180.0, 100.0]},
    }


def budget_summary(cfg):
    a = len(cfg["grammars"]) * len(cfg["methods"])
    n, g, b, p = (int(cfg["search"][k]) for k in
                   ("initial_size", "generations", "batch_size", "pool_size"))
    s = len(cfg["seeds"])
    return {"campaigns": a*s, "shared_initial_evaluations": n*s,
            "new_selected_evaluations": a*g*b*s,
            "candidate_simulator_attempts_upper_bound": (n+a*g*b)*s,
            "calibration_simulator_calls": 2,
            "logical_campaign_records": a*(n+g*b)*s,
            "eligible_candidate_proposals": a*g*p*s,
            "selected_fraction": b/p,
            "notes": "Deterministic exact-command cache can reduce simulator calls; calibration calls are separate."}


def physical_program_key(protocol):
    """Canonicalize exact constant special cases across representation families."""
    family = protocol["grammar"]
    segments = []
    for seg in protocol["segments"]:
        c = [float(v) for v in seg["coeff"]]
        constant = (family == "hold" or
            (family in ("ramp", "lagrange") and all(v == c[0] for v in c)) or
            (family == "fourier" and c[0] == c[1] and all(v == 0 for v in c[2:])))
        segments.append([seg["mode"], float(seg["duration_s"]),
                         "constant" if constant else family, [c[0]] if constant else c])
    return hashlib.sha256(json.dumps([segments,float(protocol["finish_voltage_V"])], separators=(",", ":")).encode()).hexdigest()


def make_cached_evaluator(context, journal):
    cache = {}
    def evaluator(protocol, candidate_id):
        key = physical_program_key(protocol)
        if key in cache:
            previous = cache[key]
            source_id = previous["candidate_id"]
            path = journal.run_dir / "traces" / f"{source_id}.npz"
            trace = {}
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    trace = {name: z[name] for name in z.files}
            record = copy.deepcopy(previous)
            record.update(candidate_id=candidate_id, cache_hit=True, actual_simulation=False,
                          cached_from=source_id, original_wall_s=record.get("wall_s"), wall_s=0.0)
            return record, trace
        record, trace = evaluate_protocol(protocol, context, candidate_id)
        record.update(cache_hit=False, actual_simulation=True, physical_program_key=key)
        cache[key] = copy.deepcopy(record)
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
    try:
        context = build_physics(cfg)
        save_json(run_dir/"calibration.json", context.calibration)
        save_json(run_dir/"mechanisms.json", context.mechanisms)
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
        save_json(run_dir/"campaigns.json", [{k:v for k,v in r.items() if k not in {"history", "proposals"}} for r in campaigns])
        summary = report_run(run_dir, journal.records, journal.proposals, journal.protocols,
                             cfg, campaign_history=all_history)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        save_json(run_dir/"failure.json", {"type": type(exc).__name__, "message": str(exc), "status":status})
        journal.finalize(status, total_wall_s=time.perf_counter()-started,
                         actual_candidate_simulator_calls=sum(r.get("actual_simulation", True) for r in journal.records))
        make_results_zip(run_dir)
        raise
    wall = time.perf_counter()-started
    manifest = journal.finalize(status, total_wall_s=wall,
        actual_candidate_simulator_calls=sum(bool(r.get("actual_simulation", True)) for r in journal.records),
        cache_hits=sum(bool(r.get("cache_hit", False)) for r in journal.records),
        calibration_simulator_calls=context.calibration["simulator_calls"],
        logical_campaign_records=len(all_history), completed_campaigns=len(campaigns))
    archive = make_results_zip(run_dir)
    # Publishing failure cannot erase completed scientific results or require re-simulation.
    publication = publish_results(run_dir, cfg, stage="completed")
    save_json(run_dir/"publication_receipt.json", publication)
    archive = make_results_zip(run_dir)
    print("Scientific execution:", status, "wall seconds:", round(wall, 2), flush=True)
    print("Actual candidate simulator calls:", manifest["actual_candidate_simulator_calls"], flush=True)
    print("GitHub publication:", publication.get("status", publication), flush=True)
    return dict(run_dir=str(run_dir), campaigns=campaigns, records=journal.records,
                campaign_history=all_history, proposals=journal.proposals,
                summary=summary, manifest=manifest, archive=str(archive), publication=publication)
