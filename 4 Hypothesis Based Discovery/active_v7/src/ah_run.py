"""Fresh or locally resumed active GA + DKL waveform-identification campaigns."""
from __future__ import annotations
import copy
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from ah_grammar import (GRAMMARS, admissible_program, constant_segment,
                        normalize_program, physical_program_key, sample_protocol)
from ah_physics import build_physics, evaluate_protocol
from ah_hypotheses import (HypothesisBank, HYPOTHESIS_NAMES, default_inference_config,
                           transform_damage, stable_log_normalize, categorical_entropy)
from ah_parameters import default_parameter_config, parameter_grid, parameter_grid_manifest
from ah_parametric import ParametricHypothesisBank
from ah_parameter_io import (parameters_enabled, load_parameter_features,
    persist_parameter_features, training_records_with_parameters, verify_parameter_sidecars)
from ah_search import fit_response_dkl, propose_informative
from ah_actions import action_key, observation_key, observation_time, with_readout
from ah_features import extract_hypothesis_features
from ah_reporting import (RunJournal, save_json, append_json, read_jsonl, json_safe,
                          report_run, make_results_zip, environment_info, write_progress)
from ah_github import preflight_publish, publish_results
from ah_restore import (write_integrity_manifest, verify_integrity, verify_resume_compatibility,
                        verify_journal_traces, science_signature)


PROFILE_PRESETS = {
    "LIGHT": dict(hours=.5, seeds=[42], initial=16, rounds=8, heldout=16,
                  population=32, generations=2, information=32, finalist_information=96, dkl_steps=40),
    "MEDIUM": dict(hours=2, seeds=[42, 123, 2026], initial=32, rounds=20, heldout=48,
                   population=64, generations=3, information=64, finalist_information=192, dkl_steps=80),
    "FULL": dict(hours=12, seeds=[42, 123, 2026], initial=32, rounds=120, heldout=48,
                 population=64, generations=3, information=64, finalist_information=192, dkl_steps=80),
    "HEAVY": dict(hours=24, seeds=[42, 123, 2026], initial=32, rounds=240, heldout=48,
                  population=64, generations=3, information=64, finalist_information=192, dkl_steps=80),
}


class PublicationPausedError(RuntimeError):
    """A verified remote checkpoint is required before more experiments."""


def make_config(profile="LIGHT", run_id=None):
    profile = str(profile).upper()
    if profile not in PROFILE_PRESETS:
        raise ValueError("RUN_PROFILE must be LIGHT, MEDIUM, FULL or HEAVY")
    preset = PROFILE_PRESETS[profile]
    full = profile != "LIGHT"
    inference = default_inference_config()
    inference.update(damage_scale_mAh=1., feature_scales=[1., 1., .1, .1])
    return {
        "schema_version": "active-hypotheses-7.0", "notebook_version": "7.0.0",
        "profile": profile, "run_id": run_id, "grammars": list(GRAMMARS),
        "seeds": list(preset["seeds"]),
        "policies": ["epsilon_mixture"],
        "method": "Exact waveform algebra + GA + joint DKL, epsilon-mixture joint hypothesis and structural-parameter design",
        "source_baseline": "active-hypotheses-6.0.0 ordinary-code notebook + joint information acquisition",
        "runtime": {"budget_seconds": int(3600*preset["hours"]),
                    "finalization_reserve_seconds": max(300, int(540*preset["hours"])),
                    "schedule": "round_robin_seeds_and_families"},
        "physics": {"model": "DFN", "parameter_set": "OKane2022", "initial_soc": .2,
            "target_soc": .8, "temperature_K": 298.15, "mesh_points": 20,
            "period_s": 1.0, "rtol": 1e-6, "atol": 1e-8,
            "upper_voltage_cutoff_V": 4.21, "lower_voltage_cutoff_V": 2.5,
            "diagnostic_current_A": 30., "diagnostic_voltage_V": [3.4, 4.2]},
        "experiment": {"probe_duration_s": 600., "current_ref_A": 5., "time_ref_s": 600.,
            "threshold": 1., "observation_rest_s": 0., "enforce_response_limits": True,
            "readout_times_s": [30., 60., 150., 300., 450., 600.], "charge_gate_Ah": 1.5,
            "memory_tau_s": 240., "primary_outcome": "gross_observation_mAh"},
        "validation_design": {"heldout_distribution": "shared_family_regime_stratified",
            "physical_regimes": ["current_steps", "current_voltage", "pulse_rest", "high_current_voltage_tail"],
            "shared_per_seed": True, "freeze_all_campaigns_before_test": True,
            "reserved_design_seed_offset": 907007,
            "scope": "four waveform families crossed with four physical regimes; reserved before learning; common test across all policies/families in a seed"},
        "grammar": {"max_segments": 8, "min_duration_s": 30., "max_duration_s": 600.,
            "max_horizon_s": 600., "current_bounds_A": [-15., 0.], "voltage_bounds_V": [3.4, 4.2],
            "allowed_modes": ["I", "V"], "lagrange_degree": 5,
            "fourier_harmonics": 4,
            "fourier_amplitude_fraction": .12, "parameter_mutation_fraction": .10,
            "operator_regime": "structural", "enable_global_duration": False},
        "search": {"initial_size": preset["initial"],
            "rounds": preset["rounds"],
            "heldout_size": preset["heldout"], "batch_size": 1,
            "population_size": preset["population"], "ga_generations": preset["generations"],
            "dkl_steps": preset["dkl_steps"], "dkl_hidden": 32, "dkl_latent": 4,
            "dkl_lr": .015, "response_draws": 4,
            "info_samples": preset["information"], "focus": "global", "design_epsilon": .2,
            "parameter_information_weight": .25,
            "finalist_count": 3,
            "finalist_info_samples": preset["finalist_information"],
            "dkl_min_train": 4, "immigrant_fraction": .15,
            "encoder_segment_samples": 64 if full else 32,
            "crossover_probability": .35, "tournament_size": 3},
        "inference": inference,
        "functional_parameters": default_parameter_config(profile),
        "adequacy": {"minimum_eligible_heldout": 32 if full else 8,
            "minimum_eligible_per_stratum": 6 if full else 1,
            "minimum_eligible_per_family": 6 if full else 1,
            "minimum_90pct_coverage": .75,
            "maximum_log_rmse": .5, "minimum_model_probability": .95,
            "minimum_transformed_response_range": .01},
        "github": {"mode": "required", "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "4 Hypothesis Based Discovery/results_v7",
            "checkpoint_seconds": 300, "max_blob_mib": 30, "max_commit_retries": 8},
    }


def validate_config(cfg):
    runtime = cfg["runtime"]
    if not 0 < float(runtime["finalization_reserve_seconds"]) < float(runtime["budget_seconds"]):
        raise ValueError("The finalization reserve must lie inside the positive study time budget")
    if not cfg["grammars"] or any(g not in GRAMMARS for g in cfg["grammars"]):
        raise ValueError("Choose one or more of hold, ramp, lagrange, fourier")
    if len(set(cfg["grammars"])) != len(cfg["grammars"]):
        raise ValueError("Duplicate grammar campaigns are not independent experiments")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("SEEDS must be a nonempty list of distinct integers")
    if int(cfg["search"]["batch_size"]) != 1:
        raise ValueError("This notebook evaluates one candidate then updates; use batch_size=1")
    if int(cfg["search"]["initial_size"]) < 6:
        raise ValueError("Use at least six initial programs for DKL warmup")
    if cfg["search"]["focus"] != "global":
        raise ValueError("V7 uses global epsilon-mixture design; focus must be global")
    if cfg.get("policies") != ["epsilon_mixture"]:
        raise ValueError("V7 runs only the epsilon_mixture policy")
    e, g = cfg["experiment"], cfg["grammar"]
    if min(e["probe_duration_s"], e["current_ref_A"], e["time_ref_s"]) <= 0 or e["threshold"] < 0:
        raise ValueError("Positive reference scales/horizon and nonnegative threshold are required")
    if not 0 < cfg["physics"]["initial_soc"] < 1:
        raise ValueError("INITIAL_SOC must lie strictly between 0 and 1")
    times = np.asarray(e["readout_times_s"], float)
    if times.ndim != 1 or not len(times) or np.any(~np.isfinite(times)) or np.any(times <= 0) or np.any(times > e["probe_duration_s"]):
        raise ValueError("Readout times must be finite, positive and within the probe")
    if len(set(times.tolist())) != len(times):
        raise ValueError("Readout times must be distinct")
    if e["memory_tau_s"] <= 0 or e["charge_gate_Ah"] < 0:
        raise ValueError("Memory time must be positive and charge gate nonnegative")
    if e.get("observation_rest_s", 0.) != 0:
        raise ValueError("Use planned in-probe readouts and explicit rest segments")
    g["max_duration_s"] = e["probe_duration_s"]
    g["max_horizon_s"] = e["probe_duration_s"]
    if g["max_segments"] * g["min_duration_s"] > e["probe_duration_s"]:
        raise ValueError("Maximum segments times minimum duration exceeds the probe horizon")
    if not set(g["allowed_modes"]).issubset({"I", "V"}) or not g["allowed_modes"]:
        raise ValueError("Allowed modes must contain I, V, or both")
    if g.get("enable_global_duration", False):
        raise ValueError("The V7 study fixes the horizon; global-duration mutation requires a separate study")
    if not 0 <= float(cfg["search"].get("design_epsilon", .2)) <= 1:
        raise ValueError("design_epsilon must lie in [0, 1]")
    parameter_weight = float(cfg["search"].get("parameter_information_weight", 0.))
    if not np.isfinite(parameter_weight) or parameter_weight < 0:
        raise ValueError("parameter_information_weight must be finite and nonnegative")
    if int(cfg["search"]["rounds"]) < 0 or int(cfg["search"]["heldout_size"]) < 1:
        raise ValueError("Rounds must be nonnegative and heldout_size positive")
    if parameters_enabled(cfg):
        parameter_grid(cfg)
    return cfg


def budget_summary(cfg):
    s = cfg["search"]
    campaigns = len(cfg["grammars"]) * len(cfg["seeds"]) * len(cfg["policies"])
    seeds = len(cfg["seeds"])
    initial, heldout = seeds*int(s["initial_size"]), seeds*int(s["heldout_size"])
    adaptive = campaigns*int(s["rounds"])
    per = int(s["initial_size"]) + int(s["rounds"]) + int(s["heldout_size"])
    return {"campaigns": campaigns, "initial_per_campaign": s["initial_size"],
            "adaptive_per_campaign": s["rounds"], "heldout_per_campaign": s["heldout_size"],
            "shared_initial_physical_calls": initial, "adaptive_physical_attempts": adaptive,
            "shared_heldout_physical_calls": heldout,
            "candidate_calls_upper_bound": initial+adaptive+heldout,
            "planned_candidate_attempts": initial+adaptive+heldout,
            "logical_campaign_observations": campaigns*per, "calibration_calls_per_session": 2,
            "time_budget_hours": cfg["runtime"]["budget_seconds"]/3600.,
            "finalization_reserve_minutes": cfg["runtime"]["finalization_reserve_seconds"]/60.,
            "validation_calls": "Calibration and optional physical validation are recorded separately",
            "note": "Generation targets are upper bounds. The elapsed-time limit can end discovery early; reserved tests follow frozen forecasts. Initial/test programs are physically shared once per seed. Failed attempts consume budget. Recovery retries are counted separately. Seeds are not independent battery cells."}


def _science_signature(cfg):
    return science_signature(json_safe(cfg))


def _program(family, segments, cfg):
    return normalize_program({"grammar": family,
        "segments": [constant_segment(mode, duration, value, family, cfg) for mode, duration, value in segments]}, cfg)


def _heldout_program(family, cfg, rng, stratum):
    """Independent predeclared physical-regime draws, not outcome-selected cases.

    These narrower strata improve completed-validation coverage. They do not
    certify prediction over every admissible command. Parameters are drawn
    before initial or active observations, shared between policies, and never
    adjusted according to any candidate's prediction error.
    """
    horizon = float(cfg["experiment"]["probe_duration_s"])
    modes = set(cfg["grammar"]["allowed_modes"])
    if modes == {"V"}:
        pattern = [("V", 1., float(rng.uniform(3.75, 3.90)))]
        preferred = .75
    elif stratum == 0 or modes == {"I"}:
        fraction = float(rng.uniform(.35, .65))
        pattern = [("I", fraction, -float(rng.uniform(2., 6.))),
                   ("I", 1.-fraction, -float(rng.uniform(2., 6.)))]
        preferred = float(rng.choice([.5, .75, 1.]))
    elif stratum == 1:
        fraction = float(rng.uniform(.53, .60))
        pattern = [("I", fraction, -float(rng.uniform(5.8, 6.2))),
                   ("V", 1.-fraction, float(rng.uniform(4.03, 4.08)))]
        preferred = .75
    elif stratum == 2:
        lead, gap = float(rng.uniform(.23, .32)), float(rng.uniform(.12, .20))
        pattern = [("I", lead, -float(rng.uniform(6.5, 7.5))), ("I", gap, 0.),
                   ("I", 1.-lead-gap, -float(rng.uniform(6., 7.5)))]
        preferred = 1.
    else:
        fraction = float(rng.uniform(.105, .13))
        pattern = [("I", fraction, -float(rng.uniform(14.2, 14.8))),
                   ("V", 1.-fraction, float(rng.uniform(4.13, 4.16)))]
        preferred = 1.
    p = _program(family, [(mode, fraction*horizon, value) for mode, fraction, value in pattern], cfg)
    if family != "hold":
        # Keep the chosen grammar's nonconstant shapes in validation. Rest
        # segments remain exactly zero; all continuous bounds are still checked.
        for segment in p["segments"]:
            if segment["mode"] == "I" and all(abs(x) < 1e-12 for x in segment["coeff"]):
                continue
            amplitude = .08 if segment["mode"] == "I" else .002
            c = np.asarray(segment["coeff"], float)
            if family == "fourier":
                c[:2] += rng.uniform(-amplitude, amplitude, 2)
                c[2:] += rng.uniform(-amplitude*.1, amplitude*.1, len(c)-2)
            else:
                c += rng.uniform(-amplitude, amplitude, len(c))
            segment["coeff"] = c.tolist()
    choices = np.asarray(cfg["experiment"]["readout_times_s"], float)
    return with_readout(p, cfg, value=float(choices[np.argmin(abs(choices-preferred*horizon))]))


def seed_programs(family, cfg, seed, count, excluded=None, heldout=False):
    """Diverse programs; no matched-functional constraints are imposed."""
    rng = np.random.default_rng(int(seed) + (900001 if heldout else 501))
    horizon = cfg["experiment"]["probe_duration_s"]
    patterns = [
        ([("I", 1., -3.)], 300.), ([("I", 1., -6.)], 600.),
        ([("I", .5, -6.), ("V", .5, 4.10)], 450.),
        ([("I", .1, -15.), ("V", .9, 4.18)], 600.),
        ([("I", .1, -10.), ("I", .9, -2.)], 600.),
        ([("I", .3, -6.), ("I", .2, 0.), ("V", .5, 4.10)], 600.),
        ([("V", 1., 3.85)], 150.), ([("I", .35, 0.), ("V", .65, 3.90)], 450.),
        # Early anchors expose gate and memory timing before adaptive selection.
        # These are two additional distinct waveforms inside the same initial budget.
        ([("I", .1, -5.), ("I", .9, -2.)], 30.),
        ([("I", .05, -12.), ("I", .05, 0.), ("I", .9, -4.)], 60.),
    ] if not heldout else []
    out, seen = [], set(excluded or [])
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > 10000:
            raise RuntimeError("Could not create enough distinct admissible programs in the requested grammar")
        if patterns:
            pattern, preferred_readout = patterns.pop(0)
            if any(mode not in cfg["grammar"]["allowed_modes"] for mode, _, _ in pattern):
                continue
            bounds = {"I": cfg["grammar"]["current_bounds_A"], "V": cfg["grammar"]["voltage_bounds_V"]}
            if any(not bounds[mode][0] <= value <= bounds[mode][1] for mode, _, value in pattern):
                continue
            p = _program(family, [(mode, fraction*horizon, value) for mode, fraction, value in pattern], cfg)
            choices = np.asarray(cfg["experiment"]["readout_times_s"], float)
            # Anchor timing is declared before any response is observed. If the
            # user's grid differs, select its nearest permitted observation.
            readout = float(choices[np.argmin(abs(choices-preferred_readout/600.*horizon))])
            p = with_readout(p, cfg, value=readout)
        elif heldout and cfg.get("validation_design", {}).get("heldout_distribution") == "prespecified_stratified":
            p = _heldout_program(family, cfg, rng, len(out) % 4)
        else:
            p = normalize_program(sample_protocol(family, cfg, rng), cfg)
            p = with_readout(p, cfg, rng)
        if not admissible_program(p, cfg):
            continue
        key = physical_program_key(p)
        prefix = observation_key(p, cfg)
        if key not in seen and prefix not in seen:
            seen.update([key, prefix]); out.append(p)
    return out


def _learning_records(journal, campaign, eligible_only=False):
    result, seen = [], set()
    for r in journal.records:
        if r["campaign"] != campaign or r.get("stage") == "heldout":
            continue
        keys = {r["physical_program_key"], r.get("observation_key", r["physical_program_key"])}
        if keys.intersection(seen):
            continue
        seen.update(keys)
        if not eligible_only or r.get("eligible_damage"):
            result.append(r)
    return result


def _fit_bank(journal, campaign, cfg, max_round=None):
    good = _learning_records(journal, campaign, eligible_only=True)
    if max_round is not None:
        good = [r for r in good if int(r.get("round", 0)) <= int(max_round)]
    if parameters_enabled(cfg):
        count = parameter_grid(cfg)["nodes_per_hypothesis"]
        F = np.asarray([load_parameter_features(r, journal.run_dir, cfg) for r in good], dtype=float).reshape(-1, 4, count)
    else:
        F = np.asarray([r["features"] for r in good], dtype=float).reshape(-1, 4)
    y = np.asarray([r["outcome_y"] for r in good], dtype=float)
    return _new_bank(cfg).fit(F, y)


def _new_bank(cfg):
    return ParametricHypothesisBank(cfg) if parameters_enabled(cfg) else HypothesisBank(cfg)


def _fit_dkl_with_design(training, bank, cfg, fit_seed, run_dir):
    if not parameters_enabled(cfg):
        return fit_response_dkl(training, cfg, fit_seed), bank
    representatives = int(cfg["functional_parameters"]["design_nodes_per_hypothesis"])
    design_bank = bank.design_view(representatives)
    records = training_records_with_parameters(training, run_dir, cfg)
    dkl = fit_response_dkl(records, cfg, fit_seed, parameter_design=design_bank.design_indices)
    return dkl, design_bank


def _snapshot(bank, campaign, round_index, dkl=None):
    value = bank.snapshot()
    value.update(campaign=campaign, round=int(round_index), n_learning=int(bank.n_observations),
                 weights=bank.weights.tolist(), log_evidence=bank.log_evidence.tolist(),
                 entropy_nats=float(categorical_entropy(bank.weights)))
    if hasattr(bank, "parameter_weights"):
        value["_parameter_weights"] = np.asarray(bank.parameter_weights, float)
        value["functional_parameter_grid_id"] = parameter_grid(bank.config)["grid_id"]
    if dkl is not None:
        value["dkl_diagnostics"] = dkl.diagnostics
    return value


def _replay_pending_action(plan, cid, campaign, round_index, bank, cfg, blocked):
    """Reuse a durable prospective decision, never re-optimize it on resume."""
    if (plan.get("candidate_id") != cid or plan.get("campaign") != campaign
            or plan.get("stage") != "active" or int(plan.get("round", -1)) != round_index):
        raise ValueError("Pending plan does not match the resumed campaign and round")
    program = copy.deepcopy(plan["protocol"])
    identities = {"action_key": action_key(program, cfg),
                  "physical_program_key": physical_program_key(program),
                  "observation_key": observation_key(program, cfg)}
    if any(plan.get(key) != value for key, value in identities.items()):
        raise ValueError("Pending plan identity does not match its saved waveform/readout")
    if not admissible_program(program, cfg):
        raise ValueError("Pending plan is outside the unchanged scientific configuration")
    if {identities["physical_program_key"], identities["observation_key"]}.intersection(blocked):
        raise ValueError("Pending plan duplicates an observation or a reserved held-out program")
    old = plan.get("hypothesis_state_before_simulation") or {}
    if (old.get("names") != list(bank.names)
            or old.get("n_observations") != int(bank.n_observations)
            or not np.allclose(old.get("log_evidence", []), bank.log_evidence, rtol=0., atol=1e-9)
            or not np.allclose(old.get("weights", []), bank.weights, rtol=1e-9, atol=1e-14)):
        raise ValueError("Pending plan's presimulation hypothesis state does not match the saved observations")
    selection = copy.deepcopy(plan.get("selection") or {})
    if selection.get("action_key") != identities["action_key"] or not selection.get("selected"):
        raise ValueError("Pending plan has no matching prospective selection record")
    return program, selection



def policy_config(cfg, policy):
    """Bind the sole design policy without changing inference settings."""
    if policy != "epsilon_mixture":
        raise ValueError("V7 runs only the epsilon_mixture policy")
    result = copy.deepcopy(cfg)
    result["search"]["design_epsilon"] = float(cfg["search"].get("design_epsilon", .2))
    result["active_policy"] = policy
    return result


def _convert_shared_anchor(program, family, cfg):
    if program["grammar"] != "hold":
        raise ValueError("Universal initial anchors must be exactly piecewise constant")
    converted = {"grammar": family,
                 "segments": [constant_segment(s["mode"], s["duration_s"], s["coeff"][0], family, cfg)
                              for s in program["segments"]],
                 "observation_time_s": observation_time(program, cfg)}
    if not admissible_program(converted, cfg) or physical_program_key(converted) != physical_program_key(program):
        raise ValueError("Shared anchor conversion changed its physical waveform")
    if observation_key(converted, cfg) != observation_key(program, cfg):
        raise ValueError("Shared anchor conversion changed its observed prefix")
    return converted


def make_shared_design(cfg, seed):
    """Reserve common initial/test experiments before any outcome is available."""
    initial = seed_programs("hold", cfg, seed, int(cfg["search"]["initial_size"]))
    seen = {key for p in initial for key in (physical_program_key(p), observation_key(p, cfg))}
    families = list(cfg["validation_design"].get("test_grammars", cfg["grammars"]))
    rng = np.random.default_rng(int(seed) + int(cfg["validation_design"].get("reserved_design_seed_offset", 907007)))
    tests = []
    attempts = 0
    while len(tests) < int(cfg["search"]["heldout_size"]):
        attempts += 1
        if attempts > 20000:
            raise RuntimeError("Could not reserve distinct admissible held-out programs")
        index = len(tests)
        family = families[index % len(families)]
        stratum = (index // len(families)) % 4
        program = _heldout_program(family, cfg, rng, stratum)
        if family == "fourier":
            for segment in program["segments"]:
                # Phase is part of the actual command, including in validation.
                lower = float(rng.uniform(0., .25))
                segment["phase"] = [lower, float(rng.uniform(max(.65, lower+.1), 1.))]
        if not admissible_program(program, cfg):
            continue
        keys = {physical_program_key(program), observation_key(program, cfg)}
        if keys.intersection(seen):
            continue
        seen.update(keys)
        tests.append({"protocol": program, "heldout_waveform_family": family,
                      "heldout_stratum": stratum,
                      "heldout_regime": cfg["validation_design"]["physical_regimes"][stratum],
                      "replicate_index": index // (4*len(families))})
    return {"schema_version": "active-hypotheses-design-3", "seed": int(seed),
            "initial": initial, "heldout": tests,
            "initial_physical_role": "Shared exact hold-shaped initial observations once per seed",
            "heldout_reserved_before_learning": True,
            "freeze_all_campaigns_before_test": True,
            "science_signature": _science_signature(cfg)}


def _get_designs(cfg, run_dir):
    designs = {}
    for seed in cfg["seeds"]:
        path = Path(run_dir) / "seed_designs" / f"seed{int(seed)}.json"
        if path.exists():
            design = json.loads(path.read_text())
            if (design.get("science_signature") != _science_signature(cfg)
                    or len(design["initial"]) != int(cfg["search"]["initial_size"])
                    or len(design["heldout"]) != int(cfg["search"]["heldout_size"])):
                raise ValueError("Reserved design differs from the unchanged scientific configuration")
        else:
            design = make_shared_design(cfg, seed)
            save_json(path, design)
        designs[int(seed)] = design
    return designs


def _prepare_journal(cfg, run_dir, source_dir=None, resume=False, notebook_code=None):
    cfg = validate_config(copy.deepcopy(cfg))
    run_dir = Path(run_dir)
    cfg["run_id"] = run_dir.name
    if notebook_code is not None:
        if not isinstance(notebook_code, str) or not notebook_code.strip():
            raise ValueError("The executed notebook code is required for a reproducible checkpoint")
        source_texts = {"ah_notebook.py": notebook_code}
    else:
        source_dir = Path(source_dir) if source_dir is not None else Path(__file__).resolve().parent
        source_texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(source_dir.glob("ah_*.py"))}
    if not source_texts:
        raise ValueError("No executed source is available for this run")
    exists = (run_dir / "manifest.json").exists()
    if not resume and (run_dir / "evaluations.jsonl").exists():
        raise ValueError("This run already has observations; resume explicitly or choose a new run ID")
    if resume and not exists:
        raise ValueError("Resume directory has no durable run manifest")
    prior_status = None
    if exists:
        verify_integrity(run_dir, allow_local_progress=True)
        verify_resume_compatibility(run_dir, cfg, source_dir, environment_info(), notebook_code=notebook_code)
        prior_status = json.loads((run_dir / "manifest.json").read_text()).get("status")
        verify_journal_traces(run_dir, read_jsonl(run_dir / "evaluations.jsonl"))
        verify_parameter_sidecars(run_dir, read_jsonl(run_dir / "evaluations.jsonl"), read_jsonl(run_dir / "posterior_history.jsonl"), cfg)
    journal = RunJournal(run_dir, cfg, resume=exists)
    source_hashes = {name: hashlib.sha256(text.encode("utf-8")).hexdigest()
                     for name, text in source_texts.items()}
    for name, text in source_texts.items():
        (run_dir / "source_code" / name).write_text(text, encoding="utf-8")
    save_json(run_dir / "source_hashes.json", source_hashes)
    save_json(run_dir / "budget.json", budget_summary(cfg))
    if parameters_enabled(cfg):
        save_json(run_dir / "functional_parameter_grid.json", parameter_grid_manifest(cfg))
    journal.checkpoint("prepared" if prior_status != "completed" else "completed",
                       schema_version="active-hypotheses-7.0", science_signature=_science_signature(cfg))
    designs = _get_designs(cfg, run_dir)
    write_integrity_manifest(run_dir)
    return cfg, journal, designs, prior_status


def prepare_run(cfg, run_dir, source_dir=None, resume=False, notebook_code=None):
    """Source/environment checks and verified Git write BEFORE physical validation."""
    cfg, journal, designs, prior_status = _prepare_journal(cfg, run_dir, source_dir, resume, notebook_code=notebook_code)
    receipt = preflight_publish(journal.run_dir, cfg)
    save_json(journal.run_dir / "publication_receipt.json", receipt)
    save_json(journal.run_dir / "preflight_receipt.json", receipt)
    print("GitHub preflight:", receipt.get("status"), flush=True)
    return {"run_dir": str(journal.run_dir), "manifest": journal.manifest,
            "budget": budget_summary(cfg), "publication": receipt,
            "previous_status": prior_status}


def _training_signature(records):
    values = [{k: row.get(k) for k in ("candidate_id", "physical_observation_id", "action_key", "status",
               "eligible_damage", "features", "outcome_y", "parameter_feature_sha256", "functional_parameter_grid_id")} for row in records]
    return hashlib.sha256(json.dumps(json_safe(values), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _strip_to_physics(prior):
    keys = prior.get("_physical_fields")
    if not keys:
        raise ValueError("Shared observation has no physical provenance fields")
    record = {key: copy.deepcopy(prior[key]) for key in keys if key in prior}
    for key in ("trace_path", "trace_sha256", "parameter_feature_path", "parameter_feature_sha256", "functional_parameter_grid_id", "parameter_feature_shape", "parameter_feature_source"):
        if key in prior:
            record[key] = prior[key]
    record["_physical_fields"] = list(keys)
    return record


def _add_prediction(record, bank, cfg, stage, run_dir=None):
    if not record.get("eligible_damage"):
        record.update(outcome_y=None, used_for_learning=False)
        return
    record["outcome_y"] = float(transform_damage([record["gross_observation_mAh"]], cfg)[0])
    if bank is None:
        return
    F = (load_parameter_features(record, run_dir, cfg)[None, :, :] if parameters_enabled(cfg)
         else np.asarray(record["features"], float).reshape(1, 4))
    mean, sd = bank.predict(F)
    logs = bank.log_predictive(F, [record["outcome_y"]])[0]
    record["hypothesis_predictions_before"] = {
        "conditioning": "Measured electrical features; full parameter posterior fixed before this damage outcome",
        "mean": mean[0].tolist(), "std": sd[0].tolist(), "weights": bank.weights.tolist()}
    record["pre_update_log_predictive"] = logs.tolist()
    if stage == "heldout":
        record["holdout_log_predictive"] = logs.tolist()
    else:
        old = np.asarray(bank.log_weights, float)
        new = stable_log_normalize(old + logs)
        raw = float(np.sum(np.exp(new)*(new-old)))
        record["raw_realized_information_nats"] = raw
        record["realized_information_nats"] = max(0., raw)
        record["realized_target_information_nats"] = max(0., raw)


def execute_study(cfg, run_dir, source_dir=None, resume=False, notebook_code=None):
    """Run epsilon-mixture campaigns; freeze models before any reserved outcome.

    Shared initial/test observations are reused exactly once per campaign view.
    Adaptive physical attempts are independent calls, including failed attempts.
    A durable pending selection is always replayed after interruption. Campaigns
    advance round-robin; the single elapsed-time guard reserves finalization.
    """
    cfg, journal, designs, prior_status = _prepare_journal(cfg, run_dir, source_dir, resume, notebook_code=notebook_code)
    run_dir = journal.run_dir
    started = time.perf_counter()
    previous_wall = float(journal.manifest.get("wall_seconds", 0.))
    calibration_calls = int(journal.manifest.get("calibration_calls", 0))
    # prepare_run is also useful as a notebook pre-validation cell. Execution's
    # preflight re-verifies that the current coherent checkpoint can be written.
    preflight = preflight_publish(run_dir, cfg)
    save_json(run_dir / "publication_receipt.json", preflight)
    print("GitHub preflight:", preflight.get("status"), flush=True)
    plans_path = run_dir / "planned_experiments.jsonl"
    planned = {r["candidate_id"]: r for r in read_jsonl(plans_path)}
    attempt_path = run_dir / "physical_attempts.jsonl"
    attempt_events = read_jsonl(attempt_path)
    physical_attempts = sum(r.get("event") == "started" for r in attempt_events)
    last_publication_attempt_at = physical_attempts
    last_verified_publication_at = physical_attempts if preflight.get("status") == "published" else None
    last_publication_clock = time.perf_counter()
    runtime = cfg["runtime"]
    exploration_deadline = float(runtime["budget_seconds"])-float(runtime["finalization_reserve_seconds"])
    completion_reason = journal.manifest.get("completion_reason", "generation_target")

    def elapsed():
        return previous_wall + time.perf_counter()-started

    def completed_rounds(campaign):
        return max((int(row["round"]) for row in journal.records
                    if row["campaign"] == campaign and row["stage"] == "active"), default=0)
    shared = {}
    campaign_keys = {}
    for record in journal.records:
        campaign_keys.setdefault(record["campaign"], set()).update(
            [record["physical_program_key"], record["observation_key"]])
        if record.get("shared_role"):
            shared.setdefault(record["physical_observation_id"], record)

    def checkpoint_local(status="running", **fields):
        completed_physical = sum(bool(r.get("actual_simulation")) for r in journal.records)
        fields.setdefault("wall_seconds", elapsed())
        journal.checkpoint(status, physical_attempts_total=physical_attempts,
                           physical_outcomes_durable=completed_physical,
                           attempts_without_durable_outcome=max(0, physical_attempts-completed_physical),
                           **fields)

    def publish_checkpoint(stage, force=False):
        nonlocal last_publication_attempt_at, last_verified_publication_at, last_publication_clock
        interval = float(cfg["github"]["checkpoint_seconds"])
        if not force and time.perf_counter()-last_publication_clock < interval:
            return None
        checkpoint_local(journal.manifest.get("status", "running"))
        write_progress(journal, cfg)
        last_publication_attempt_at = physical_attempts
        if cfg["github"]["mode"] == "off":
            write_integrity_manifest(run_dir)
            receipt = {"status": "disabled", "stage": stage}
        else:
            transport = copy.deepcopy(cfg)
            transport["github"].update(mode="auto", required=False)
            receipt = publish_results(run_dir, transport, stage=stage)
        receipt.update(physical_attempts_at_snapshot=physical_attempts,
                       logical_observations_at_snapshot=len(journal.records))
        save_json(run_dir / "publication_receipt.json", receipt)
        last_publication_clock = time.perf_counter()
        if receipt.get("status") == "published":
            last_verified_publication_at = physical_attempts
            save_json(run_dir / "latest_verified_publication.json", receipt)
        journal.manifest.update(last_publication_attempt_physical_count=last_publication_attempt_at,
                                last_verified_publication_physical_count=last_verified_publication_at)
        if cfg["github"]["mode"] != "off" and receipt.get("status") != "published":
            raise PublicationPausedError(
                "GitHub checkpoint could not be verified after retries. Local results are saved; "
                "resume this run after publication is available. " + str(receipt.get("error", receipt.get("reason", ""))))
        return receipt

    def observe(program, cid, campaign, family, policy, seed, stage, round_index,
                bank=None, selection=None, response_forecast=None, physical_id=None,
                shared_role=None, heldout_metadata=None):
        pcfg = policy_config(cfg, policy)
        if cid in journal.by_id:
            saved = journal.by_id[cid]
            if saved.get("action_key") != action_key(program, pcfg):
                raise ValueError("Existing observation differs from its declared prospective action")
            return saved
        key = physical_program_key(program)
        prefix = observation_key(program, pcfg)
        identities = {key, prefix}
        if identities.intersection(campaign_keys.setdefault(campaign, set())):
            raise ValueError("A deterministic physical program or observed prefix cannot add duplicate evidence")
        physical_id = physical_id or cid
        if cid in planned:
            if planned[cid].get("action_key") != action_key(program, pcfg):
                raise ValueError("Pending action differs from its durable prospective plan")
        else:
            plan = {"candidate_id": cid, "physical_observation_id": physical_id,
                    "campaign": campaign, "campaign_grammar": family, "seed": int(seed),
                    "policy": policy, "stage": stage, "round": int(round_index),
                    "protocol": program, "physical_program_key": key, "observation_key": prefix,
                    "action_key": action_key(program, pcfg), "observation_time_s": observation_time(program, pcfg),
                    "hypothesis_state_before_simulation": bank.snapshot() if bank is not None else None,
                    "selection": selection, "response_forecast": response_forecast,
                    "role": "durably written before physical evaluation or shared-result access"}
            append_json(plans_path, plan)
            planned[cid] = json_safe(plan)
        trace = {}
        if shared_role and physical_id in shared:
            prior = shared[physical_id]
            if prior["physical_program_key"] != key or prior["observation_key"] != prefix:
                raise ValueError("Shared physical cache identity differs from its exact program/readout")
            record = _strip_to_physics(prior)
            record.update(cache_hit=True, cached_from=prior["candidate_id"], actual_simulation=False, wall_s=0.)
        else:
            nonlocal physical_attempts
            physical_attempts += 1
            append_json(attempt_path, {"event": "started", "attempt_index": physical_attempts,
                "candidate_id": cid, "physical_observation_id": physical_id, "campaign": campaign,
                "stage": stage, "round": int(round_index), "action_key": action_key(program, pcfg)})
            record, trace = evaluate_protocol(program, context, physical_id)
            record["_physical_fields"] = sorted(record)
            record.update(cache_hit=False, actual_simulation=True)
            append_json(attempt_path, {"event": "returned", "attempt_index": physical_attempts,
                "candidate_id": cid, "physical_observation_id": physical_id, "status": record.get("status")})
        record.update(candidate_id=cid, physical_observation_id=physical_id,
                      shared_role=shared_role, campaign=campaign, campaign_grammar=family,
                      seed=int(seed), policy=policy, stage=stage, round=int(round_index),
                      grammar=program["grammar"], source_waveform_grammar=program["grammar"],
                      protocol=copy.deepcopy(program), physical_program_key=key, observation_key=prefix,
                      action_key=action_key(program, pcfg), observation_time_s=observation_time(program, pcfg),
                      design_epsilon=float(pcfg["search"]["design_epsilon"]),
                      used_for_learning=bool(record.get("eligible_damage") and stage != "heldout"))
        if selection:
            # All acquisition components are retained without overwriting the
            # physical result or the current campaign identity.
            record["selection"] = copy.deepcopy(selection)
            for field, value in selection.items():
                if field not in record or field == "design_epsilon":
                    record[field] = copy.deepcopy(value)
            for legacy, before in (("scientific_weights", "scientific_weights_before"),
                                   ("design_weights", "design_weights_before")):
                if before in selection:
                    record[legacy] = copy.deepcopy(selection[before])
        else:
            record["selection_reason"] = "shared_reserved_test" if stage == "heldout" else "shared_initial_program"
        if response_forecast is not None:
            record["response_prediction_before"] = copy.deepcopy(response_forecast["features"])
            if "parameter_features" in response_forecast:
                record["parameter_response_prediction_before"] = copy.deepcopy(response_forecast["parameter_features"])
            record["predicted_validity"] = float(response_forecast["validity"])
            record["forecast_frozen_before_shared_test"] = True
        if heldout_metadata:
            record.update({k: v for k, v in heldout_metadata.items() if k != "protocol"})
            record["heldout_in_training_family"] = program["grammar"] == family
        persist_parameter_features(record, trace, run_dir, pcfg)
        _add_prediction(record, bank, pcfg, stage, run_dir)
        journal.save_observation(record, trace)
        saved = journal.by_id[cid]
        campaign_keys[campaign].update(identities)
        if shared_role:
            shared.setdefault(physical_id, saved)
        checkpoint_local()
        if record.get("actual_simulation") or stage == "active":
            print(f"{cid}: {record.get('status')} | eligible={record.get('eligible_damage')} | readout={record.get('observation_time_s')}s | gross_mAh={record.get('gross_observation_mAh')} | physical_calls={physical_attempts}", flush=True)
        if stage != "active":
            publish_checkpoint("checkpoint")
        return saved

    def freeze_forecasts(campaign, family, policy, seed, tests):
        pcfg = policy_config(cfg, policy)
        training = _learning_records(journal, campaign)
        signature = _training_signature(training)
        path = run_dir / "frozen_forecasts" / (campaign + ".json")
        bank = _fit_bank(journal, campaign, pcfg)
        if path.exists():
            frozen = json.loads(path.read_text())
            if frozen.get("training_signature") != signature:
                raise ValueError("Frozen test forecasts differ from the campaign's final training set")
            return bank, frozen
        if any(r.get("seed") == int(seed) and r.get("stage") == "heldout" for r in journal.records):
            raise ValueError("Refusing to generate a final forecast after any shared test outcome was exposed")
        fit_seed = int(seed)+1009*(int(cfg["search"]["rounds"])+1)+100003*GRAMMARS.index(family)
        dkl, design_bank = _fit_dkl_with_design(training, bank, pcfg, fit_seed, run_dir)
        save_json(run_dir / "posteriors" / (campaign + "_dkl_final.json"), dkl.diagnostics)
        programs = [entry["protocol"] for entry in tests]
        draws = dkl.sample_features(programs, 256, np.random.default_rng(int(seed)+710003))
        parameter_draws = (dkl.sample_parameter_features(programs, 256, np.random.default_rng(int(seed)+710003))
                           if parameters_enabled(pcfg) else None)
        valid = dkl.valid_probability(programs)
        forecasts = []
        for index, values in enumerate(draws):
            forecasts.append({"features": {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                "q05": np.quantile(values, .05, axis=0).tolist(), "q95": np.quantile(values, .95, axis=0).tolist(),
                "conditioning": "Final campaign response model frozen before every shared held-out outcome; conditional on valid completion",
                "samples": 256}, "validity": float(valid[index])})
            if parameter_draws is not None:
                values_p = parameter_draws[index]
                forecasts[-1]["parameter_features"] = {
                    "design_indices": dkl.parameter_design_indices.tolist(),
                    "parameter_grid_id": dkl.parameter_grid_id,
                    "mean": values_p.mean(0).tolist(), "std": values_p.std(0).tolist(),
                    "q05": np.quantile(values_p, .05, axis=0).tolist(),
                    "q95": np.quantile(values_p, .95, axis=0).tolist(),
                    "samples": 256,
                    "exact_gate_mask": bool(all(segment["mode"] == "I" for segment in programs[index]["segments"])),
                    "conditioning": "Posterior parameter nodes and DKL frozen before every shared reserved outcome"}
        frozen = {"campaign": campaign, "campaign_grammar": family, "policy": policy, "seed": int(seed),
                  "adaptive_generations_completed": completed_rounds(campaign),
                  "created_utc": datetime.now(timezone.utc).isoformat(), "training_signature": signature,
                  "training_candidate_ids": [r["candidate_id"] for r in training],
                  "hypothesis_state": bank.snapshot(), "response_diagnostics": dkl.diagnostics,
                  "test_action_keys": [action_key(p, pcfg) for p in programs], "forecasts": forecasts,
                  "heldout_outcomes_seen": 0}
        save_json(path, frozen)
        return bank, frozen

    try:
        if prior_status == "completed" and (run_dir / "summary.json").exists():
            summary = json.loads((run_dir / "summary.json").read_text())
            checkpoint_local("completed")
        else:
            context = build_physics(cfg)
            calibration_calls += int(context.calibration.get("simulator_calls", 2))
            checkpoint_local("running", calibration_calls=calibration_calls)
            save_json(run_dir / "calibration.json", context.calibration)
            save_json(run_dir / "mechanisms.json", context.mechanisms)
            print("Physics: fixed scheduled probes, exact algebra; epsilon-mixture only. "
                  "All forecasts are frozen before reserved test outcomes.", flush=True)
            campaigns = [(int(seed), family, f"{family}_seed{int(seed)}_epsilon_mixture")
                         for seed in cfg["seeds"] for family in cfg["grammars"]]
            reserved = {int(seed): {key for entry in designs[int(seed)]["heldout"] for key in
                        (physical_program_key(entry["protocol"]), observation_key(entry["protocol"], cfg))}
                        for seed in cfg["seeds"]}
            pcfg = policy_config(cfg, "epsilon_mixture")

            # Initial programs are executed once per seed and reused by exact identity.
            # Every campaign has a fitted initial posterior before adaptive discovery.
            for seed, family, campaign in campaigns:
                journal.save_posterior(_snapshot(_new_bank(pcfg), campaign, -1))
                for index, anchor in enumerate(designs[seed]["initial"]):
                    program = _convert_shared_anchor(anchor, family, pcfg)
                    observe(program, f"{campaign}_initial{index:03d}", campaign, family,
                            "epsilon_mixture", seed, "initial", 0,
                            physical_id=f"shared_seed{seed}_initial{index:03d}", shared_role="initial")
                bank = _fit_bank(journal, campaign, pcfg, max_round=0)
                journal.save_posterior(_snapshot(bank, campaign, 0))
            checkpoint_local("running", phase="discovery")
            publish_checkpoint("initialized", force=True)

            # A durable phase boundary prevents resumed runs learning after tests.
            boundary = run_dir / "adaptive_complete.json"
            if boundary.exists():
                completion_reason = json.loads(boundary.read_text())["completion_reason"]
            else:
                stop = False
                for round_index in range(1, int(cfg["search"]["rounds"])+1):
                    for seed, family, campaign in campaigns:
                        cid = f"{campaign}_round{round_index:03d}"
                        dkl_path = run_dir / "posteriors" / f"{campaign}_dkl_round{round_index:03d}.json"
                        if cid in journal.by_id:
                            if not any(h["campaign"] == campaign and int(h["round"]) == round_index
                                       for h in journal.history):
                                historical = _fit_bank(journal, campaign, pcfg, max_round=round_index)
                                snap = _snapshot(historical, campaign, round_index)
                                snap["reconstructed_from_saved_observations"] = True
                                if dkl_path.exists():
                                    snap["dkl_diagnostics"] = json.loads(dkl_path.read_text())
                                journal.save_posterior(snap)
                            continue
                        # A previously declared action is replayed even at the time limit.
                        if cid not in planned and elapsed() >= exploration_deadline:
                            completion_reason, stop = "time_budget", True
                            break
                        round_started = time.perf_counter()
                        training = _learning_records(journal, campaign)
                        bank = _fit_bank(journal, campaign, pcfg)
                        blocked = campaign_keys[campaign] | reserved[seed]
                        dkl = None
                        fitted = searched = round_started
                        if cid in planned:
                            program, selection = _replay_pending_action(
                                planned[cid], cid, campaign, round_index, bank, pcfg, blocked)
                        else:
                            fit_seed = seed+1009*round_index+100003*GRAMMARS.index(family)
                            dkl, design_bank = _fit_dkl_with_design(training, bank, pcfg, fit_seed, run_dir)
                            fitted = time.perf_counter()
                            save_json(dkl_path, dkl.diagnostics)
                            chosen, rows = propose_informative(
                                [r["protocol"] for r in training], blocked, dkl, design_bank,
                                family, pcfg, seed, round_index,
                                on_generation=lambda progress: publish_checkpoint("checkpoint"))
                            searched = time.perf_counter()
                            if len(chosen) != 1:
                                raise RuntimeError("Sequential discovery requires exactly one chosen experiment")
                            for proposal_index, row in enumerate(rows):
                                row["proposal_local_id"] = row["candidate_id"]
                                row.update(candidate_id=f"{campaign}_r{round_index:03d}_p{proposal_index:05d}",
                                           campaign=campaign, campaign_grammar=family, round=round_index,
                                           policy="epsilon_mixture", seed=seed)
                            previous = {(r.get("campaign"), r.get("round"), r.get("action_key"))
                                        for r in journal.proposals}
                            journal.save_proposals([r for r in rows
                                if (campaign, round_index, r.get("action_key")) not in previous])
                            selection = next(row for row in rows if row.get("selected"))
                            program = chosen[0]
                        print(f"{campaign} round {round_index}/{cfg['search']['rounds']}: "
                              f"acquisition={selection.get('acquisition',0):.6e} | "
                              f"hypothesis={selection.get('expected_design_information_nats',0):.4e}, "
                              f"parameter={selection.get('expected_parameter_information_nats',0):.4e} nats | "
                              f"elapsed={elapsed()/60:.1f} min", flush=True)
                        observe(program, cid, campaign, family, "epsilon_mixture", seed,
                                "active", round_index, bank, selection)
                        observed = time.perf_counter()
                        bank = _fit_bank(journal, campaign, pcfg)
                        snap = _snapshot(bank, campaign, round_index, dkl)
                        if dkl is None:
                            snap["replayed_saved_prospective_plan"] = True
                            if dkl_path.exists():
                                snap["dkl_diagnostics"] = json.loads(dkl_path.read_text())
                        journal.save_posterior(snap)
                        append_json(run_dir / "timing.jsonl", {
                            "campaign": campaign, "round": round_index, "grammar": family,
                            "fit_and_preprocess_s": fitted-round_started,
                            "candidate_search_s": searched-fitted,
                            "observation_and_journal_s": observed-searched,
                            "posterior_update_s": time.perf_counter()-observed,
                            "round_wall_s": time.perf_counter()-round_started,
                            "elapsed_study_s": elapsed(), "replayed_plan": dkl is None})
                        checkpoint_local("running", current_campaign=campaign, current_round=round_index)
                        publish_checkpoint("checkpoint")
                    if stop:
                        break
                save_json(boundary, {"completion_reason": completion_reason,
                    "elapsed_seconds": elapsed(),
                    "campaign_rounds": {c: completed_rounds(c) for _, _, c in campaigns},
                    "created_utc": datetime.now(timezone.utc).isoformat()})

            checkpoint_local("running", phase="validation", completion_reason=completion_reason,
                             campaign_rounds={c: completed_rounds(c) for _, _, c in campaigns})
            frozen_banks, frozen_values = {}, {}
            for seed, family, campaign in campaigns:
                frozen_banks[campaign], frozen_values[campaign] = freeze_forecasts(
                    campaign, family, "epsilon_mixture", seed, designs[seed]["heldout"])
            # All family/seed models precede every reserved test outcome.
            for seed in map(int, cfg["seeds"]):
                names = [c for s, _, c in campaigns if s == seed]
                hashes = {c: hashlib.sha256((run_dir / "frozen_forecasts" / (c+".json")).read_bytes()).hexdigest()
                          for c in names}
                barrier_path = run_dir / "frozen_forecasts" / f"seed{seed}_complete.json"
                if barrier_path.exists():
                    if json.loads(barrier_path.read_text()).get("forecast_sha256") != hashes:
                        raise ValueError("Frozen-forecast barrier checksum differs")
                else:
                    if any(r.get("seed") == seed and r.get("stage") == "heldout" for r in journal.records):
                        raise ValueError("Shared held-out outcomes exist without the prior freeze barrier")
                    save_json(barrier_path, {"seed": seed, "campaigns": names, "forecast_sha256": hashes,
                        "heldout_outcomes_seen": 0, "created_utc": datetime.now(timezone.utc).isoformat()})
            publish_checkpoint("models_frozen_before_test", force=True)
            for seed in map(int, cfg["seeds"]):
                for index, test in enumerate(designs[seed]["heldout"]):
                    for s, family, campaign in campaigns:
                        if s != seed:
                            continue
                        observe(test["protocol"], f"{campaign}_heldout{index:03d}", campaign,
                                family, "epsilon_mixture", seed, "heldout", completed_rounds(campaign)+1,
                                bank=frozen_banks[campaign],
                                response_forecast=frozen_values[campaign]["forecasts"][index],
                                physical_id=f"shared_seed{seed}_heldout{index:03d}", shared_role="heldout",
                                heldout_metadata=test)
                checkpoint_local("running", last_completed_seed=seed)
                publish_checkpoint("seed_completed", force=True)
            summary = report_run(journal, cfg)
            summary.update(completion_reason=completion_reason,
                           campaign_rounds={c: completed_rounds(c) for _, _, c in campaigns})
            save_json(run_dir / "summary.json", summary)
            checkpoint_local("completed", phase="completed", calibration_calls=calibration_calls,
                completion_reason=completion_reason,
                campaign_rounds={c: completed_rounds(c) for _, _, c in campaigns},
                scientific_conclusion="Relative support is evaluated with independent reserved tests and parameter-grid diagnostics")
        publication = publish_checkpoint("completed", force=True)
    except BaseException as exc:
        status = ("interrupted" if isinstance(exc, KeyboardInterrupt) else
                  "publication_paused" if isinstance(exc, PublicationPausedError) else "failed")
        save_json(run_dir / "failure.json", {"type": type(exc).__name__, "message": str(exc), "status": status})
        checkpoint_local(status, calibration_calls=calibration_calls)
        if not isinstance(exc, PublicationPausedError):
            try:
                publish_checkpoint(status, force=True)
            except Exception:
                pass
        write_integrity_manifest(run_dir)
        make_results_zip(run_dir)
        raise
    archive_path = make_results_zip(run_dir)
    print("Completed:", completion_reason, "| physical attempts:", physical_attempts,
          "| study time:", round(elapsed()/60., 1), "minutes", flush=True)
    return {"run_dir": str(run_dir), "summary": summary, "records": journal.records,
            "history": journal.history, "manifest": journal.manifest,
            "publication": publication, "archive": str(archive_path)}

