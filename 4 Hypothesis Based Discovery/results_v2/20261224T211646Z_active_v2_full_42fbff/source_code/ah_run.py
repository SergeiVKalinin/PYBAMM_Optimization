"""Fresh or locally resumed active GA + DKL waveform-identification campaigns."""
from __future__ import annotations
import copy
import hashlib
import json
import shutil
import time
import itertools
from pathlib import Path
import numpy as np

from ah_grammar import (GRAMMARS, admissible_program, constant_segment,
                        normalize_program, physical_program_key, sample_protocol)
from ah_physics import build_physics, evaluate_protocol
from ah_hypotheses import HypothesisBank, HYPOTHESIS_NAMES, default_inference_config, transform_damage
from ah_search import fit_response_dkl, propose_informative, propose_random
from ah_actions import action_key, observation_key, observation_time, with_readout
from ah_features import extract_hypothesis_features
from ah_reporting import RunJournal, save_json, append_json, read_jsonl, json_safe, report_run, make_results_zip
from ah_github import preflight_publish, publish_results


def make_config(profile="LIGHT", run_id=None):
    profile = str(profile).upper()
    if profile not in {"LIGHT", "FULL"}:
        raise ValueError("RUN_PROFILE must be LIGHT or FULL")
    full = profile == "FULL"
    inference = default_inference_config()
    inference.update(damage_scale_mAh=1., feature_scales=[1., 1., .1, .1])
    return {
        "schema_version": "active-hypotheses-2.0", "notebook_version": "2.0.1",
        "profile": profile, "run_id": run_id, "grammars": ["hold"], "seeds": [42],
        "policies": ["information"],
        "method": "GA+DKL expected hypothesis information",
        "source_baseline": "SergeiVKalinin/PYBAMM_Optimization@34d2235158ffc249ff7856e877fd95625b64b4b2",
        "physics": {"model": "DFN", "parameter_set": "OKane2022", "initial_soc": .2,
            "target_soc": .8, "temperature_K": 298.15, "mesh_points": 20 if full else 10,
            "period_s": 2.0 if full else 5.0, "rtol": 1e-6, "atol": 1e-8,
            "upper_voltage_cutoff_V": 4.21, "lower_voltage_cutoff_V": 2.5,
            "diagnostic_current_A": 30., "diagnostic_voltage_V": [3.4, 4.2]},
        "experiment": {"probe_duration_s": 600., "current_ref_A": 5., "time_ref_s": 600.,
            "threshold": 1., "observation_rest_s": 0., "enforce_response_limits": True,
            "readout_times_s": [150., 300., 450., 600.], "charge_gate_Ah": 1.5,
            "memory_tau_s": 240., "primary_outcome": "gross_observation_mAh"},
        "validation_design": {"heldout_distribution": "prespecified_stratified",
            "scope": "continuous draws in current-only, mixed-control, pulse/rest and charge-gated regimes; reserved before learning; not uniform over the entire grammar"},
        "grammar": {"max_segments": 8, "min_duration_s": 30., "max_duration_s": 600.,
            "max_horizon_s": 600., "current_bounds_A": [-15., 0.], "voltage_bounds_V": [3.4, 4.2],
            "allowed_modes": ["I", "V"], "lagrange_degree": 3, "fourier_harmonics": 2,
            "fourier_amplitude_fraction": .12, "parameter_mutation_fraction": .10,
            "operator_regime": "structural"},
        "search": {"initial_size": 32 if full else 12, "rounds": 80 if full else 4,
            "heldout_size": 16 if full else 4, "batch_size": 1,
            "population_size": 128 if full else 48, "ga_generations": 5 if full else 3,
            "dkl_steps": 80 if full else 40, "dkl_hidden": 32, "dkl_latent": 4,
            "dkl_lr": .015, "response_draws": 8 if full else 4,
            "info_samples": 96 if full else 48, "focus": "global",
            "dkl_min_train": 4, "immigrant_fraction": .15,
            "encoder_samples": 128,
            "crossover_probability": .35, "tournament_size": 3},
        "inference": inference,
        "adequacy": {"minimum_eligible_heldout": 8, "minimum_90pct_coverage": .75,
            "maximum_log_rmse": .5, "minimum_model_probability": .95,
            "minimum_transformed_response_range": .01},
        "github": {"mode": "auto", "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "4 Hypothesis Based Discovery/results_v2",
            "checkpoint_every": 10 if full else 4, "max_blob_mib": 40, "max_commit_retries": 4},
    }


def validate_config(cfg):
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
    if cfg["search"]["focus"] not in {"global", *HYPOTHESIS_NAMES}:
        raise ValueError("Unknown hypothesis-testing focus")
    if not cfg.get("policies") or not set(cfg["policies"]).issubset({"information", "random"}):
        raise ValueError("Choose information and optionally random selection policies")
    if len(set(cfg["policies"])) != len(cfg["policies"]):
        raise ValueError("Duplicate policies are not independent campaigns")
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
        raise ValueError("V2 uses planned in-probe readouts; use explicit rest segments, not an appended observation rest")
    g["max_duration_s"] = e["probe_duration_s"]
    g["max_horizon_s"] = e["probe_duration_s"]
    if g["max_segments"] * g["min_duration_s"] > e["probe_duration_s"]:
        raise ValueError("Maximum segments times minimum duration exceeds the probe horizon")
    if not set(g["allowed_modes"]).issubset({"I", "V"}) or not g["allowed_modes"]:
        raise ValueError("Allowed modes must contain I, V, or both")
    return cfg


def budget_summary(cfg):
    s = cfg["search"]
    campaigns = len(cfg["grammars"]) * len(cfg["seeds"]) * len(cfg["policies"])
    per = int(s["initial_size"]) + int(s["rounds"]) + int(s["heldout_size"])
    return {"campaigns": campaigns, "initial_per_campaign": s["initial_size"],
            "adaptive_per_campaign": s["rounds"], "heldout_per_campaign": s["heldout_size"],
            "candidate_calls_upper_bound": campaigns * per, "calibration_calls": 2,
            "note": "Deterministic program cache may reduce physical calls. Held-out outcomes never update models. Search seeds are not cell-population replicates."}


def _science_signature(cfg):
    values = {k: v for k, v in cfg.items() if k not in {"github", "run_id"}}
    return hashlib.sha256(json.dumps(json_safe(values), sort_keys=True).encode()).hexdigest()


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
    F = np.asarray([r["features"] for r in good], dtype=float).reshape(-1, 4)
    y = np.asarray([r["outcome_y"] for r in good], dtype=float)
    return HypothesisBank(cfg).fit(F, y)


def _snapshot(bank, campaign, round_index, dkl=None):
    value = bank.snapshot()
    value.update(campaign=campaign, round=int(round_index), n_learning=int(bank.n_observations),
                 weights=bank.weights.tolist(), log_evidence=bank.log_evidence.tolist(),
                 entropy_nats=float(-np.sum(bank.weights*np.log(np.maximum(bank.weights, 1e-300)))))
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


def execute_study(cfg, run_dir, source_dir=None, resume=False):
    cfg = validate_config(copy.deepcopy(cfg))
    run_dir = Path(run_dir)
    signature = _science_signature(cfg)
    if resume:
        if not (run_dir / "config.json").exists():
            raise ValueError("RESUME_RUN_DIR has no saved configuration")
        previous = json.loads((run_dir / "config.json").read_text())
        if _science_signature(previous) != signature:
            raise ValueError("Resume requires identical scientific settings. Use a new run for modified settings.")
    source_hashes = {}
    files = []
    if source_dir is not None:
        files = sorted(Path(source_dir).glob("ah_*.py"))
        source_hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        if resume and (run_dir / "source_hashes.json").exists():
            old_hashes = json.loads((run_dir / "source_hashes.json").read_text())
            if old_hashes != source_hashes:
                raise ValueError("Resume source code differs from saved code; preserve the run and use a new ID")
    # Scientific/source compatibility is established before a resume can
    # modify any journal, configuration, environment or manifest file.
    journal = RunJournal(run_dir, cfg, resume=resume)
    save_json(run_dir / "budget.json", budget_summary(cfg))
    if source_dir is not None:
        for f in files:
            shutil.copyfile(f, run_dir / "source_code" / f.name)
        save_json(run_dir / "source_hashes.json", source_hashes)
    started = time.perf_counter()
    previous_wall = float(journal.manifest.get("wall_seconds", 0.))
    previous_calibration_calls = int(journal.manifest.get("calibration_calls", 0))
    # A REQUIRED preflight fails before any expensive simulation.
    preflight = preflight_publish(run_dir, cfg)
    save_json(run_dir / "publication_receipt.json", preflight)
    print("GitHub preflight:", preflight.get("status"), flush=True)
    cache = {r["physical_program_key"]: r for r in journal.records}
    plans_path = run_dir / "planned_experiments.jsonl"
    planned = {r["candidate_id"]: r for r in read_jsonl(plans_path)}
    published_at = len(journal.records)

    def publish_checkpoint(stage, force=False):
        nonlocal published_at
        every = int(cfg["github"].get("checkpoint_every", 0))
        if not force and (every <= 0 or len(journal.records)-published_at < every):
            return None
        # Mid-run transport errors preserve completed science and can be retried.
        transport_cfg = copy.deepcopy(cfg)
        transport_cfg["github"]["mode"] = "off" if cfg["github"]["mode"] == "off" else "auto"
        transport_cfg["github"]["required"] = False
        receipt = publish_results(run_dir, transport_cfg, stage=stage)
        save_json(run_dir / "publication_receipt.json", receipt)
        if receipt.get("status") in {"published", "disabled", "not_configured"}:
            published_at = len(journal.records)
        return receipt

    def observe(program, cid, campaign, stage, round_index, bank=None, selection=None, response_forecast=None):
        if cid in journal.by_id:
            return journal.by_id[cid]
        key = physical_program_key(program)
        prefix = observation_key(program, cfg)
        if any(r["campaign"] == campaign and (r["physical_program_key"] == key or r.get("observation_key") == prefix)
               for r in journal.records):
            raise ValueError("A deterministic waveform or identical observed prefix cannot add independent evidence")
        if cid in planned and planned[cid].get("action_key") != action_key(program, cfg):
            raise ValueError("Resumed candidate differs from its saved prospective plan; preserve the run and replay the recorded action")
        if cid not in planned:
            append_json(plans_path, {"candidate_id": cid, "campaign": campaign, "stage": stage,
                "round": int(round_index), "protocol": program, "physical_program_key": key,
                "observation_key": prefix, "action_key": action_key(program, cfg),
                "observation_time_s": observation_time(program, cfg),
                "hypothesis_state_before_simulation": bank.snapshot() if bank is not None else None,
                "selection": selection, "response_forecast": response_forecast,
                "role": "written before simulation and response access"})
            planned[cid] = {"action_key": action_key(program, cfg)}
        if key in cache:
            prior = cache[key]
            # Every campaign can analyze a reused deterministic program once.
            # No campaign may count an identical physical program twice.
            if any(r["campaign"] == campaign and r["physical_program_key"] == key for r in journal.records):
                raise ValueError("Attempt to count the same physical program twice in one campaign")
            record = copy.deepcopy(prior)
            # Physical outcomes may be reused, but acquisition/prediction
            # metadata belongs to its original campaign and observation stage.
            for field in ["outcome_y", "hypothesis_predictions_before", "response_prediction_before", "pre_update_log_predictive",
                          "holdout_log_predictive", "realized_information_nats", "realized_target_information_nats",
                          "acquisition", "expected_information_nats", "predicted_validity", "predicted_features",
                          "predicted_feature_std", "predicted_features_std", "selection_reason", "operator",
                          "parents", "exact_current_features", "acquisition_focus", "dkl_active"]:
                record.pop(field, None)
            trace = {}
            if prior.get("trace_path"):
                with np.load(run_dir / prior["trace_path"], allow_pickle=False) as z:
                    trace = {k: z[k] for k in z.files}
            if trace and float(trace["t_s"][-1]-trace["t_s"][0]) >= observation_time(program, cfg)-1e-6:
                record.update(extract_hypothesis_features(trace, cfg, observation_time(program, cfg)))
            else:
                record["eligible_damage"] = False
                record["gross_observation_mAh"] = None
            record.update(cache_hit=True, cached_from=prior["candidate_id"], actual_simulation=False, wall_s=0.)
        else:
            record, trace = evaluate_protocol(program, context, cid)
            record.update(cache_hit=False, actual_simulation=True)
        record.update(candidate_id=cid, campaign=campaign, stage=stage, round=int(round_index),
                      policy=campaign.rsplit("_", 1)[-1],
                      grammar=program["grammar"], protocol=program, physical_program_key=key,
                      observation_key=prefix, action_key=action_key(program, cfg),
                      observation_time_s=observation_time(program, cfg),
                      used_for_learning=bool(record.get("eligible_damage") and stage != "heldout"))
        if selection:
            for field in ["acquisition", "expected_information_nats", "predicted_validity", "predicted_features", "predicted_feature_std", "selection_reason", "operator", "parents", "exact_current_features", "acquisition_focus", "dkl_active"]:
                if field in selection: record[field] = selection[field]
        else:
            record["selection_reason"] = "independent_heldout" if stage == "heldout" else "diverse_initial_program"
        if response_forecast is not None:
            record["response_prediction_before"] = copy.deepcopy(response_forecast["features"])
            record["predicted_validity"] = float(response_forecast["validity"])
        if record.get("eligible_damage"):
            record["outcome_y"] = float(transform_damage([record["gross_observation_mAh"]], cfg)[0])
            if bank is not None:
                F = np.asarray(record["features"], float).reshape(1, 4)
                mean, sd = bank.predict(F)
                logs = bank.log_predictive(F, [record["outcome_y"]])[0]
                record["hypothesis_predictions_before"] = {
                    "conditioning": "Actual measured features with model parameters frozen before observing this damage outcome",
                    "mean": mean[0].tolist(), "std": sd[0].tolist(), "weights": bank.weights.tolist()}
                record["pre_update_log_predictive"] = logs.tolist()
                if stage == "heldout": record["holdout_log_predictive"] = logs.tolist()
                else:
                    from scipy.special import logsumexp
                    old_log_weights = np.asarray(bank.log_weights, dtype=float)
                    lw = old_log_weights + logs
                    new_log_weights = lw-logsumexp(lw)
                    new_weights = np.exp(new_log_weights)
                    record["realized_information_nats"] = float(np.sum(new_weights*(new_log_weights-old_log_weights)))
                    focus = cfg["search"].get("focus", "global")
                    if focus == "global":
                        record["realized_target_information_nats"] = record["realized_information_nats"]
                    else:
                        index = list(bank.names).index(focus)
                        new_rest = logsumexp(np.delete(new_log_weights, index))
                        old_rest = logsumexp(np.delete(old_log_weights, index))
                        record["realized_target_information_nats"] = float(
                            new_weights[index]*(new_log_weights[index]-old_log_weights[index])
                            + np.exp(new_rest)*(new_rest-old_rest))
        else:
            record["outcome_y"] = None
            record["used_for_learning"] = False
        journal.save_observation(record, trace)
        cache.setdefault(key, journal.by_id[cid])
        print(f"{cid}: {record.get('status')} | eligible={record.get('eligible_damage')} | readout={record.get('observation_time_s')}s | gross_mAh={record.get('gross_observation_mAh')} | wall={record.get('wall_s',0.):.1f}s", flush=True)
        publish_checkpoint("checkpoint")
        return journal.by_id[cid]

    try:
        context = build_physics(cfg)
        journal.checkpoint("running", calibration_calls=previous_calibration_calls+int(context.calibration.get("simulator_calls",2)))
        save_json(run_dir / "calibration.json", context.calibration)
        save_json(run_dir / "mechanisms.json", context.mechanisms)
        print("Physics: DFN/OKane2022, fixed scheduled probes, isothermal 25 C; target SOC is diagnostic.", flush=True)
        for family in cfg["grammars"]:
            for seed, policy in itertools.product(cfg["seeds"], cfg["policies"]):
                campaign = f"{family}_seed{int(seed)}_{policy}"
                design_path = run_dir / "campaign_designs" / f"{family}_seed{int(seed)}.json"
                design = json.loads(design_path.read_text()) if resume and design_path.exists() else None
                initial = (copy.deepcopy(design["initial"]) if design else
                           seed_programs(family, cfg, seed, cfg["search"]["initial_size"]))
                initial_keys = {key for p in initial for key in (physical_program_key(p), observation_key(p, cfg))}
                holdout = (copy.deepcopy(design["heldout"]) if design else
                           seed_programs(family, cfg, seed, cfg["search"]["heldout_size"], excluded=initial_keys, heldout=True))
                if len(initial) != int(cfg["search"]["initial_size"]) or len(holdout) != int(cfg["search"]["heldout_size"]):
                    raise ValueError("Saved campaign design does not match the configured budget")
                reserved = {key for p in holdout for key in (physical_program_key(p), observation_key(p, cfg))}
                if design is None:
                    save_json(design_path,
                        {"initial": initial, "heldout": holdout, "heldout_reserved_before_learning": True,
                         "shared_between_selection_policies": True})
                journal.save_posterior(_snapshot(HypothesisBank(cfg), campaign, -1))
                for index, program in enumerate(initial):
                    observe(program, f"{campaign}_initial{index:03d}", campaign, "initial", 0)
                bank = _fit_bank(journal, campaign, cfg, max_round=0)
                journal.save_posterior(_snapshot(bank, campaign, 0))
                for round_index in range(1, int(cfg["search"]["rounds"])+1):
                    cid = f"{campaign}_round{round_index:03d}"
                    if cid in journal.by_id:
                        # An interruption can occur after the durable outcome
                        # write and before its posterior snapshot. Reconstruct
                        # only this historical prefix, never future outcomes.
                        if not any(h["campaign"] == campaign and int(h["round"]) == round_index
                                   for h in journal.history):
                            saved_bank = _fit_bank(journal, campaign, cfg, max_round=round_index)
                            snap = _snapshot(saved_bank, campaign, round_index)
                            snap["reconstructed_from_saved_observations"] = True
                            dkl_path = run_dir / "posteriors" / f"{campaign}_dkl_round{round_index:03d}.json"
                            if dkl_path.exists():
                                snap["dkl_diagnostics"] = json.loads(dkl_path.read_text())
                            journal.save_posterior(snap)
                        continue
                    training = _learning_records(journal, campaign)
                    bank = _fit_bank(journal, campaign, cfg)
                    observed = {key for r in journal.records if r["campaign"] == campaign
                                for key in (r["physical_program_key"], r.get("observation_key", r["physical_program_key"]))}
                    blocked = observed | reserved
                    dkl_path = run_dir / "posteriors" / f"{campaign}_dkl_round{round_index:03d}.json"
                    dkl = None
                    if cid in planned:
                        program, selection = _replay_pending_action(
                            planned[cid], cid, campaign, round_index, bank, cfg, blocked)
                        selected = [program]
                        print(f"Replaying saved prospective plan: {cid}", flush=True)
                    else:
                        dkl = fit_response_dkl(training, cfg, int(seed)+1009*round_index)
                        save_json(dkl_path, dkl.diagnostics)
                        archive = [r["protocol"] for r in training]
                        if policy == "information":
                            selected, proposal_rows = propose_informative(archive, blocked, dkl, bank, family, cfg, int(seed), round_index)
                        else:
                            selected, proposal_rows = propose_random(blocked, dkl, bank, family, cfg, int(seed), round_index)
                        if len(selected) != 1:
                            raise RuntimeError("The sequential campaign requires exactly one selected experiment")
                        for row in proposal_rows: row.update(campaign=campaign, round=round_index, policy=policy)
                        previous = {(r.get("campaign"), r.get("round"), r.get("action_key", r.get("physical_program_key"))) for r in journal.proposals}
                        journal.save_proposals([r for r in proposal_rows if (campaign, round_index, r.get("action_key", r.get("physical_program_key"))) not in previous])
                        selection = next(r for r in proposal_rows if r.get("selected"))
                    print(f"{campaign} round {round_index}/{cfg['search']['rounds']}: acquisition={selection.get('acquisition',0):.6e}, reason={selection.get('selection_reason')}", flush=True)
                    observe(selected[0], cid, campaign, "active", round_index, bank, selection)
                    bank = _fit_bank(journal, campaign, cfg)
                    snap = _snapshot(bank, campaign, round_index, dkl)
                    if dkl is None:
                        snap["replayed_saved_prospective_plan"] = True
                        if dkl_path.exists():
                            snap["dkl_diagnostics"] = json.loads(dkl_path.read_text())
                    journal.save_posterior(snap)
                    print("Model probabilities:", ", ".join(f"{name}={weight:.10g}" for name, weight in zip(bank.names, bank.weights)), flush=True)
                    journal.checkpoint("running", current_campaign=campaign, current_round=round_index)
                bank = _fit_bank(journal, campaign, cfg)
                final_dkl = fit_response_dkl(_learning_records(journal, campaign), cfg,
                                            int(seed)+1009*(int(cfg["search"]["rounds"])+1))
                save_json(run_dir / "posteriors" / f"{campaign}_dkl_final.json", final_dkl.diagnostics)
                # Freeze prospective forecasts before any held-out observation.
                # These outcomes never train either the hypothesis bank or DKL.
                forecast_draws = final_dkl.sample_features(holdout, 256, np.random.default_rng(int(seed)+710003))
                forecast_validity = final_dkl.valid_probability(holdout)
                for index, program in enumerate(holdout):
                    fdraw = forecast_draws[index]
                    forecast = {"features": {"mean": fdraw.mean(0).tolist(), "std": fdraw.std(0).tolist(),
                                               "q05": np.quantile(fdraw,.05,axis=0).tolist(),
                                               "q95": np.quantile(fdraw,.95,axis=0).tolist(),
                                               "conditioning": "Prospective final DKL trained on initial/active observations only; conditional on valid completion",
                                               "samples": 256}, "validity": float(forecast_validity[index])}
                    observe(program, f"{campaign}_heldout{index:03d}", campaign, "heldout", cfg["search"]["rounds"]+1, bank,
                            response_forecast=forecast)
                journal.checkpoint("running", last_completed_campaign=campaign)
        summary = report_run(journal, cfg)
        journal.checkpoint("completed", wall_seconds=previous_wall+time.perf_counter()-started,
                           calibration_calls=previous_calibration_calls+int(context.calibration.get("simulator_calls",2)),
                           scientific_conclusion="Relative model support only; consult held-out adequacy diagnostics")
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        save_json(run_dir / "failure.json", {"type": type(exc).__name__, "message": str(exc), "status": status})
        journal.checkpoint(status, wall_seconds=previous_wall+time.perf_counter()-started)
        try:
            publish_checkpoint(status, force=True)
        except Exception:
            pass
        make_results_zip(run_dir)
        raise
    publication = publish_checkpoint("completed", force=True)
    archive_path = make_results_zip(run_dir)
    print("Completed. Unique simulator calls:", journal.manifest["actual_simulator_calls"], flush=True)
    print("Results:", str(run_dir), flush=True)
    return {"run_dir": str(run_dir), "summary": summary, "records": journal.records,
            "history": journal.history, "manifest": journal.manifest,
            "publication": publication, "archive": str(archive_path)}
