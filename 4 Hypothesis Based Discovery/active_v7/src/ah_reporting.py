"""Incremental records and diagnostics for active waveform hypothesis tests."""
from __future__ import annotations
import hashlib
import gzip
import importlib.metadata
import json
import os
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd


from ah_hypotheses import HYPOTHESIS_NAMES, memory_ablation_check
from ah_features import FEATURE_UNITS, known_current_gate
NAMES = list(HYPOTHESIS_NAMES)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
PARAMETER_LABELS = {"amplitude": "Rate scale", "onset_voltage_V": "Onset voltage",
                    "zero_voltage_V": "Second voltage zero", "root_low_V": "Low voltage zero",
                    "root_mid_V": "Middle voltage zero", "root_high_V": "High voltage zero",
                    "charge_gate_Ah": "Charge threshold", "memory_tau_s": "Memory time (tau)"}
HYPOTHESIS_LABELS = {"c042": "C042", "c008": "C008", "charge_gated": "Charge-gated", "memory": "Memory"}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(json_safe(value), allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    result = []
    for index, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(f"Incomplete JSON journal at {path.name}, row {index+1}; preserve the original before repair") from exc
    return result


def environment_info():
    versions = {}
    for package in ["numpy", "scipy", "pandas", "matplotlib", "torch", "pybamm", "pybammsolvers", "casadi", "nbformat"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


class RunJournal:
    def __init__(self, run_dir, config, resume=False):
        self.run_dir = Path(run_dir)
        if (self.run_dir / "evaluations.jsonl").exists() and not resume:
            raise ValueError("This run already contains observations. Use a fresh RUN_ID or set RESUME_RUN_DIR explicitly.")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for folder in ["traces", "figures", "posteriors", "source_code", "candidate_pools"]:
            (self.run_dir / folder).mkdir(exist_ok=True)
        self.records = read_jsonl(self.run_dir / "evaluations.jsonl")
        self.proposals = read_jsonl(self.run_dir / "proposals.jsonl")
        # Only selected candidates stay in memory; complete populations are
        # preserved in compressed round files, including all program genomes.
        self.pool_index = read_jsonl(self.run_dir / "candidate_pool_index.jsonl")
        self.proposal_count = sum(int(r["rows"]) for r in self.pool_index)
        self.history = read_jsonl(self.run_dir / "posterior_history.jsonl")
        self.by_id = {r["candidate_id"]: r for r in self.records}
        self.config = config
        if resume and (self.run_dir / "manifest.json").exists():
            self.manifest = json.loads((self.run_dir / "manifest.json").read_text())
        else:
            self.manifest = {"schema_version": config.get("schema_version", "active-hypotheses-7.0"), "run_id": self.run_dir.name,
                             "created_utc": datetime.now(timezone.utc).isoformat(), "status": "started"}
        save_json(self.run_dir / "config.json", config)
        save_json(self.run_dir / "environment.json", environment_info())
        self.checkpoint("started" if not resume else "resumed")

    def save_observation(self, record, trace):
        cid = record["candidate_id"]
        if cid in self.by_id:
            raise ValueError("Refusing to append the same observation twice: " + cid)
        if trace:
            path = self.run_dir / "traces" / (cid + ".npz")
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **{k: np.asarray(v) for k, v in trace.items()})
            tmp.replace(path)
            record["trace_path"] = "traces/" + cid + ".npz"
            record["trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # A complete trace is durable before the observation row is appended.
        append_json(self.run_dir / "evaluations.jsonl", record)
        safe = json_safe(record)
        self.records.append(safe)
        self.by_id[cid] = safe
        self.checkpoint("running")

    def save_proposals(self, rows):
        if not rows:
            return
        groups = {}
        for row in rows:
            groups.setdefault((row["campaign"], int(row["round"])), []).append(row)
        known = {(r["campaign"], int(r["round"])) for r in self.pool_index}
        selected_ids = {r["candidate_id"] for r in self.proposals}
        for (campaign, round_index), values in groups.items():
            if (campaign, round_index) not in known:
                path = self.run_dir / "candidate_pools" / f"{campaign}_r{round_index:04d}.jsonl.gz"
                temp = path.with_name(path.name + ".tmp")
                with gzip.open(temp, "wt", encoding="utf-8") as out:
                    for row in values:
                        out.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
                temp.replace(path)
                item = dict(campaign=campaign, round=round_index, rows=len(values),
                            path=path.relative_to(self.run_dir).as_posix(),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                append_json(self.run_dir / "candidate_pool_index.jsonl", item)
                self.pool_index.append(item)
                self.proposal_count += len(values)
            for row in values:
                if row.get("selected") and row["candidate_id"] not in selected_ids:
                    append_json(self.run_dir / "proposals.jsonl", row)
                    self.proposals.append(json_safe(row))
                    selected_ids.add(row["candidate_id"])

    def save_posterior(self, snapshot):
        identity = (snapshot["campaign"], snapshot["round"])
        if any((h["campaign"], h["round"]) == identity for h in self.history):
            return
        from ah_parameter_io import persist_posterior_weights
        snapshot = persist_posterior_weights(dict(snapshot), self.run_dir)
        append_json(self.run_dir / "posterior_history.jsonl", snapshot)
        self.history.append(json_safe(snapshot))
        save_json(self.run_dir / "posteriors" / (snapshot["campaign"] + ".json"), snapshot)

    def checkpoint(self, status, **extra):
        counts = {
            "actual_simulator_calls": sum(bool(r.get("actual_simulation", True)) for r in self.records),
            "eligible_damage_observations": sum(bool(r.get("eligible_damage")) for r in self.records),
            "learning_observations": sum(bool(r.get("used_for_learning")) for r in self.records),
            "heldout_observations": sum(r.get("stage") == "heldout" for r in self.records),
            "observations": len(self.records), "proposals": self.proposal_count,
            "selected_proposal_rows": len(self.proposals),
            "candidate_pool_files": len(self.pool_index),
        }
        self.manifest.update(status=status, updated_utc=datetime.now(timezone.utc).isoformat(), **counts, **extra)
        save_json(self.run_dir / "manifest.json", self.manifest)
        return self.manifest


def _flatten_record(r):
    excluded = {"protocol", "features", "predicted_features", "hypothesis_predictions_before", "response_diagnostics"}
    out = {k: v for k, v in r.items() if k not in excluded and not isinstance(v, (list, dict))}
    for name, value in zip(NAMES, r.get("features", [])):
        out["F_" + name] = value
    for name, value in r.get("frozen_predictions_mAh", {}).items():
        out["frozen_mAh_" + name] = value
    for name, value in zip(r.get("baseline_feature_names", []), r.get("baseline_features", [])):
        out["baseline_F_" + name] = value
    pred = r.get("hypothesis_predictions_before") or {}
    for name, mean in zip(NAMES, pred.get("mean", [])):
        out["predicted_y_" + name] = mean
    for name, std in zip(NAMES, pred.get("std", [])):
        out["predicted_y_std_" + name] = std
    return out


def _unique_program_rows(rows):
    """Deduplicate deterministic programs for descriptive statistical reporting."""
    result, seen = [], set()
    for row in rows:
        key = row.get("physical_program_key", row["candidate_id"])
        keys = {key, row.get("observation_key", key)}
        if not keys.intersection(seen):
            seen.update(keys)
            result.append(row)
    return result


def heldout_adequacy(journal, cfg):
    """Reconstruct each frozen final bank and check genuinely held-out programs.

    Rebuilding from unique eligible training rows also makes reporting independent
    of whether a posterior-history write was interrupted. Held-out outcomes are
    never passed to fit. The predictive intervals are Monte Carlo quantiles of
    the actual positive-slope predictive distribution, not normal error bars.
    """
    from ah_hypotheses import HypothesisBank
    parametric = bool(cfg.get("functional_parameters", {}).get("enabled", False))
    if parametric:
        from ah_parametric import ParametricHypothesisBank
        from ah_parameter_io import load_parameter_features

    sample_count = 1024 if cfg["profile"] == "LIGHT" else 2048
    interval_level = .90
    result = {
        "scope": "Held out from each campaign's fitted hypotheses; not independent cell-population replicates",
        "outcome_units": "y = log1p(gross deposition at planned readout [mAh] / damage_scale_mAh)",
        "conditioning": "Measured waveform functionals evaluated over the declared parameter grid; the full within-family posterior is frozen at the end of adaptive learning" if parametric else "Measured waveform features; hypothesis parameters frozen at the end of adaptive learning",
        "predictive_interval_level": interval_level,
        "predictive_interval_method": "Central quantiles of draws from the integrated positive-slope predictive law",
        "predictive_draws_per_model": sample_count,
        "likelihood_support_note": "The Gaussian working discrepancy on transformed damage permits negative predictive values; below-zero probability is reported as a model-adequacy diagnostic.",
        "campaigns": {},
    }
    plotted = []
    banks = {}
    for campaign in sorted({r["campaign"] for r in journal.records}):
        rows = [r for r in journal.records if r["campaign"] == campaign]
        training = _unique_program_rows([
            r for r in rows if r.get("used_for_learning") and r.get("eligible_damage")
            and r.get("stage") != "heldout"])
        training_keys = {key for r in training for key in (r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"]))}
        y_train = np.asarray([r["outcome_y"] for r in training], float)
        if parametric:
            bank = ParametricHypothesisBank(cfg)
            if training:
                F_train = np.stack([load_parameter_features(r, journal.run_dir, cfg) for r in training])
                bank.fit(F_train, y_train)
        else:
            F_train = np.asarray([r["features"] for r in training], float).reshape(-1, 4)
            bank = HypothesisBank(cfg).fit(F_train, y_train)
        banks[campaign] = bank
        heldout = _unique_program_rows([
            r for r in rows if r.get("stage") == "heldout" and r.get("eligible_damage")])
        overlap = [r for r in heldout if {r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"])}.intersection(training_keys)]
        heldout = [r for r in heldout if r not in overlap]
        detail = {
            "n_unique_training_programs": len(training),
            "n_unique_eligible_heldout_programs": len(heldout),
            "excluded_training_overlap": len(overlap),
            "relative_model_probabilities": dict(zip(NAMES, bank.weights.tolist())),
            "model_checks": {},
            "interpretation": "Relative posterior concentration is not a predictive-adequacy test.",
            "eligible_by_waveform_family": {family: sum(r.get("heldout_waveform_family", r.get("grammar")) == family for r in heldout)
                                             for family in cfg.get("grammars", [])},
            "eligible_by_physical_regime": {str(j): sum(str(r.get("heldout_stratum", "")) == str(j) for r in heldout)
                                             for j in range(4)},
        }
        if heldout:
            F = (np.stack([load_parameter_features(r, journal.run_dir, cfg) for r in heldout])
                 if parametric else np.asarray([r["features"] for r in heldout], float))
            y = np.asarray([r["outcome_y"] for r in heldout], float)
            # This seed is a reporting Monte Carlo seed, not a cell-population draw.
            seed = int(hashlib.sha256(campaign.encode()).hexdigest()[:8], 16)
            checks = bank.predictive_check(F, y, n_samples=sample_count,
                                           rng=np.random.default_rng(seed), level=interval_level)
            draws = bank.predictive_samples(F, n_samples=sample_count,
                                            rng=np.random.default_rng(seed))
            lower, upper = np.quantile(draws, [(1-interval_level)/2, (1+interval_level)/2], axis=2)
            means, stds = bank.predict(F)
            detail["model_checks"] = checks
            detail["predictive_sampling_seed"] = seed
            mismatch = []
            for index, row in enumerate(heldout):
                stored = row.get("hypothesis_predictions_before", {}).get("mean")
                if stored is not None:
                    mismatch.append(float(np.max(np.abs(np.asarray(stored)-means[index]))))
            detail["max_abs_difference_from_logged_predictive_mean"] = max(mismatch, default=None)
            plotted.append({"campaign": campaign, "rows": heldout, "y": y,
                            "mean": means, "std": stds, "lower": lower, "upper": upper})
        else:
            detail["interpretation"] = "No eligible held-out observations; predictive adequacy remains untested."
        result["campaigns"][campaign] = detail
    all_heldout = [r for part in plotted for r in part["rows"]]
    result["eligible_heldout_rows_across_campaigns"] = len(all_heldout)
    result["unique_heldout_physical_programs_across_campaigns"] = len(_unique_program_rows(all_heldout))
    save_json(journal.run_dir / "adequacy.json", result)
    return result, plotted, banks


def response_forecast_metrics(journal, cfg):
    """Check frozen prospective response/validity forecasts on held-out programs.

    Failed probes score the validity predictor but never enter completed-response
    RMSE or coverage. Exact current-command descriptors are reported separately
    so that their analytic accuracy is not credited to DKL.
    """
    metrics = []
    validity = {
        "scope": "Unique held-out programs within each campaign; model frozen before held-out outcomes",
        "target": "Valid completed probe with an eligible damage observation",
        "forecast_model": "Regularized Bayesian logistic validity model using command summaries and DKL latent features; Laplace predictive approximation",
        "calibrated": False,
        "interpretation": "Descriptive held-out checks, not a calibrated cell-population failure probability. Small held-out samples cannot establish calibration.",
        "log_score_clip_epsilon": 1e-12,
        "response_interval": "q05 to q95 of the conditional completed-response forecast",
        "response_feature_scope": "The original four frozen reference functionals; learned-parameter outputs are checked separately in dkl_parameter_response_metrics.csv",
        "response_interval_roundoff_tolerance": "1e-9 * max(1, abs(observed feature))",
        "campaigns": {},
    }
    for campaign in sorted({r["campaign"] for r in journal.records}):
        rows = [r for r in journal.records if r["campaign"] == campaign]
        train_keys = {key for r in rows if r.get("stage") != "heldout"
                      for key in (r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"]))}
        holdout = _unique_program_rows([r for r in rows if r.get("stage") == "heldout"])
        overlap = [r for r in holdout if {r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"])}.intersection(train_keys)]
        holdout = [r for r in holdout if r not in overlap]
        scored, responses = [], []
        missing_validity = malformed_response = 0
        for row in holdout:
            p = row.get("predicted_validity")
            if p is not None and np.isfinite(p) and 0 <= float(p) <= 1:
                actual = bool(row.get("completed", row.get("eligible_damage", False))) and bool(row.get("eligible_damage"))
                scored.append((float(p), float(actual)))
            else:
                missing_validity += 1
            if not row.get("eligible_damage"):
                continue
            pred = row.get("response_prediction_before") or {}
            vectors = [np.asarray(pred.get(k, []), float) for k in ("mean", "std", "q05", "q95")]
            actual_features = np.asarray(row.get("features", []), float)
            if (any(v.shape != (4,) or np.any(~np.isfinite(v)) for v in vectors)
                    or actual_features.shape != (4,) or np.any(~np.isfinite(actual_features))
                    or np.any(vectors[1] < 0) or np.any(vectors[2] > vectors[3])):
                malformed_response += 1
                continue
            exact = known_current_gate(row["protocol"], cfg) is not None
            responses.append({"actual": actual_features, "mean": vectors[0], "std": vectors[1],
                              "q05": vectors[2], "q95": vectors[3], "exact": exact})
        detail = {
            "n_unique_heldout_programs": len(holdout), "n_validity_scored": len(scored),
            "n_missing_or_invalid_validity_forecasts": missing_validity,
            "n_completed_response_scored": len(responses),
            "n_missing_or_malformed_eligible_response_forecasts": malformed_response,
            "excluded_training_overlap": len(overlap),
            "small_sample": len(scored) < 30,
            "calibrated": False,
        }
        if scored:
            pp, yy = np.asarray(scored, float).T
            clipped = np.clip(pp, 1e-12, 1-1e-12)
            log_score = yy*np.log(clipped)+(1-yy)*np.log1p(-clipped)
            detail.update(brier_score=float(np.mean((pp-yy)**2)),
                          mean_log_predictive_density=float(np.mean(log_score)),
                          log_loss=float(-np.mean(log_score)),
                          mean_predicted_validity=float(np.mean(pp)),
                          observed_valid_fraction=float(np.mean(yy)),
                          n_actual_valid=int(yy.sum()), n_actual_invalid=int(len(yy)-yy.sum()))
        else:
            detail.update(brier_score=None, mean_log_predictive_density=None, log_loss=None,
                          interpretation="No prospective held-out validity forecasts available.")
        validity["campaigns"][campaign] = detail
        for subset in ("all_completed", "requires_response_forecast", "known_charge_gate"):
            for k, name in enumerate(NAMES):
                part = [r for r in responses if subset == "all_completed"
                        or (subset == "known_charge_gate" and k == 2 and r["exact"])
                        or (subset == "requires_response_forecast" and not (k == 2 and r["exact"]))]
                metric = {"campaign": campaign, "feature": name, "subset": subset,
                          "n": len(part), "units": FEATURE_UNITS[k],
                          "nominal_interval_level": .90, "small_sample": len(part) < 30,
                          "calibrated": False,
                          "interpretation": "Frozen reference-functional diagnostic, conditional on full-probe validity. Only all-current charge-gated exposure can be known; joint V/I and memory remain forecast quantities."}
                if part:
                    actual = np.asarray([r["actual"][k] for r in part])
                    mean = np.asarray([r["mean"][k] for r in part])
                    lower = np.asarray([r["q05"][k] for r in part])
                    upper = np.asarray([r["q95"][k] for r in part])
                    tolerance = 1e-9*np.maximum(1., np.abs(actual))
                    metric.update(rmse=float(np.sqrt(np.mean((mean-actual)**2))),
                                  mean_absolute_error=float(np.mean(np.abs(mean-actual))),
                                  q05_q95_coverage=float(np.mean((actual >= lower-tolerance) & (actual <= upper+tolerance))),
                                  mean_interval_width=float(np.mean(upper-lower)),
                                  mean_predictive_std=float(np.mean([r["std"][k] for r in part])))
                else:
                    metric.update(rmse=None, mean_absolute_error=None, q05_q95_coverage=None,
                                  mean_interval_width=None, mean_predictive_std=None)
                metrics.append(metric)
    pd.DataFrame(metrics).to_csv(journal.run_dir / "dkl_response_metrics.csv", index=False)
    save_json(journal.run_dir / "validity_metrics.json", validity)
    return validity


def parameter_response_forecast_metrics(journal, cfg):
    """Assess reserved DKL forecasts at preselected parameter nodes.

    Repeated posterior representatives of the same node are counted once per
    program. Analytic current-gate predictions are separated from GP forecasts.
    """
    enabled = bool(cfg.get("functional_parameters", {}).get("enabled", False))
    prediction_rows, metrics, campaigns = [], [], {}
    if enabled:
        from ah_parameters import parameter_grid
        from ah_parameter_io import load_parameter_features
        grid = parameter_grid(cfg)
        for campaign in sorted({r["campaign"] for r in journal.records}):
            rows = [r for r in journal.records if r["campaign"] == campaign]
            training_keys = {key for r in rows if r.get("stage") != "heldout"
                             for key in (r.get("physical_program_key", r["candidate_id"]),
                                         r.get("observation_key", r["candidate_id"]))}
            heldout = _unique_program_rows([r for r in rows if r.get("stage") == "heldout" and r.get("eligible_damage")])
            heldout = [r for r in heldout if not {r.get("physical_program_key", r["candidate_id"]),
                                                 r.get("observation_key", r["candidate_id"])}.intersection(training_keys)]
            missing = 0
            for row in heldout:
                pred = row.get("parameter_response_prediction_before") or {}
                indices = np.asarray(pred.get("design_indices", []))
                arrays = [np.asarray(pred.get(key, []), float) for key in ("mean", "std", "q05", "q95")]
                valid = (indices.ndim == 2 and indices.shape[0] == 4 and indices.shape[1] > 0
                         and np.issubdtype(indices.dtype, np.integer)
                         and np.all(indices >= 0) and np.all(indices < grid["nodes_per_hypothesis"])
                         and all(x.shape == indices.shape and np.isfinite(x).all() for x in arrays))
                if not valid or np.any(arrays[1] < 0) or np.any(arrays[2] > arrays[3]):
                    missing += 1
                    continue
                if pred.get("parameter_grid_id") != grid["grid_id"]:
                    raise ValueError("Prospective parameter-response forecast belongs to a different prior grid")
                actual = load_parameter_features(row, journal.run_dir, cfg)
                exact_gate = bool(pred.get("exact_gate_mask", False))
                for h, hypothesis in enumerate(NAMES):
                    _, positions = np.unique(indices[h], return_index=True)
                    for position in positions:
                        node = int(indices[h, position])
                        prediction_rows.append({"campaign": campaign, "candidate_id": row["candidate_id"],
                            "hypothesis": hypothesis, "prior_node_index": node,
                            "actual_feature": float(actual[h, node]),
                            "predicted_mean": float(arrays[0][h, position]),
                            "predicted_std": float(arrays[1][h, position]),
                            "q05": float(arrays[2][h, position]), "q95": float(arrays[3][h, position]),
                            "analytic_current_gate": bool(h == 2 and exact_gate),
                            "parameter_grid_id": grid["grid_id"],
                            "scope": "Node and forecast frozen before all reserved outcomes; duplicate representative IDs removed"})
            campaigns[campaign] = {"eligible_reserved_programs": len(heldout),
                                   "missing_or_malformed_parameter_forecasts": missing}
    frame = pd.DataFrame(prediction_rows)
    if len(frame):
        for campaign in sorted(frame.campaign.unique()):
            for h, hypothesis in enumerate(NAMES):
                values = frame[(frame.campaign == campaign) & (frame.hypothesis == hypothesis)]
                for subset in ("all_completed", "requires_response_forecast", "known_charge_gate"):
                    part = values if subset == "all_completed" else values[
                        values.analytic_current_gate if subset == "known_charge_gate" else ~values.analytic_current_gate]
                    item = {"campaign": campaign, "hypothesis": hypothesis, "subset": subset,
                        "n_candidate_node_pairs": len(part),
                        "n_unique_programs": int(part.candidate_id.nunique()),
                        "n_distinct_prior_nodes": int(part.prior_node_index.nunique()),
                        "units": FEATURE_UNITS[h], "nominal_interval_level": .90,
                        "interpretation": "Parameter-node forecasts selected from the training posterior; conditional on completion. Candidate-node pairs are correlated and are not independent experiments."}
                    if len(part):
                        observed = part.actual_feature.to_numpy(float)
                        mean = part.predicted_mean.to_numpy(float)
                        low = part.q05.to_numpy(float); high = part.q95.to_numpy(float)
                        tolerance = 1e-9 * np.maximum(1., np.abs(observed))
                        item.update(rmse=float(np.sqrt(np.mean((mean-observed)**2))),
                            mean_absolute_error=float(np.mean(np.abs(mean-observed))),
                            q05_q95_coverage=float(np.mean((observed >= low-tolerance) & (observed <= high+tolerance))),
                            mean_interval_width=float(np.mean(high-low)),
                            mean_predictive_std=float(part.predicted_std.mean()))
                    metrics.append(item)
    frame.to_csv(journal.run_dir / "dkl_parameter_response_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(journal.run_dir / "dkl_parameter_response_metrics.csv", index=False)
    result = {"enabled": enabled, "campaigns": campaigns,
        "prediction_rows": len(prediction_rows), "prediction_file": "dkl_parameter_response_predictions.csv",
        "metrics_file": "dkl_parameter_response_metrics.csv",
        "conditioning": "Internal-parameter nodes and DKL forecasts frozen before shared reserved outcomes; exact all-current gates assessed separately"}
    save_json(journal.run_dir / "dkl_parameter_response_metrics.json", result)
    return result


def report_run(journal, cfg):
    """Create interpretable outputs; no automated assertion of physical truth."""
    import matplotlib.pyplot as plt
    run_dir = journal.run_dir
    records = journal.records
    frame = pd.DataFrame([_flatten_record(r) for r in records])
    frame.to_csv(run_dir / "observations.csv", index=False)
    proposal_frame = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                                   for r in journal.proposals])
    proposal_frame.to_csv(run_dir / "proposal_scores.csv", index=False)
    hist_rows = []
    for row in journal.history:
        for k, name in enumerate(NAMES):
            hist_rows.append({"campaign": row["campaign"], "round": row["round"],
                              "n_learning": row["n_learning"], "hypothesis": name,
                              "probability": row["weights"][k], "log_evidence": row["log_evidence"][k],
                              "model_entropy_nats": row.get("entropy_nats"),
                              "design_weight": row.get("design_weights", row["weights"])[k],
                              "design_epsilon": row.get("design_epsilon", 0.),
                              "design_entropy_nats": row.get("design_entropy_nats")})
    hist = pd.DataFrame(hist_rows)
    hist.to_csv(run_dir / "hypothesis_history.csv", index=False)
    campaigns = sorted({r["campaign"] for r in records})
    plt.style.use("default")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    if len(hist):
        fig, axes = plt.subplots(len(campaigns), 1, figsize=(9, 3.2 * len(campaigns)), squeeze=False)
        for ax, campaign in zip(axes.flat, campaigns):
            data = hist[hist.campaign == campaign]
            for name, color in zip(NAMES, COLORS):
                sub = data[data.hypothesis == name]
                ax.plot(sub.n_learning, sub.probability, marker="o", label=name, color=color)
            ax.set(title=campaign, xlabel="Unique eligible observations used for inference", ylabel="Relative model probability", ylim=(-.02, 1.02))
            ax.grid(alpha=.2); ax.legend(ncol=4, fontsize=8)
        fig.suptitle("Active waveform hypothesis exploration")
        fig.tight_layout(); fig.savefig(run_dir / "figures/hypothesis_probabilities.png", dpi=160); plt.close(fig)
    selected = [r for r in records if r.get("stage") == "active"]
    if selected:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6))
        for campaign in campaigns:
            sub = [r for r in selected if r["campaign"] == campaign]
            axes[0].plot([r["round"] for r in sub], [r.get("acquisition", np.nan) for r in sub], "o-", label=campaign)
            realized_key = "realized_information_nats"
            axes[1].plot([r["round"] for r in sub], [r.get(realized_key, np.nan) for r in sub], "o-", label=campaign)
        axes[0].set(ylabel="Combined design information × eligibility [nats]", title="Joint design utility and scientific hypothesis update")
        axes[1].set(ylabel="Realized scientific posterior KL [nats]", xlabel="Adaptive round")
        for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(run_dir / "figures/information_progress.png", dpi=160); plt.close(fig)
        chosen = [r for r in selected if r.get("trace_path")][-6:]
        if chosen:
            fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 2.2 * len(chosen)), squeeze=False)
            for row, r in zip(axes, chosen):
                with np.load(run_dir / r["trace_path"], allow_pickle=False) as z:
                    t = z["t_s"] / 60
                    row[0].plot(t, z["I_A"], color=COLORS[0]); row[1].plot(t, z["V_V"], color=COLORS[1])
                row[0].set(title=r["candidate_id"], ylabel="Current [A]", xlabel="Elapsed time [min]")
                row[1].set(title=r.get("selection_reason", ""), ylabel="Voltage [V]", xlabel="Elapsed time [min]")
                for ax in row: ax.grid(alpha=.2)
            fig.tight_layout(); fig.savefig(run_dir / "figures/selected_waveforms.png", dpi=150); plt.close(fig)
    adequacy, heldout_parts, final_banks = heldout_adequacy(journal, cfg)
    response_checks = response_forecast_metrics(journal, cfg)
    parameter_response_checks = parameter_response_forecast_metrics(journal, cfg)
    heldout = [r for part in heldout_parts for r in part["rows"]]
    metric_rows = []
    if heldout:
        fig, axes = plt.subplots(2, 2, figsize=(9, 8))
        for k, (name, color, ax) in enumerate(zip(NAMES, COLORS, axes.flat)):
            y = np.concatenate([part["y"] for part in heldout_parts])
            mu = np.concatenate([part["mean"][:, k] for part in heldout_parts])
            lower = np.concatenate([part["lower"][:, k] for part in heldout_parts])
            upper = np.concatenate([part["upper"][:, k] for part in heldout_parts])
            ax.hlines(y, lower, upper, color=color, alpha=.55, lw=1.5)
            ax.scatter(mu, y, s=23, alpha=.8, color=color)
            lo, hi = min(y.min(), mu.min(), lower.min()), max(y.max(), mu.max(), upper.max())
            hi = max(hi, lo + 1e-3)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set(title=name, xlabel="Predicted log1p(gross / scale)", ylabel="Observed log1p(gross / scale)")
            for part in heldout_parts:
                check = adequacy["campaigns"][part["campaign"]]["model_checks"][name]
                metric_rows.append({"campaign": part["campaign"], "hypothesis": name,
                    **{key: value for key, value in check.items() if key != "interpretation"},
                    "interval_note": "Monte Carlo central predictive quantiles; outcomes excluded from fitting"})
        fig.suptitle("Held-out predictions: central 90% predictive intervals")
        fig.tight_layout(); fig.savefig(run_dir / "figures/heldout_predictions.png", dpi=160); plt.close(fig)
    pd.DataFrame(metric_rows).to_csv(run_dir / "heldout_metrics.csv", index=False)
    eligible = _unique_program_rows([r for r in records if r.get("eligible_damage")])
    if len(eligible) >= 3:
        F = np.array([r["features"] for r in eligible], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(F.T)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(4), NAMES, rotation=35, ha="right"); ax.set_yticks(range(4), NAMES)
        ax.set_title("Frozen reference-functional correlations\nDiagnostic only; learned parameters vary within each family")
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(run_dir / "figures/functional_correlations.png", dpi=160); plt.close(fig)
    summaries = []
    for campaign in campaigns:
        sub = [r for r in records if r["campaign"] == campaign]
        weights = final_banks[campaign].weights.tolist()
        data = _unique_program_rows([r for r in sub if r.get("used_for_learning")])
        y = np.array([r["outcome_y"] for r in data])
        diagnostics = []
        if len(y) < 12: diagnostics.append("small learning sample")
        if len(y) and np.ptp(y) < .01: diagnostics.append("little transformed-damage variation")
        if adequacy["campaigns"][campaign]["n_unique_eligible_heldout_programs"] < 4: diagnostics.append("fewer than four eligible held-out programs; predictive adequacy is weakly assessed")
        if adequacy["campaigns"][campaign]["excluded_training_overlap"]: diagnostics.append("training-overlap programs excluded from held-out checks")
        if response_checks["campaigns"][campaign]["n_validity_scored"] < 30: diagnostics.append("small held-out validity sample; probability calibration is not established")
        if response_checks["campaigns"][campaign]["n_missing_or_invalid_validity_forecasts"]: diagnostics.append("some held-out programs lack a usable prospective validity forecast")
        mismatch = adequacy["campaigns"][campaign].get("max_abs_difference_from_logged_predictive_mean")
        if mismatch is not None and mismatch > 1e-8: diagnostics.append("reconstructed predictive means differ from logged pre-outcome means; inspect provenance")
        if any(r.get("selection_reason") in {"coverage_tie_no_hypothesis_information", "coverage_tie_no_joint_information"} for r in sub): diagnostics.append("some selections had negligible estimated design information")
        if cfg["profile"] == "LIGHT": diagnostics.append("LIGHT verifies machinery; it does not establish a physical winner")
        gate = cfg.get("adequacy", {})
        minimum = int(gate.get("minimum_eligible_heldout", 8))
        ncheck = adequacy["campaigns"][campaign]["n_unique_eligible_heldout_programs"]
        checks = adequacy["campaigns"][campaign]["model_checks"]
        passing = [name for name, check in checks.items()
                   if check.get("rmse_transformed_damage", float("inf")) <= float(gate.get("maximum_log_rmse", .5))
                   and check.get("predictive_interval_coverage", 0.) >= float(gate.get("minimum_90pct_coverage", .75))]
        leader = NAMES[int(np.argmax(weights))]
        if len(y) < 2 or np.ptp(y) < float(gate.get("minimum_transformed_response_range", .01)):
            conclusion = "insufficient_outcome_variation"
        elif (cfg["profile"] == "LIGHT" or ncheck < minimum or
              min(adequacy["campaigns"][campaign]["eligible_by_waveform_family"].values(), default=0)
                < int(gate.get("minimum_eligible_per_family", gate.get("minimum_per_waveform_family", 0))) or
              min(adequacy["campaigns"][campaign]["eligible_by_physical_regime"].values(), default=0)
                < int(gate.get("minimum_eligible_per_stratum", gate.get("minimum_per_physical_regime", 0)))):
            conclusion = "insufficient_heldout_evidence"
        elif not passing:
            conclusion = "none_adequate_by_prespecified_predictive_screen"
        elif leader in passing and max(weights) >= float(gate.get("minimum_model_probability", .95)):
            conclusion = "supported_candidate_within_declared_bank"
        else:
            conclusion = "unresolved_relative_support"
        summaries.append({"campaign": campaign, "evaluated": len(sub), "eligible": sum(bool(r.get("eligible_damage")) for r in sub),
            "learning": len(data), "heldout": sum(r.get("stage")=="heldout" for r in sub),
            "leading_hypothesis": NAMES[int(np.argmax(weights))] if len(y) >= 2 and np.ptp(y) >= .01 and np.ptp(weights) > 1e-10 else None,
            "relative_model_probabilities": dict(zip(NAMES, weights)),
            "adequacy_screen": gate, "models_passing_predictive_screen": passing,
            "conclusion_status": conclusion,
            "screen_note": "Declared engineering adequacy screen, not a formal truth or microscopic-causality test. The legacy fixed-parameter F1 comparison does not validate the learned memory family.",
            "reused_deterministic_evaluations": sum(bool(r.get("cache_hit")) for r in sub),
            "damage_range_mAh": [min([r["gross_observation_mAh"] for r in data], default=0.), max([r["gross_observation_mAh"] for r in data], default=0.)],
            "interpretation": "Relative support among four approximate waveform laws; assess held-out predictive adequacy before any scientific conclusion.",
            "diagnostics": diagnostics})
    manuscript_checks = manuscript_diagnostics(journal, cfg)
    summary = {"campaigns": summaries, "damage_outcome": "gross deposition at prescheduled observation time [mAh]",
               "transform": "log1p(gross_observation_mAh / damage_scale_mAh)",
               "physics": "DFN/OKane2022; isothermal; partially reversible plating; deterministic cell parameters",
               "uncertainty": "Bayesian functional-parameter quadrature, calibration/discrepancy and conditional DKL response uncertainty, not measured cell-population failure probability",
               "heldout_eligible_rows": len(heldout),
               "unique_heldout_physical_programs": len(_unique_program_rows(heldout)),
               "heldout_adequacy_file": "adequacy.json",
               "dkl_response_metrics_file": "dkl_response_metrics.csv",
               "dkl_parameter_response_metrics_file": "dkl_parameter_response_metrics.csv",
               "parameter_response_checks": parameter_response_checks,
               "validity_metrics_file": "validity_metrics.json",
               "frozen_transfer_metrics_file": "frozen_equation_metrics.csv",
               "memory_ablation_file": "memory_ablation.json",
               "planned_observations_file": "planned_experiments.jsonl",
               "scientific_contract": "Four causal functional families with internal numerical parameters inferred jointly with positive calibration and discrepancy; full declared prior-grid evidence, with compressed posterior nodes used only for acquisition. Printed manuscript equations remain frozen diagnostics. All models may be inadequate.",
               "replication_note": "Separate search seeds and cached deterministic programs are not independent cell-population replicates."}
    from ah_v3_reports import extended_report
    summary["discovery_diagnostics"] = extended_report(journal, cfg, summary)
    summary["functional_parameter_learning"] = functional_parameter_report(journal, cfg)
    save_json(run_dir / "summary.json", summary)
    return summary


def functional_parameter_report(journal, cfg):
    """Export parameter learning, with one posterior trajectory per campaign.

    Credible bands are conditional on a hypothesis and its declared numerical
    quadrature; search-seed variability is never pooled into these intervals.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.style.use('default')
    run_dir = journal.run_dir
    folder = run_dir / "figures" / "parameters"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {}
    for record in journal.records:
        meta.setdefault(record["campaign"], {
            "grammar": record.get("campaign_grammar", record.get("grammar")),
            "policy": record.get("policy"), "seed": record.get("seed")})
    parameter_rows, calibration_rows, resolution_rows = [], [], []
    for row in journal.history:
        common = {"campaign": row["campaign"], "round": row["round"], "generation": row["round"],
                  "n_learning": row.get("n_learning", row.get("n_observations")),
                  "parameter_grid_id": row.get("parameter_grid_id"),
                  "parameter_nodes_per_hypothesis": row.get("parameter_nodes_per_hypothesis"),
                  **meta.get(row["campaign"], {})}
        for model in row.get("models", []):
            hypothesis = model.get("hypothesis")
            bounds = model.get("positive_slope_95pct_interval", [None, None])
            variance_bounds = model.get("discrepancy_variance_95pct_interval", [None, None])
            calibration_rows.append({**common, "hypothesis": hypothesis,
                "mean_positive_slope": model.get("mean_positive_slope"),
                "slope_low95": bounds[0], "slope_high95": bounds[1],
                "mean_discrepancy_variance": model.get("mean_discrepancy_variance"),
                "variance_low95": variance_bounds[0], "variance_high95": variance_bounds[1],
                "variance_interval_method": model.get("discrepancy_variance_interval_method"),
                "summary_scope": "Marginal over the within-family functional-parameter posterior"})
            resolution = {**common, "hypothesis": hypothesis,
                "parameter_ess": model.get("parameter_ess"),
                "parameter_ess_fraction": model.get("parameter_ess_fraction"),
                "parameter_max_weight": model.get("parameter_max_weight", model.get("max_parameter_weight")),
                "grid_resolution_warning": model.get("grid_resolution_warning", False)}
            resolution_rows.append(resolution)
            for parameter in model.get("functional_parameters", []):
                ci = parameter.get("credible_interval_95", [None, None])
                prior = parameter.get("prior_bounds", [None, None])
                parameter_rows.append({**resolution,
                    "parameter": parameter["name"], "unit": parameter.get("unit", ""),
                    "mean": parameter.get("mean"), "median": parameter.get("median"),
                    "low95": ci[0], "high95": ci[1],
                    "prior_low": prior[0], "prior_high": prior[1],
                    "prior_distribution": parameter.get("prior_distribution"),
                    "boundary_mass": parameter.get("boundary_mass"),
                    "interval_scope": "Conditional within-family 95% equal-tail interval over the declared prior nodes"})
    parameters = pd.DataFrame(parameter_rows)
    calibration = pd.DataFrame(calibration_rows)
    resolution = pd.DataFrame(resolution_rows)
    parameters.to_csv(run_dir / "functional_parameter_history.csv", index=False)
    calibration.to_csv(run_dir / "calibration_parameter_history.csv", index=False)
    resolution.to_csv(run_dir / "parameter_resolution_history.csv", index=False)
    figures = []
    if len(parameters):
        for campaign in sorted(parameters.campaign.unique()):
            part = parameters[(parameters.campaign == campaign) & (parameters["round"] >= 0)]
            pairs = list(dict.fromkeys(zip(part.hypothesis, part.parameter)))
            if not pairs:
                continue
            columns = min(3, len(pairs)); rows = int(np.ceil(len(pairs) / columns))
            fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.05 * rows), squeeze=False)
            for ax, (hypothesis, name) in zip(axes.flat, pairs):
                values = part[(part.hypothesis == hypothesis) & (part.parameter == name)].sort_values("round")
                color = COLORS[NAMES.index(hypothesis)]
                x = values["round"].to_numpy(float)
                ax.plot(x, values["mean"].to_numpy(float), color=color, lw=1.5,
                        marker="o" if len(x) <= 20 else None, markersize=3,
                        drawstyle="steps-post")
                ax.plot(x, values["median"].to_numpy(float), color=color, lw=1., linestyle="--", drawstyle="steps-post")
                ax.fill_between(x, values["low95"].to_numpy(float), values["high95"].to_numpy(float),
                                step="post", color=color, alpha=.18)
                unit = str(values["unit"].iloc[0] or "")
                label = "Rate scale (V/A convention)" if len(unit) > 28 else unit
                ax.set(title=HYPOTHESIS_LABELS.get(hypothesis, hypothesis) + ": " + PARAMETER_LABELS.get(name, str(name)), xlabel="Experimental generation\n(one evaluated waveform)",
                       ylabel=label if label else "Parameter value")
                if str(values["prior_distribution"].iloc[0]).lower().replace("_", "").replace("-", "").startswith("log") and (values.low95 > 0).all():
                    ax.set_yscale("log")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
                ax.grid(alpha=.2)
            for ax in list(axes.flat)[len(pairs):]:
                ax.axis("off")
            fig.suptitle(campaign + "\nLearned functional parameters: means, medians and conditional 95% intervals", fontsize=12)
            fig.text(.5, .012, "Solid: mean. Dashed: median. Bands: conditional 95%. Generation 0 follows initialization; the prior comparison is saved separately.", ha="center", fontsize=8)
            fig.tight_layout(rect=[0, .035, 1, .955])
            name = campaign + "_functional_parameters.png"
            fig.savefig(folder / name, dpi=150); plt.close(fig); figures.append(name)
    if len(calibration):
        for campaign in sorted(calibration.campaign.unique()):
            part = calibration[(calibration.campaign == campaign) & (calibration["round"] >= 0)]
            if not len(part):
                continue
            fig, axes = plt.subplots(2, 4, figsize=(15, 6), squeeze=False)
            for index, (hypothesis, color) in enumerate(zip(NAMES, COLORS)):
                values = part[part.hypothesis == hypothesis].sort_values("round")
                if not len(values):
                    continue
                x = values["round"].to_numpy(float)
                axes[0, index].plot(x, values.mean_positive_slope.to_numpy(float), color=color, drawstyle="steps-post")
                axes[0, index].fill_between(x, values.slope_low95.to_numpy(float), values.slope_high95.to_numpy(float), color=color, alpha=.18, step="post")
                axes[0, index].set(title=hypothesis, ylabel="Calibration slope")
                variances = pd.to_numeric(values.mean_discrepancy_variance, errors="coerce").to_numpy(float)
                if np.isfinite(variances).any():
                    axes[1, index].plot(x, variances, color=color, drawstyle="steps-post")
                    vlo = pd.to_numeric(values.variance_low95, errors="coerce").to_numpy(float)
                    vhi = pd.to_numeric(values.variance_high95, errors="coerce").to_numpy(float)
                    if np.isfinite(vlo).all() and np.isfinite(vhi).all():
                        axes[1, index].fill_between(x, vlo, vhi, color=color, alpha=.18, step="post")
                    if np.all(variances[np.isfinite(variances)] > 0):
                        axes[1, index].set_yscale("log")
                axes[1, index].set(xlabel="Experimental generation\n(one evaluated waveform)", ylabel="Discrepancy variance")
                for ax in axes[:, index]:
                    ax.grid(alpha=.2); ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            fig.suptitle(campaign + "\nCalibration/discrepancy summaries integrate internal-parameter uncertainty", fontsize=12)
            fig.tight_layout(rect=[0, 0, 1, .93])
            name = campaign + "_calibration_parameters.png"
            fig.savefig(folder / name, dpi=150); plt.close(fig); figures.append(name)
    figures.extend(_grouped_parameter_figures(parameters, calibration, folder))
    figures.extend(_parameter_phase_comparison(parameters, folder, run_dir))
    warnings = []
    for record in resolution_rows:
        warning = record.get("grid_resolution_warning")
        if warning not in (False, None, "", []):
            warnings.append({k: record[k] for k in ("campaign", "round", "hypothesis", "parameter_ess", "parameter_ess_fraction", "parameter_max_weight", "grid_resolution_warning")})
    result = {
        "enabled": bool(cfg.get("functional_parameters", {}).get("enabled", False)),
        "parameter_history": "functional_parameter_history.csv",
        "calibration_history": "calibration_parameter_history.csv",
        "resolution_history": "parameter_resolution_history.csv",
        "phase_summary": "functional_parameter_phase_summary.csv",
        "figure_folder": "figures/parameters", "figures": figures,
        "parameter_rows": len(parameter_rows), "resolution_warnings": warnings,
        "generation_definition": "One outer experimental generation evaluates one selected waveform; parameters are updated after an eligible observation and stay frozen throughout the inner GA offspring generations. Generation zero follows shared initialization; minus one is the prior.",
        "inference_scope": "All eligible unique learning observations update each family's parameter posterior. Reserved outcomes never fit parameters.",
        "numerical_scope": "Deterministic scrambled-Sobol prior quadrature; within-family evidence uses all nodes. Posterior representative nodes are an acquisition approximation only. Inspect ESS, boundary mass and resolution warnings.",
        "interval_scope": "Conditional within-family credible intervals over the declared finite prior grid; not uncertainty across search seeds or independent battery cells.",
    }
    save_json(run_dir / "parameter_learning_diagnostics.json", result)
    report_path = run_dir / "report.md"
    if report_path.exists():
        with report_path.open("a", encoding="utf-8") as output:
            output.write("\n## Internal functional-parameter learning\n\n")
            output.write("The four functional families infer their declared onset/zero voltages, rate scales, charge threshold and memory time together with calibration and discrepancy. Predictions and model evidence integrate the full within-family posterior on the declared prior grid.\n\n")
            output.write("- `functional_parameter_history.csv`: per-round means, medians, 95% credible intervals, prior bounds and boundary mass.\n")
            output.write("- `calibration_parameter_history.csv`: calibration and discrepancy summaries marginalized over functional parameters.\n")
            output.write("- `parameter_resolution_history.csv`: effective sample size and dominant-node diagnostics.\n")
            output.write("- `functional_parameter_phase_summary.csv` and `figures/parameters/prior_initial_final.png`: prior, initialized and latest means, medians and intervals in declared prior coordinates.\n")
            output.write("- `figures/parameters`: separate campaign trajectories; no pooling of seed-specific credible intervals.\n\n")
            output.write("Finite-grid resolution warnings should be reviewed alongside predictive adequacy. The frozen manuscript transfer and fixed-memory ablation remain historical diagnostics, not tests of all newly learned parameter values.\n")
    return result


def _parameter_phase_comparison(parameters, folder, run_dir):
    """Show initialization learning without compressing adaptive zoom plots."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = []
    if len(parameters):
        for (campaign, hypothesis, parameter), path in parameters.groupby(['campaign', 'hypothesis', 'parameter'], sort=False):
            path = path.sort_values('generation')
            prior = path[path.generation < 0]
            initial = path[path.generation == 0]
            observed = path[path.generation >= 0]
            if not len(prior) or not len(initial) or not len(observed):
                continue
            for phase, position, source in [('Prior', 0, prior.iloc[-1]), ('Initialization', 1, initial.iloc[0]),
                                             ('Latest', 2, observed.iloc[-1])]:
                item = source.to_dict()
                item.update(phase=phase, phase_index=position)
                low, high = float(source.prior_low), float(source.prior_high)
                logarithmic = str(source.prior_distribution).lower().startswith('log')
                for key in ['mean', 'median', 'low95', 'high95']:
                    value = float(source[key])
                    item['prior_coordinate_' + key] = ((np.log(value)-np.log(low))/(np.log(high)-np.log(low))
                                                       if logarithmic else (value-low)/(high-low))
                rows.append(item)
    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / 'functional_parameter_phase_summary.csv', index=False)
    if not len(frame):
        return []
    grammar_colors = {'hold': '#2868A2', 'ramp': '#D77B1F', 'lagrange': '#13846E', 'fourier': '#8057A7'}
    seeds = list(dict.fromkeys(frame.seed)) if 'seed' in frame else []
    styles = ['-', '--', ':', '-.']
    seed_styles = {seed: styles[j % len(styles)] for j, seed in enumerate(seeds)}
    pairs = list(dict.fromkeys(zip(frame.hypothesis, frame.parameter)))
    columns = min(3, len(pairs)); count = int(np.ceil(len(pairs)/columns))
    with plt.rc_context({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'}):
        fig, axes = plt.subplots(count, columns, figsize=(4.5*columns, 3.0*count+1.0), squeeze=False)
        for ax, (hypothesis, parameter) in zip(axes.flat, pairs):
            part = frame[(frame.hypothesis == hypothesis) & (frame.parameter == parameter)]
            for campaign, values in part.groupby('campaign', sort=False):
                values = values.sort_values('phase_index')
                grammar = str(values.grammar.iloc[0]) if 'grammar' in values else campaign.split('_seed')[0]
                seed = values.seed.iloc[0] if 'seed' in values else None
                color = grammar_colors.get(grammar, '#555555')
                x = values.phase_index.to_numpy(float)
                ax.fill_between(x, values.prior_coordinate_low95.to_numpy(float), values.prior_coordinate_high95.to_numpy(float),
                                color=color, alpha=.045)
                ax.plot(x, values.prior_coordinate_mean.to_numpy(float), color=color, ls=seed_styles.get(seed, '-'), lw=1.1, marker='o', ms=3)
                ax.plot(x, values.prior_coordinate_median.to_numpy(float), color=color, ls='None', marker='D', mfc='white', ms=3)
            ax.set(title=HYPOTHESIS_LABELS.get(hypothesis, hypothesis)+': '+PARAMETER_LABELS.get(parameter, parameter),
                   xticks=[0, 1, 2], xticklabels=['Prior', 'Initialized', 'Latest'], ylim=(-.03, 1.03),
                   yticks=[0, .5, 1], ylabel='Declared prior coordinate')
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(pairs):]:
            ax.axis('off')
        grammars = list(dict.fromkeys(frame.grammar)) if 'grammar' in frame else []
        handles = [Line2D([0], [0], color=grammar_colors.get(g, '#555555'), label=str(g).title()) for g in grammars]
        handles += [Line2D([0], [0], color='#555555', ls=seed_styles[s], label='Seed '+str(int(s)) if pd.notna(s) else 'Seed unknown') for s in seeds]
        handles += [Line2D([0], [0], color='#555555', marker='o', ls='None', label='Mean position'),
                    Line2D([0], [0], color='#555555', marker='D', mfc='white', ls='None', label='Median position')]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .035), ncol=min(5, max(1, len(handles))), frameon=False, fontsize=8)
        fig.suptitle('Parameter learning from the prior through initialization to the latest generation\nCampaign summaries stay separate; shaded bands are conditional 95% intervals', fontsize=12)
        fig.text(.5, .012, 'Physical mean/median/interval positions are transformed to the declared prior coordinate; log priors use log coordinates. Adaptive zoom plots are separate.', ha='center', fontsize=7.2)
        fig.tight_layout(rect=[0, .12 if len(handles)>5 else .09, 1, .94])
        fig.savefig(folder / 'prior_initial_final.png', dpi=150); plt.close(fig)
    return ['prior_initial_final.png']


def _grouped_parameter_figures(parameters, calibration, folder):
    """Default gallery: every parameter, with grammar curves kept separate."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    grammar_colors = {"hold": "#2868A2", "ramp": "#D77B1F", "lagrange": "#13846E", "fourier": "#8057A7"}
    grammar_markers = {"hold": "o", "ramp": "s", "lagrange": "^", "fourier": "D"}
    grammar_order = ["hold", "ramp", "lagrange", "fourier"]
    figures = []
    if not len(parameters) or not {"seed", "policy", "grammar"}.issubset(parameters.columns):
        return figures
    observed = parameters[parameters["generation"] >= 0]
    for (policy, seed), group in observed.groupby(["policy", "seed"], dropna=False):
        seed_label = str(int(seed)) if pd.notna(seed) else "unknown"
        grammars = [g for g in grammar_order if g in set(group.grammar)]
        handles = [Line2D([0], [0], color=grammar_colors[g], marker=grammar_markers[g],
                          lw=1.7, markersize=5, label=g.title()) for g in grammars]
        prefix = str(policy) + "_seed" + seed_label
        for hypothesis in NAMES:
            part = group[group.hypothesis == hypothesis]
            names = list(dict.fromkeys(part.parameter))
            if not names:
                continue
            columns = min(3, len(names)); columns = 2 if len(names) == 4 else columns
            rows = int(np.ceil(len(names) / columns))
            fig, axes = plt.subplots(rows, columns, figsize=(5.0 * columns, 3.5 * rows + 1.25), squeeze=False)
            for ax, name in zip(axes.flat, names):
                values = part[part.parameter == name]
                for grammar in grammars:
                    d = values[values.grammar == grammar].sort_values("generation")
                    x = d.generation.to_numpy(float)
                    color = grammar_colors[grammar]
                    ax.plot(x, d["mean"].to_numpy(float), color=color, lw=1.65,
                            drawstyle="steps-post", marker=grammar_markers[grammar] if len(x) <= 20 else None,
                            markersize=3.8)
                    ax.plot(x, d["median"].to_numpy(float), color=color, lw=.85,
                            linestyle="--", drawstyle="steps-post", alpha=.8)
                    ax.fill_between(x, d.low95.to_numpy(float), d.high95.to_numpy(float),
                                    color=color, alpha=.08, step="post")
                unit = str(values.unit.iloc[0] or "")
                label = "Rate scale (V/A convention)" if len(unit) > 28 else unit
                ax.set(title=PARAMETER_LABELS.get(name, str(name)), ylabel=label or "Parameter value",
                       xlabel="Experimental generation\n(one evaluated waveform)")
                distribution = str(values.prior_distribution.iloc[0]).lower()
                if distribution.startswith("log") and (values.low95 > 0).all():
                    ax.set_yscale("log")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True)); ax.grid(alpha=.2)
            for ax in list(axes.flat)[len(names):]:
                ax.axis("off")
            fig.suptitle(HYPOTHESIS_LABELS[hypothesis] + ": evolution of functional parameters\n" + str(policy) + ", search seed " + seed_label,
                         fontsize=13, y=.98)
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .89 if rows == 1 else .915),
                       ncol=max(1, len(grammars)), frameon=False, fontsize=10)
            fig.text(.5, .015, "Solid: means. Dashed: medians. Bands: conditional 95%. Generation 0 follows shared initialization. Inner-GA state is frozen.", ha="center", fontsize=7.5)
            fig.tight_layout(rect=[0, .055, 1, .81 if rows == 1 else .87])
            name = prefix + "_" + hypothesis + "_functional_parameters.png"
            fig.savefig(folder / name, dpi=160); plt.close(fig); figures.append(name)
        cgroup = calibration[(calibration.policy == policy) & (calibration.seed == seed) & (calibration.generation >= 0)]
        if len(cgroup):
            fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), squeeze=False)
            for h, hypothesis in enumerate(NAMES):
                for grammar in grammars:
                    d = cgroup[(cgroup.hypothesis == hypothesis) & (cgroup.grammar == grammar)].sort_values("generation")
                    x = d.generation.to_numpy(float); color = grammar_colors[grammar]
                    axes[0, h].plot(x, d.mean_positive_slope.to_numpy(float), color=color, lw=1.6, drawstyle="steps-post")
                    axes[0, h].fill_between(x, d.slope_low95.to_numpy(float), d.slope_high95.to_numpy(float), color=color, alpha=.08, step="post")
                    variance = pd.to_numeric(d.mean_discrepancy_variance, errors="coerce").to_numpy(float)
                    if np.isfinite(variance).any():
                        axes[1, h].plot(x, variance, color=color, lw=1.6, drawstyle="steps-post")
                        lo = pd.to_numeric(d.variance_low95, errors="coerce").to_numpy(float)
                        hi = pd.to_numeric(d.variance_high95, errors="coerce").to_numpy(float)
                        if np.isfinite(lo).all() and np.isfinite(hi).all():
                            axes[1, h].fill_between(x, lo, hi, color=color, alpha=.08, step="post")
                axes[0, h].set(title=HYPOTHESIS_LABELS[hypothesis], ylabel="Calibration slope")
                axes[1, h].set(yscale="log", ylabel="Discrepancy variance",
                               xlabel="Experimental generation\n(one evaluated waveform)")
                for ax in axes[:, h]:
                    ax.grid(alpha=.2); ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            fig.suptitle("Calibration and discrepancy after marginalizing functional parameters\n" + str(policy) + ", search seed " + seed_label, fontsize=13)
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .90), ncol=max(1, len(grammars)), frameon=False)
            fig.text(.5, .01, "Shading: conditional 95% credible intervals. Discrepancy variance is on the log(1 + D / 1 mAh) response scale; its intervals use posterior-mixture samples.", ha="center", fontsize=8)
            fig.tight_layout(rect=[0, .045, 1, .85])
            name = prefix + "_calibration_parameters.png"
            fig.savefig(folder / name, dpi=160); plt.close(fig); figures.append(name)
    return figures


def manuscript_diagnostics(journal, cfg):
    """Frozen equation transfer and F1 ablation; neither feeds acquisition.

    Prefix rows from the same trajectory are descriptive correlated checks,
    never independent likelihood observations. Scores are computed on reserved
    held-out programs only; full curves also visualize the selected probes.
    """
    import matplotlib.pyplot as plt
    from scipy.integrate import cumulative_trapezoid
    from ah_features import manuscript_rates
    run_dir = journal.run_dir
    frozen_rows, prefix_rows, ablations, prequential = [], [], {}, []
    for campaign in sorted({r["campaign"] for r in journal.records}):
        rows = [r for r in journal.records if r["campaign"] == campaign]
        training = _unique_program_rows([r for r in rows if r.get("used_for_learning") and r.get("eligible_damage")])
        heldout = _unique_program_rows([r for r in rows if r.get("stage") == "heldout" and r.get("eligible_damage")])
        ablations[campaign] = memory_ablation_check(training, heldout, cfg)
        ablations[campaign]["v5_scope"] = "Historical fixed-parameter F1/F2 calibration diagnostic only; does not compare the newly learned onset/tau family against a parameter-matched instantaneous family and never feeds acquisition."
        for name in ["c042", "c008", "charge_gated", "memory", "net_charge"]:
            pairs = [(float(r["gross_observation_mAh"]), float(r["frozen_predictions_mAh"][name]))
                     for r in heldout if name in r.get("frozen_predictions_mAh", {})]
            metric = {"campaign": campaign, "equation": name, "n": len(pairs),
                      "evaluation": "frozen coefficients at planned readout; no calibration on new responses"}
            if pairs:
                actual, pred = np.asarray(pairs).T
                metric.update(rmse_mAh=float(np.sqrt(np.mean((actual-pred)**2))),
                              mae_mAh=float(np.mean(abs(actual-pred))),
                              bias_mAh=float(np.mean(pred-actual)))
            frozen_rows.append(metric)
        for at in cfg["experiment"]["readout_times_s"]:
            prefixes = [p for r in heldout for p in r.get("prefix_diagnostics", [])
                        if abs(float(p["observation_time_s"])-float(at)) < 1e-8]
            for name in ["c042", "c008", "charge_gated", "memory", "net_charge"]:
                pairs = [(float(p["gross_observation_mAh"]), float(p["frozen_predictions_mAh"][name])) for p in prefixes]
                if pairs:
                    actual, pred = np.asarray(pairs).T
                    prefix_rows.append({"campaign": campaign, "observation_time_s": at,
                        "equation": name, "n_unique_waveforms": len(pairs),
                        "rmse_mAh": float(np.sqrt(np.mean((actual-pred)**2))),
                        "role": "correlated heldout prefix diagnostics, not independent evidence rows"})
        for row in rows:
            logs = row.get("pre_update_log_predictive", [])
            for name, value in zip(NAMES, logs):
                prequential.append({"campaign": campaign, "candidate_id": row["candidate_id"],
                    "stage": row["stage"], "round": row["round"], "hypothesis": name,
                    "log_predictive_density_before_update": value,
                    "observation_time_s": row["observation_time_s"],
                    "conditioning": "measured electrical prefix, parameters frozen before response update"})
    pd.DataFrame(frozen_rows).to_csv(run_dir / "frozen_equation_metrics.csv", index=False)
    pd.DataFrame(prefix_rows).to_csv(run_dir / "prefix_transfer_metrics.csv", index=False)
    pd.DataFrame(prequential).to_csv(run_dir / "prequential_scores.csv", index=False)
    save_json(run_dir / "memory_ablation.json", ablations)
    chosen = [r for r in journal.records if r.get("stage") == "active" and r.get("trace_path")][-4:]
    if chosen:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
        for ax, record in zip(axes.flat, chosen):
            with np.load(run_dir / record["trace_path"], allow_pickle=False) as z:
                t = z["t_s"]
                r042, r008 = manuscript_rates(z["V_V"], z["I_A"])
                ax.plot(t, z["gross_mAh"]-z["gross_mAh"][0], color="black", label="PyBaMM gross")
                ax.plot(t, cumulative_trapezoid(r042, t, initial=0.)/3.6, label="Frozen C042")
                ax.plot(t, cumulative_trapezoid(r008, t, initial=0.)/3.6, label="Frozen C008")
                ax.axvline(record["observation_time_s"], color="#777777", ls=":", label="Planned readout")
            ax.set(title=record["candidate_id"], xlabel="Elapsed time [s]", ylabel="Gross deposition [mAh]")
            ax.grid(alpha=.2); ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(chosen):]:
            ax.axis("off")
        fig.suptitle("Selected experiments: frozen equation transfer through time")
        fig.tight_layout(); fig.savefig(run_dir / "figures/gross_deposition_trajectories.png", dpi=160); plt.close(fig)
    return {"memory_ablation": ablations, "frozen_metrics": frozen_rows}



def write_progress(journal, cfg):
    """Small checkpoint figures from already learned states; no model fitting.

    Every line is a separate campaign. Means and credible intervals are never
    pooled across seeds. This helper is also safe before the first observation.
    """
    run_dir = journal.run_dir
    latest = {}
    for row in journal.history:
        campaign = row["campaign"]
        if campaign not in latest or int(row["round"]) > int(latest[campaign]["round"]):
            latest[campaign] = row
    progress = {
        "profile": cfg["profile"], "status": journal.manifest.get("status"),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "physical_attempts": journal.manifest.get("physical_attempts_total", journal.manifest.get("actual_simulator_calls", 0)),
        "wall_seconds": journal.manifest.get("wall_seconds", 0.),
        "campaigns": [{"campaign": campaign, "generation": int(row["round"]),
                       "n_learning": row.get("n_learning", 0),
                       "scientific_probabilities": dict(zip(NAMES, row["weights"])),
                       "design_weights": dict(zip(NAMES, row["design_weights"]))}
                      for campaign, row in sorted(latest.items())],
        "figures": [],
        "scope": "Current learned states only; held-out outcomes never update these posteriors.",
    }
    rows = [row for row in journal.history if int(row["round"]) >= 0]
    if not rows:
        save_json(run_dir / "progress.json", progress)
        return progress
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.style.use('default')
    meta = {record["campaign"]: {"grammar": record.get("campaign_grammar", record.get("grammar")),
                                 "seed": record.get("seed")} for record in journal.records}
    campaigns = sorted({row["campaign"] for row in rows})
    family_colors = {"hold": "#2868A2", "ramp": "#D77B1F", "lagrange": "#13846E", "fourier": "#8057A7"}
    seed_styles = {seed: style for seed, style in zip(cfg["seeds"], ("-", "--", ":"))}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey=True)
    for index, name in enumerate(NAMES):
        for campaign in campaigns:
            values = sorted((row for row in rows if row["campaign"] == campaign), key=lambda row: row["round"])
            description = meta.get(campaign, {})
            family = description.get("grammar", campaign.split("_seed")[0])
            seed = description.get("seed", cfg["seeds"][0])
            color, style = family_colors.get(family, "#555555"), seed_styles.get(seed, "-")
            x = [row["round"] for row in values]
            for axis, key in zip(axes[:, index], ("weights", "design_weights")):
                axis.plot(x, [row[key][index] for row in values], color=color, ls=style, lw=1.2,
                          label=f"{family}, seed {seed}")
        axes[0, index].set_title(HYPOTHESIS_LABELS[name])
        axes[0, index].set_ylabel("Scientific probability")
        axes[1, index].set(xlabel="Experimental generation", ylabel="Design weight", ylim=(-.02, 1.02))
        for axis in axes[:, index]:
            axis.grid(alpha=.2); axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle("V7 progress: hypothesis support and epsilon-mixture design attention")
    fig.tight_layout(rect=[0, .11, 1, .95])
    probability_name = "figures/progress_probabilities.png"
    fig.savefig(run_dir / probability_name, dpi=130); plt.close(fig)
    progress["figures"].append(probability_name)
    parameters = []
    for row in rows:
        for model in row.get("models", []):
            for parameter in model.get("functional_parameters", []):
                interval = parameter["credible_interval_95"]
                parameters.append({"campaign": row["campaign"], "generation": row["round"],
                                   "hypothesis": model["hypothesis"], "parameter": parameter["name"],
                                   "mean": parameter["mean"], "median": parameter.get("median", parameter["mean"]),
                                   "low95": interval[0], "high95": interval[1],
                                   "unit": parameter.get("unit", ""),
                                   "prior_distribution": parameter.get("prior_distribution", "uniform"),
                                   **meta.get(row["campaign"], {})})
    frame = pd.DataFrame(parameters)
    frame.to_csv(run_dir / "progress_parameter_history.csv", index=False)
    if len(frame):
        pairs = list(dict.fromkeys(zip(frame.hypothesis, frame.parameter)))
        columns = min(3, len(pairs)); count = int(np.ceil(len(pairs) / columns))
        fig, axes = plt.subplots(count, columns, figsize=(4.7 * columns, 3.0 * count), squeeze=False)
        for axis, (hypothesis, name) in zip(axes.flat, pairs):
            part = frame[(frame.hypothesis == hypothesis) & (frame.parameter == name)]
            for campaign, values in part.groupby("campaign"):
                values = values.sort_values("generation")
                description = meta.get(campaign, {})
                family = description.get("grammar", campaign.split("_seed")[0])
                seed = description.get("seed", cfg["seeds"][0])
                axis.plot(values.generation, values["mean"], color=family_colors.get(family, "#555555"),
                          ls=seed_styles.get(seed, "-"), lw=1.15, drawstyle="steps-post")
                axis.plot(values.generation, values["median"], color=family_colors.get(family, "#555555"),
                          ls="None", marker=".", ms=3, alpha=.8)
                axis.fill_between(values.generation.to_numpy(float), values.low95.to_numpy(float), values.high95.to_numpy(float),
                                  color=family_colors.get(family, "#555555"), alpha=.035, step="post")
            unit = str(part.unit.iloc[0] or "")
            axis.set(title=HYPOTHESIS_LABELS[hypothesis] + ": " + PARAMETER_LABELS.get(name, name),
                     xlabel="Experimental generation", ylabel="Rate scale" if len(unit) > 28 else unit)
            if str(part.prior_distribution.iloc[0]).startswith("log") and (part["mean"] > 0).all():
                axis.set_yscale("log")
            axis.grid(alpha=.2); axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for axis in list(axes.flat)[len(pairs):]:
            axis.axis("off")
        fig.suptitle("V7 progress: learned parameters\nLines: means; dots: medians; bands: conditional 95% intervals. Campaigns remain separate.")
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
        fig.tight_layout(rect=[0, .075, 1, .94])
        parameter_name = "figures/progress_parameters.png"
        fig.savefig(run_dir / parameter_name, dpi=130); plt.close(fig)
        progress["figures"].append(parameter_name)
    from ah_v3_reports import decision_history
    decisions = decision_history(journal, cfg)
    component_keys = ['expected_hypothesis_information_nats', 'weighted_expected_parameter_information_nats',
                      'expected_combined_design_information_nats']
    if len(decisions) and all(key in decisions for key in component_keys):
        decisions.to_csv(run_dir / 'progress_acquisition_decomposition.csv', index=False)
        with plt.rc_context({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'}):
            fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
            for campaign, values in decisions.groupby('campaign'):
                values = values.sort_values('round')
                family = str(values.grammar.iloc[0]); seed = values.seed.iloc[0]
                for axis, key in zip(axes, component_keys):
                    axis.plot(values['round'], values[key], color=family_colors.get(family, '#555555'),
                              ls=seed_styles.get(seed, '-'), lw=1.2, label=f'{family}, seed {seed}')
            for axis, label in zip(axes, ['Hypothesis information', 'Weighted parameter information', 'Combined information']):
                axis.set(ylabel=label+' [nats]'); axis.grid(alpha=.2)
                axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            axes[-1].set_xlabel('Experimental generation')
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7, frameon=False)
            fig.suptitle('V7 selected-experiment information decomposition\nBefore the eligibility multiplier; scores averaged over joint DKL draws')
            fig.tight_layout(rect=[0, .10, 1, .93])
            name = 'figures/progress_acquisition_decomposition.png'
            fig.savefig(run_dir / name, dpi=130); plt.close(fig)
        progress['figures'].append(name)
        progress['acquisition_components'] = 'progress_acquisition_decomposition.csv'
        progress['acquisition_scope'] = 'Prospective scores of actual selected programs; parameter information is lambda-weighted, model posterior inference is unchanged.'
    save_json(run_dir / "progress.json", progress)
    return progress


def make_results_zip(run_dir):
    run_dir = Path(run_dir)
    archive = run_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.rglob("*")):
            if p.is_file() and not p.is_symlink() and p.name not in {".github_blob_cache.json", ".github_committed_index.json"} and p.suffix not in {".tmp", ".pyc"}:
                z.write(p, (Path(run_dir.name) / p.relative_to(run_dir)).as_posix())
    return archive
