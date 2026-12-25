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
            self.manifest = {"schema_version": config.get("schema_version", "active-hypotheses-3.0"), "run_id": self.run_dir.name,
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

    sample_count = 2048 if cfg["profile"] == "FULL" else 1024
    interval_level = .90
    result = {
        "scope": "Held out from each campaign's fitted hypotheses; not independent cell-population replicates",
        "outcome_units": "y = log1p(gross deposition at planned readout [mAh] / damage_scale_mAh)",
        "conditioning": "Measured waveform features; hypothesis parameters frozen at the end of adaptive learning",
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
        F_train = np.asarray([r["features"] for r in training], float).reshape(-1, 4)
        y_train = np.asarray([r["outcome_y"] for r in training], float)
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
            F = np.asarray([r["features"] for r in heldout], float)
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
                          "interpretation": "Conditional on full-probe validity. Only all-current charge-gated exposure can be known; joint V/I and memory remain forecast quantities."}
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
            realized_key = "realized_information_nats" if cfg["search"].get("focus", "global") == "global" else "realized_target_information_nats"
            axes[1].plot([r["round"] for r in sub], [r.get(realized_key, np.nan) for r in sub], "o-", label=campaign)
        focus_label = cfg["search"].get("focus", "global")
        axes[0].set(ylabel="Design-weight information × validity [nats]", title=f"Design utility and scientific update (different quantities): {focus_label}")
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
        ax.set_title("Functional correlations across unique observed programs")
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
        if any(r.get("selection_reason") == "coverage_tie_no_hypothesis_information" for r in sub): diagnostics.append("some selections had negligible estimated model information")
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
            "screen_note": "Declared engineering adequacy screen, not a formal truth or microscopic-causality test. Memory requires its separate F1 comparison.",
            "reused_deterministic_evaluations": sum(bool(r.get("cache_hit")) for r in sub),
            "damage_range_mAh": [min([r["gross_observation_mAh"] for r in data], default=0.), max([r["gross_observation_mAh"] for r in data], default=0.)],
            "interpretation": "Relative support among four approximate waveform laws; assess held-out predictive adequacy before any scientific conclusion.",
            "diagnostics": diagnostics})
    manuscript_checks = manuscript_diagnostics(journal, cfg)
    summary = {"campaigns": summaries, "damage_outcome": "gross deposition at prescheduled observation time [mAh]",
               "transform": "log1p(gross_observation_mAh / damage_scale_mAh)",
               "physics": "DFN/OKane2022; isothermal; partially reversible plating; deterministic cell parameters",
               "uncertainty": "Bayesian calibration/discrepancy and conditional DKL response uncertainty, not measured cell-population failure probability",
               "heldout_eligible_rows": len(heldout),
               "unique_heldout_physical_programs": len(_unique_program_rows(heldout)),
               "heldout_adequacy_file": "adequacy.json",
               "dkl_response_metrics_file": "dkl_response_metrics.csv",
               "validity_metrics_file": "validity_metrics.json",
               "frozen_transfer_metrics_file": "frozen_equation_metrics.csv",
               "memory_ablation_file": "memory_ablation.json",
               "planned_observations_file": "planned_experiments.jsonl",
               "scientific_contract": "Four recalibrated causal cumulative scores; printed manuscript equations are separately frozen diagnostics. All models may be inadequate.",
               "replication_note": "Separate search seeds and cached deterministic programs are not independent cell-population replicates."}
    from ah_v3_reports import extended_report
    summary["v3_diagnostics"] = extended_report(journal, cfg, summary)
    save_json(run_dir / "summary.json", summary)
    return summary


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


def make_results_zip(run_dir):
    run_dir = Path(run_dir)
    archive = run_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.rglob("*")):
            if p.is_file() and not p.is_symlink() and p.name != ".github_blob_cache.json" and p.suffix not in {".tmp", ".pyc"}:
                z.write(p, (Path(run_dir.name) / p.relative_to(run_dir)).as_posix())
    return archive

