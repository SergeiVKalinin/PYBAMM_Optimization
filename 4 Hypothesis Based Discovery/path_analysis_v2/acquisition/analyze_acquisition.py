"""Replay recorded LIGHT candidate scores without running physical experiments.

All counterfactuals condition on the *same recorded candidate pool*, fitted
response model, model-conditional likelihoods, and data available at that round.
They are not counterfactual GA campaigns or experimental outcomes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

# Repository layout: <discovery>/path_analysis_v2/acquisition/this_script.py
# The archive extracts alongside path_analysis_v2, inside validation_v2/.
DEFAULT_RUN = Path(__file__).resolve().parents[2] / "validation_v2" / "LIGHT_validation_results"
RUN = DEFAULT_RUN
OUT = Path(__file__).resolve().parent


def read_jsonl(name):
    return [json.loads(line) for line in (RUN / name).read_text().splitlines() if line]


def dump_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def ranking(rows, scores, valid, tolerance):
    eligible = [i for i, row in enumerate(rows) if row["eligible_new_evaluation"]]
    def key(i):
        if scores[i] <= tolerance:
            return (0., float(valid[i]) * rows[i]["novelty"])
        return (float(scores[i]), rows[i]["novelty"])
    order = sorted(eligible, key=key, reverse=True)
    return order, {i: j+1 for j, i in enumerate(order)}


def scenario(bank, draws, valid, seed, n_samples, weights=None, focus=None):
    local = copy.deepcopy(bank)
    if weights is not None:
        local.weights = np.asarray(weights, dtype=float)
        local.weights /= local.weights.sum()
        local.log_weights = np.log(local.weights)
    info = local.information_gain(draws.reshape(-1, 4), np.random.default_rng(seed),
                                  n_samples=n_samples, focus=focus)
    info = np.maximum(info.reshape(len(draws), -1).mean(axis=1), 0.)
    return info, valid * info


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN,
                        help="Extracted frozen LIGHT run (default: sibling validation_v2/LIGHT_validation_results)")
    args = parser.parse_args()
    RUN = args.run_dir.expanduser().resolve()
    required = ["config.json", "evaluations.jsonl", "proposals.jsonl", "planned_experiments.jsonl",
                "source_code/ah_search.py", "source_code/ah_hypotheses.py"]
    missing = [name for name in required if not (RUN / name).is_file()]
    if missing:
        parser.error("Frozen run is incomplete or not extracted at " + str(RUN)
                     + "; missing: " + ", ".join(missing)
                     + ". Extract validation_v2/LIGHT_validation_results.zip or use --run-dir.")
    sys.path.insert(0, str(RUN / "source_code"))
    from ah_hypotheses import HypothesisBank
    from ah_search import fit_response_dkl, search_config, _unique_records
    cfg = json.loads((RUN / "config.json").read_text())
    s = search_config(cfg)
    evaluations = read_jsonl("evaluations.jsonl")
    proposals = read_jsonl("proposals.jsonl")
    planned = read_jsonl("planned_experiments.jsonl")
    summary, table = [], []
    for round_index in sorted({r["round"] for r in proposals}):
        started = time.monotonic()
        rows = [r for r in proposals if r["round"] == round_index]
        campaign, seed = rows[0]["campaign"], int(rows[0]["seed"])
        training = _unique_records([r for r in evaluations
            if r["campaign"] == campaign and r["stage"] != "heldout" and r["round"] < round_index])
        good = [r for r in training if r["eligible_damage"]]
        bank = HypothesisBank(cfg).fit(np.asarray([r["features"] for r in good]),
                                      np.asarray([r["outcome_y"] for r in good]))
        plan = next(r for r in planned if r["campaign"] == campaign
                    and r["stage"] == "active" and r["round"] == round_index)
        weight_error = float(np.max(np.abs(bank.weights - plan["hypothesis_state_before_simulation"]["weights"])))
        response = fit_response_dkl(training, cfg, seed + 1009*round_index)
        programs = [r["protocol"] for r in rows]
        mean, std = response.predict(programs)
        valid = response.valid_probability(programs)
        score_seed = seed + 500003*round_index + 29
        draws = response.sample_features(programs, int(s["response_draws"]),
                                         np.random.default_rng(score_seed+17))
        scenarios = {}
        scenarios["actual_global"] = scenario(bank, draws, valid, score_seed, s["info_samples"])
        scenarios["equal_weight_global"] = scenario(bank, draws, valid, score_seed, s["info_samples"],
                                                    weights=np.repeat(.25, 4))
        for name in bank.names:
            scenarios["focus_"+name] = scenario(bank, draws, valid, score_seed, s["info_samples"], focus=name)
        errors = {
            "hypothesis_weight_max_abs_error": weight_error,
            "predicted_mean_max_abs_error": float(np.max(np.abs(mean - [r["predicted_features"] for r in rows]))),
            "predicted_std_max_abs_error": float(np.max(np.abs(std - [r["predicted_feature_std"] for r in rows]))),
            "predicted_validity_max_abs_error": float(np.max(np.abs(valid - [r["predicted_validity"] for r in rows]))),
            "expected_information_max_abs_error": float(np.max(np.abs(scenarios["actual_global"][0] - [r["expected_information_nats"] for r in rows]))),
            "acquisition_max_abs_error": float(np.max(np.abs(scenarios["actual_global"][1] - [r["acquisition"] for r in rows]))),
        }
        if max(errors.values()) > 1e-8:
            raise RuntimeError(f"Round {round_index} deterministic replay mismatch: {errors}")
        selected = next(i for i, r in enumerate(rows) if r["selected"])
        logged_acq = np.asarray([r["acquisition"] for r in rows])
        logged_valid = np.asarray([r["predicted_validity"] for r in rows])
        order, actual_ranks = ranking(rows, logged_acq, logged_valid, s["information_tie_tolerance"])
        assert order[0] == selected
        info_order = sorted(order, key=lambda i: rows[i]["expected_information_nats"], reverse=True)
        validity_order = sorted(order, key=lambda i: rows[i]["predicted_validity"], reverse=True)
        rankings = {}
        scenario_summary = {}
        for name, (information, acquisition) in scenarios.items():
            cf_order, cf_rank = ranking(rows, acquisition, valid, s["information_tie_tolerance"])
            rankings[name] = cf_rank
            winner = cf_order[0]
            scenario_summary[name] = {
                "winner_candidate_id": rows[winner]["candidate_id"],
                "winner_protocol": rows[winner]["protocol"],
                "winner_readout_s": rows[winner]["observation_time_s"],
                "winner_is_logged_selection": winner == selected,
                "winner_actual_rank": actual_ranks[winner],
                "winner_expected_information_nats": float(information[winner]),
                "winner_acquisition": float(acquisition[winner]),
                "winner_predicted_validity": float(valid[winner]),
                "actual_selection_scenario_rank": cf_rank[selected],
                "actual_selection_expected_information_nats": float(information[selected]),
                "actual_selection_acquisition": float(acquisition[selected]),
                "winner_forecast_feature_mean": mean[winner].tolist(),
                "winner_forecast_feature_std": std[winner].tolist(),
            }
        for i, row in enumerate(rows):
            out = {k: row[k] for k in ["round", "candidate_id", "ga_generation", "operator",
                "observation_time_s", "selected", "eligible_new_evaluation", "novelty", "predicted_validity",
                "expected_information_nats", "acquisition", "physical_program_key", "observation_key"]}
            for name, (information, acquisition) in scenarios.items():
                out[name+"_rank"] = rankings[name].get(i)
                out[name+"_information_nats"] = float(information[i])
                out[name+"_acquisition"] = float(acquisition[i])
            table.append(out)
        actual = rows[selected]
        summary.append({
            "round": round_index, "campaign": campaign, "training_programs": len(training),
            "eligible_training_programs": len(good), "candidate_count": len(rows),
            "eligible_candidate_count": len(order), "hypothesis_names": bank.names,
            "hypothesis_weights_before": bank.weights.tolist(),
            "score_seed": score_seed, "response_seed": score_seed+17,
            "dkl_fit_seed": seed+1009*round_index,
            "response_draws": int(s["response_draws"]), "information_samples": int(s["info_samples"]),
            "replay_error": errors,
            "selected": {k: actual[k] for k in ["candidate_id", "protocol", "observation_time_s", "ga_generation",
                "operator", "parents", "acquisition", "expected_information_nats", "predicted_validity",
                "predicted_features", "predicted_feature_std", "novelty", "selection_reason"]},
            "selected_exact_rank": actual_ranks[selected],
            "selected_information_only_rank": info_order.index(selected)+1,
            "selected_validity_only_rank": validity_order.index(selected)+1,
            "runner_up_acquisition": float(logged_acq[order[1]]),
            "acquisition_margin_to_runner_up": float(logged_acq[selected] - logged_acq[order[1]]),
            "scenarios": scenario_summary,
        })
        # Preserve the recovered four draws so independent diagnostics can inspect
        # or rescore them without refitting. These are forecasts, never observations.
        np.savez_compressed(OUT / f"replayed_forecasts_round{round_index:03d}.npz",
            candidate_ids=np.asarray([r["candidate_id"] for r in rows]), feature_draws=draws,
            feature_mean=mean, feature_std=std, predicted_validity=valid)
        print(json.dumps({"round": round_index, "seconds": round(time.monotonic()-started, 2),
            "maximum_replay_error": max(errors.values()),
            "selected": actual["candidate_id"],
            "equal_weight_winner": scenario_summary["equal_weight_global"]["winner_candidate_id"],
            "actual_rank_under_equal_weights": scenario_summary["equal_weight_global"]["actual_selection_scenario_rank"]}), flush=True)
    result = {
        "run": str(RUN), "frozen_source": str(RUN/"source_code"),
        "description": "Deterministic replay verified against all 822 logged candidate forecasts and scores.",
        "scientific_status": "Retrospective acquisition audit; no new physical simulations or scientific observations.",
        "counterfactual_scope": "Same recorded per-round candidate pool and same model-conditional posteriors, DKL forecast, validity and data prefix. Equal weights replace only acquisition belief weights; one-versus-rest focus changes attention only. These do not rerun GA evolution and do not establish better experiment performance.",
        "numerical_scope": "Original LIGHT Monte Carlo settings: four response draws and approximately 48 mixture draws, with at least four draws per non-negligible model. Counterfactual scores are Monte Carlo estimates, not exact mutual information.",
        "rounds": summary,
    }
    dump_json("acquisition_audit.json", result)
    with (OUT / "candidate_score_comparisons.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)


if __name__ == "__main__":
    main()
