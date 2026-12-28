"""Elapsed-budget and balanced-scheduling tests with deterministic physical stubs."""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ah_run as run
from ah_reporting import read_jsonl
from test_run_contract import Harness, config, source_dir


def test_round_robin_time_stop_freezes_all_campaigns_before_reserved_tests(tmp_path, monkeypatch):
    cfg = config()
    cfg["grammars"] = ["hold", "ramp", "lagrange", "fourier"]
    cfg["seeds"] = [42, 123]
    cfg["search"].update(rounds=5, heldout_size=16)
    cfg["runtime"].update(budget_seconds=100, finalization_reserve_seconds=10)
    folder = tmp_path / "time_limited"
    source = source_dir(tmp_path)
    harness = Harness(monkeypatch, folder, cfg)
    clock = {"seconds": 0.}
    evaluate = harness.evaluate

    def advance(program, context, cid):
        result = evaluate(program, context, cid)
        if "_round" in cid:
            clock["seconds"] += 10.
        return result

    monkeypatch.setattr(run, "evaluate_protocol", advance)
    monkeypatch.setattr(run.time, "perf_counter", lambda: clock["seconds"])
    monkeypatch.setattr(run, "write_progress", lambda *args: None)
    result = run.execute_study(cfg, folder, source_dir=source)
    selected = [(r["seed"], r["campaign_grammar"], r["round"])
                for r in result["records"] if r["stage"] == "active"]
    expected_first_pass = [(seed, family, 1) for seed in cfg["seeds"] for family in cfg["grammars"]]
    assert selected[:8] == expected_first_pass
    assert selected[8:] == [(42, "hold", 2)]
    assert result["manifest"]["completion_reason"] == "time_budget"
    assert result["manifest"]["status"] == "completed"
    assert len([r for r in result["records"] if r["stage"] == "heldout" and r["actual_simulation"]]) == 32
    assert not any(r["used_for_learning"] for r in result["records"] if r["stage"] == "heldout")
    boundary = json.loads((folder / "adaptive_complete.json").read_text())
    assert boundary["completion_reason"] == "time_budget"
    assert sorted(boundary["campaign_rounds"].values()) == [1]*7 + [2]
    for seed in cfg["seeds"]:
        barrier = json.loads((folder / "frozen_forecasts" / f"seed{seed}_complete.json").read_text())
        assert len(barrier["campaigns"]) == 4
        assert barrier["heldout_outcomes_seen"] == 0
    prior_calls = len(harness.calls)
    prior_history = copy.deepcopy(result["history"])
    resumed = run.execute_study(cfg, folder, source_dir=source, resume=True)
    assert len(harness.calls) == prior_calls
    assert resumed["history"] == prior_history


def test_wall_timer_publishes_during_search_without_new_physical_attempts(tmp_path, monkeypatch):
    cfg = config()
    cfg["grammars"] = ["hold"]
    cfg["search"].update(rounds=1, heldout_size=4)
    cfg["github"].update(mode="required", checkpoint_seconds=10)
    folder = tmp_path / "search_heartbeat"
    source = source_dir(tmp_path)
    harness = Harness(monkeypatch, folder, cfg)
    clock = {"seconds": 0.}
    publications = []
    monkeypatch.setattr(run.time, "perf_counter", lambda: clock["seconds"])
    monkeypatch.setattr(run, "preflight_publish", lambda *a, **k: {"status": "published"})
    monkeypatch.setattr(run, "write_progress", lambda *a: None)

    def published(run_dir, config, stage):
        count = sum(r["event"] == "started" for r in read_jsonl(folder / "physical_attempts.jsonl"))
        publications.append((stage, count))
        return {"status": "published", "commit_sha": "fixture"}

    def slow_search(training, blocked, dkl, bank, family, config, seed, round_index, on_generation=None):
        clock["seconds"] += 11.
        on_generation({"ga_generation": 0, "candidate_count": 1})
        return harness.proposal(family, config, seed, round_index, bank, blocked)

    monkeypatch.setattr(run, "publish_results", published)
    monkeypatch.setattr(run, "propose_informative", slow_search)
    result = run.execute_study(cfg, folder, source_dir=source)
    assert ("checkpoint", cfg["search"]["initial_size"]) in publications
    assert result["manifest"]["physical_outcomes_durable"] == 11
    assert result["manifest"]["completion_reason"] == "generation_target"
