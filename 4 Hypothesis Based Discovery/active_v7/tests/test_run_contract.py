"""No-network orchestration and recovery tests; all battery responses are stubs.

These tests exercise evidence accounting and persistence, not DFN accuracy.
The separate physical validation cell tests the real evaluator and algebra.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ah_run as run
import ah_github as github
import ah_restore as restore
from ah_actions import action_key, observation_key, with_readout
from ah_grammar import physical_program_key
from ah_reporting import read_jsonl, save_json, environment_info


def config():
    cfg = run.make_config("LIGHT")
    # These inherited contracts deliberately use scalar-feature stubs. The V7
    # parameter-aware flow is exercised in test_parametric_run.py.
    cfg["functional_parameters"]["enabled"] = False
    cfg["grammars"] = ["hold", "ramp"]
    cfg["search"].update(initial_size=6, heldout_size=8, rounds=2)
    cfg["github"]["mode"] = "off"
    return cfg


def source_dir(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    for source in (Path(__file__).resolve().parents[1] / "src").glob("ah_*.py"):
        shutil.copyfile(source, path / source.name)
    return path


class Harness:
    def __init__(self, monkeypatch, path, config):
        self.path, self.config = path, config
        self.calls, self.fits, self.proposals = [], [], []
        self.interrupt_cid = None
        self.failed_cid = None
        self.interrupted = False
        monkeypatch.setattr(run, "build_physics", self.build)
        monkeypatch.setattr(run, "evaluate_protocol", self.evaluate)
        monkeypatch.setattr(run, "fit_response_dkl", self.fit)
        monkeypatch.setattr(run, "propose_informative", self.informative)
        monkeypatch.setattr(run, "report_run", self.report)

    def build(self, cfg):
        return SimpleNamespace(calibration={"simulator_calls": 2}, mechanisms={"test_stub": True})

    def evaluate(self, program, context, cid):
        plans = read_jsonl(self.path / "planned_experiments.jsonl")
        assert plans[-1]["physical_observation_id"] == cid
        self.calls.append((cid, copy.deepcopy(program)))
        if cid == self.interrupt_cid and not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt("fixture interrupt after durable plan")
        if "_heldout" in cid:
            seed = int(cid.split("seed", 1)[1].split("_", 1)[0])
            barrier = json.loads((self.path / "frozen_forecasts" / f"seed{seed}_complete.json").read_text())
            assert len(barrier["campaigns"]) == len(self.config["grammars"])*len(self.config["policies"])
            for campaign in barrier["campaigns"]:
                frozen = json.loads((self.path / "frozen_forecasts" / (campaign + ".json")).read_text())
                assert frozen["heldout_outcomes_seen"] == 0
                assert all("heldout" not in item for item in frozen["training_candidate_ids"])
        key = physical_program_key(program)
        value = int(hashlib.sha256(key.encode()).hexdigest()[:6], 16) / 0xffffff
        features = [.4+value, .5+1.8*value, .01+.4*value, .02+.1*value]
        eligible = cid != self.failed_cid
        record = {"candidate_id": cid, "status": "completed_probe" if eligible else "simulation_error",
                  "eligible_damage": eligible, "features": features if eligible else [],
                  "gross_observation_mAh": .3 + 2.1*features[1] if eligible else None,
                  "wall_s": .01, "probe_completed": eligible,
                  "target_reached": False, "final_soc": .4}
        trace = {"t_s": [0., 600.], "voltage_V": [3.8, 4.1], "current_A": [-3., -3.],
                 "soc": [.2, .4]} if eligible else {}
        return record, trace

    def fit(self, records, cfg, seed):
        assert all(row["stage"] != "heldout" for row in records)
        self.fits.append([row["candidate_id"] for row in records])
        class Response:
            diagnostics = {"stub": True, "n_train": len(records)}
            def sample_features(self, programs, n, rng):
                return np.tile(np.array([.8, 1., .1, .08]), (len(programs), n, 1))
            def valid_probability(self, programs):
                return np.ones(len(programs))
        return Response()

    def proposal(self, family, cfg, seed, round_index, bank, blocked):
        policy = cfg["active_policy"]
        self.proposals.append((family, policy, round_index))
        program = with_readout(run._program(family, [("I", 600., -2.123-.101*round_index)], cfg), cfg, value=600.)
        assert physical_program_key(program) not in blocked
        assert observation_key(program, cfg) not in blocked
        # Generator ID deliberately lacks the policy: the orchestrator must
        # supply a globally unique campaign-qualified proposal ID.
        row = {"candidate_id": f"{family}_{seed}_{round_index}", "selected": True,
               "action_key": action_key(program, cfg), "protocol": program,
               "acquisition": .1,
               "selection_reason": "fixture", "design_epsilon": cfg["search"]["design_epsilon"],
               "scientific_weights_before": bank.weights.tolist(),
               "design_weights_before": bank.design_weights().tolist(),
               "design_information_contributions": {name: .025 for name in bank.names},
               "information_mc_seed": 42}
        return [program], [row]

    def informative(self, training, blocked, dkl, bank, family, cfg, seed, round_index, on_generation=None):
        return self.proposal(family, cfg, seed, round_index, bank, blocked)

    def report(self, journal, cfg):
        summary = {"campaigns": sorted({r["campaign"] for r in journal.records}), "stub": True}
        save_json(journal.run_dir / "summary.json", summary)
        return summary


class RunContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temporary.name)
        self.config = config()
        self.source_dir = source_dir(self.tmp_path)
        self.patchers = []
        case = self
        class Patches:
            def setattr(self, obj, name, value):
                handle = patch.object(obj, name, value)
                handle.start()
                case.patchers.append(handle)
        self.monkeypatch = Patches()

    def tearDown(self):
        for handle in reversed(self.patchers):
            handle.stop()
        self.temporary.cleanup()

    def test_authorized_defaults_and_exact_shared_designs(self):
        for profile, total, logical, rounds in (("LIGHT", 64, 160, 8), ("MEDIUM", 480, 1200, 20), ("FULL", 1680, 2400, 120), ("HEAVY", 3120, 3840, 240)):
            cfg = run.validate_config(run.make_config(profile))
            assert cfg["policies"] == ["epsilon_mixture"]
            budget = run.budget_summary(cfg)
            assert budget["planned_candidate_attempts"] == total
            assert budget["logical_campaign_observations"] == logical
            assert cfg["search"]["rounds"] == rounds
            design = run.make_shared_design(cfg, 42)
            for family in cfg["grammars"]:
                for anchor in design["initial"]:
                    converted = run._convert_shared_anchor(anchor, family, cfg)
                    assert physical_program_key(converted) == physical_program_key(anchor)
                    assert observation_key(converted, cfg) == observation_key(anchor, cfg)
            counts = {(family, regime): 0 for family in cfg["grammars"] for regime in range(4)}
            for row in design["heldout"]:
                counts[(row["heldout_waveform_family"], row["heldout_stratum"])] += 1
            assert set(counts.values()) == ({1} if profile == "LIGHT" else {3})
        for policies in (["random"], ["posterior_information"], ["epsilon_mixture", "random"]):
            cfg = run.make_config("LIGHT")
            cfg["policies"] = policies
            with self.assertRaisesRegex(ValueError, "only the epsilon_mixture"):
                run.validate_config(cfg)


    def test_shared_physics_separate_histories_freeze_before_test(self):
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        config = self.config
        source_dir = self.source_dir
        path = tmp_path / "complete"
        harness = Harness(monkeypatch, path, config)
        harness.failed_cid = "ramp_seed42_epsilon_mixture_round001"
        prepared = run.prepare_run(config, path, source_dir=source_dir)
        created = prepared["manifest"]["created_utc"]
        result = run.execute_study(config, path, source_dir=source_dir)
        assert result["manifest"]["created_utc"] == created
        assert len(harness.calls) == 18
        assert len(result["records"]) == 32
        assert result["manifest"]["physical_attempts_total"] == 18
        assert result["manifest"]["physical_outcomes_durable"] == 18
        assert result["manifest"]["attempts_without_durable_outcome"] == 0
        assert sum(bool(r["actual_simulation"]) for r in result["records"]) == 18
        assert sum(r["stage"] == "heldout" and r["actual_simulation"] for r in result["records"]) == 8
        assert sum(r["stage"] == "initial" and r["actual_simulation"] for r in result["records"]) == 6
        for row in result["records"]:
            if row["stage"] == "heldout":
                assert not row["used_for_learning"]
                assert row["forecast_frozen_before_shared_test"]
                assert "heldout_stratum" in row and "heldout_waveform_family" in row
            if row["stage"] == "active":
                assert "design_information_contributions" in row
                assert "scientific_weights_before" in row
            if row.get("cache_hit") and row.get("eligible_damage"):
                assert (path / row["trace_path"]).exists()
                assert row["wall_s"] == 0.
        selected = read_jsonl(path / "proposals.jsonl")
        assert len(selected) == 4
        assert len({row["candidate_id"] for row in selected}) == 4
        history = result["history"]
        eps = next(r for r in history if r["campaign"] == "hold_seed42_epsilon_mixture" and r["round"] == 2)
        ramp = next(r for r in history if r["campaign"] == "ramp_seed42_epsilon_mixture" and r["round"] == 2)
        assert eps["n_learning"] == 8 and ramp["n_learning"] == 7
        assert not np.array_equal(eps["scientific_weights"], ramp["scientific_weights"])
        np.testing.assert_allclose(eps["design_weights"], .8*np.asarray(eps["scientific_weights"])+.05)
        np.testing.assert_allclose(ramp["design_weights"], .8*np.asarray(ramp["scientific_weights"])+.05)
        assert eps["design_entropy_nats"] >= eps["scientific_entropy_nats"]
        assert result["manifest"]["candidate_pool_files"] == 4
        restore.verify_integrity(path)
        restore.verify_journal_traces(path, result["records"])


    def test_pending_action_replayed_and_completed_resume_no_work(self):
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        config = self.config
        source_dir = self.source_dir
        cfg = copy.deepcopy(config)
        cfg["grammars"], cfg["policies"] = ["hold"], ["epsilon_mixture"]
        cfg["search"]["heldout_size"] = 4
        path = tmp_path / "interrupt"
        harness = Harness(monkeypatch, path, cfg)
        harness.interrupt_cid = "hold_seed42_epsilon_mixture_round002"
        with self.assertRaises(KeyboardInterrupt):
            run.execute_study(cfg, path, source_dir=source_dir)
        pending = read_jsonl(path / "planned_experiments.jsonl")[-1]
        saved_calls, proposal_count = len(harness.calls), len(harness.proposals)
        assert pending["candidate_id"] == harness.interrupt_cid
        result = run.execute_study(cfg, path, source_dir=source_dir, resume=True)
        assert len(harness.proposals) == proposal_count
        assert harness.calls[saved_calls][1] == pending["protocol"]
        assert result["manifest"]["physical_attempts_total"] == 13
        assert result["manifest"]["physical_outcomes_durable"] == 12
        assert result["manifest"]["attempts_without_durable_outcome"] == 1
        assert len(result["records"]) == 12
        assert result["history"][-1]["n_learning"] == 8
        calls, fits = len(harness.calls), len(harness.fits)
        run.execute_study(cfg, path, source_dir=source_dir, resume=True)
        assert len(harness.calls) == calls and len(harness.fits) == fits

    def test_partial_heldout_resume_reuses_all_frozen_forecasts(self):
        cfg = self.config
        path = self.tmp_path / "heldout_interrupt"
        harness = Harness(self.monkeypatch, path, cfg)
        harness.interrupt_cid = "shared_seed42_heldout003"
        with self.assertRaises(KeyboardInterrupt):
            run.execute_study(cfg, path, source_dir=self.source_dir)
        frozen = {p.name: p.read_bytes() for p in (path / "frozen_forecasts").glob("*.json")}
        assert len(frozen) == 3  # Two waveform-family models and their exposure barrier.
        fits, proposals = len(harness.fits), len(harness.proposals)
        result = run.execute_study(cfg, path, source_dir=self.source_dir, resume=True)
        assert len(harness.fits) == fits
        assert len(harness.proposals) == proposals
        assert frozen == {p.name: p.read_bytes() for p in (path / "frozen_forecasts").glob("*.json")}
        assert result["manifest"]["physical_attempts_total"] == 19
        assert result["manifest"]["physical_outcomes_durable"] == 18
        assert len(result["records"]) == 32
        assert all(r["n_learning"] <= 8 for r in result["history"])

    def test_failed_publication_pauses_before_more_experiments(self):
        cfg = copy.deepcopy(self.config)
        cfg["grammars"] = ["hold"]
        cfg["github"].update(mode="auto", checkpoint_seconds=300)
        path = self.tmp_path / "failed_publication"
        harness = Harness(self.monkeypatch, path, cfg)
        self.monkeypatch.setattr(run, "preflight_publish", lambda *a, **k: {"status": "published"})
        attempts = []
        def failed_publish(run_dir, config, stage):
            count = sum(r["event"] == "started" for r in read_jsonl(path / "physical_attempts.jsonl"))
            attempts.append((stage, count))
            return {"status": "failed", "error": "fixture transient failure after retries"}
        self.monkeypatch.setattr(run, "publish_results", failed_publish)
        with self.assertRaises(run.PublicationPausedError):
            run.execute_study(cfg, path, source_dir=self.source_dir)
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["status"] == "publication_paused"
        assert len(harness.calls) == cfg["search"]["initial_size"]
        assert attempts == [("initialized", cfg["search"]["initial_size"])]
        assert not harness.proposals
        assert (path / "checkpoint_integrity.json").is_file()

    def test_resume_refuses_scientific_source_environment_changes(self):
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        config = self.config
        source_dir = self.source_dir
        path = tmp_path / "compatibility"
        run.prepare_run(config, path, source_dir=source_dir)
        cfg = copy.deepcopy(config)
        cfg["search"]["design_epsilon"] = .3
        with self.assertRaisesRegex(ValueError, "identical scientific"):
            run.prepare_run(cfg, path, source_dir=source_dir, resume=True)
        changed = source_dir / "ah_run.py"
        before = changed.read_bytes()
        changed.write_bytes(before+b"\n# changed source\n")
        with self.assertRaisesRegex(ValueError, "source hashes"):
            run.prepare_run(config, path, source_dir=source_dir, resume=True)
        changed.write_bytes(before)
        env = environment_info()
        env["packages"]["numpy"] = "incompatible-fixture"
        with self.assertRaisesRegex(ValueError, "environment is incompatible"):
            restore.verify_resume_compatibility(path, config, source_dir, env)


    def test_local_progress_prefix_and_immutable_tampering(self):
        tmp_path = self.tmp_path
        config = self.config
        source_dir = self.source_dir
        path = tmp_path / "local"
        run.prepare_run(config, path, source_dir=source_dir)
        journal = path / "planned_experiments.jsonl"
        journal.write_text('{"id":1}\n')
        restore.write_integrity_manifest(path)
        with journal.open("a") as out:
            out.write('{"id":2}\n')
        restore.verify_integrity(path, allow_local_progress=True)
        with self.assertRaisesRegex(ValueError, "SHA256/size"):
            restore.verify_integrity(path)
        journal.write_text('{"id":3}\n{"id":2}\n')
        with self.assertRaisesRegex(ValueError, "journal prefix"):
            restore.verify_integrity(path, allow_local_progress=True)
        journal.write_text('{"id":1}\n{"id":2}\n')
        (path / "source_code" / "ah_run.py").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "SHA256/size"):
            restore.verify_integrity(path, allow_local_progress=True)


    def test_remote_restore_pins_commit_reassembles_parts_and_verifies(self):
        monkeypatch = self.monkeypatch
        tmp_path = self.tmp_path
        config = self.config
        source_dir = self.source_dir
        path = tmp_path / "remote_source"
        run.prepare_run(config, path, source_dir=source_dir)
        original = bytes(range(256))*9000
        (path / "oversized.bin").write_bytes(original)
        settings = {**config["github"], "max_blob_mib": 1}
        payload, splits = github._prepare_payload(path, settings, "checkpoint")
        assert len(splits) == 1 and splits[0]["original_path"] == "oversized.bin"
        blobs = {hashlib.sha256(github._read_payload(item)).hexdigest(): github._read_payload(item) for item in payload}
        entries = {item["path"]: {"sha": hashlib.sha256(github._read_payload(item)).hexdigest(),
                   "type": "blob", "size": len(github._read_payload(item)), "mode": "100644"} for item in payload}
        calls = []
        def request(token, method, route, payload=None, retries=2):
            assert method == "GET"
            calls.append(route)
            if route.endswith("/commits/main"):
                return {"sha": "pinned-commit"}
            if "/git/blobs/" in route:
                value = blobs[route.rsplit("/", 1)[1]]
                return {"encoding": "base64", "content": base64.b64encode(value).decode()}
            raise AssertionError(route)
        def remote_tree(request, token, repository, commit, run_path):
            assert commit == "pinned-commit"
            return entries
        monkeypatch.setattr(github, "_request", request)
        monkeypatch.setattr(restore, "_remote_tree", remote_tree)
        target = tmp_path / "restored"
        result = restore.restore_run_from_github("owner/repo", "results/remote_source", target,
                                                source_dir=source_dir, token="fixture")
        assert result["commit_sha"] == "pinned-commit"
        assert (target / "oversized.bin").read_bytes() == original
        assert not list(target.rglob("*.part0000"))
        restore.verify_integrity(target)
        assert calls[0].endswith("/commits/main")
        with self.assertRaisesRegex(ValueError, "absent or empty"):
            restore.restore_run_from_github("owner/repo", "results/remote_source", target, token="fixture")
        source_hash = entries["source_code/ah_run.py"]["sha"]
        data = bytearray(blobs[source_hash])
        data[0] ^= 1
        blobs[source_hash] = bytes(data)
        rejected = tmp_path / "corrupt_restore"
        with self.assertRaisesRegex(ValueError, "SHA256/size"):
            restore.restore_run_from_github("owner/repo", "results/remote_source", rejected,
                                            source_dir=source_dir, token="fixture")
        assert not rejected.exists()
        assert not list(tmp_path.glob("corrupt_restore.restore-*"))


    def test_restore_rejects_traversal(self):
        for path in ["../bad", "/absolute", "a/../bad", "a\\bad", "a//bad"]:
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                restore._relative(path)

if __name__ == "__main__":
    unittest.main()


