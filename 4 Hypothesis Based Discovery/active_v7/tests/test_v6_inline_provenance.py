"""Plain notebook code is inert provenance and must match for exact recovery.

Battery responses and GitHub transport are fixtures. No DFN solve or external
request is needed to verify that source snapshots never act as a code loader.
"""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "active_v7"))
import ah_github as github
import ah_restore as restore
import ah_run as run
from ah_reporting import environment_info, read_jsonl
from test_run_contract import Harness, config
from test_v6_exporter import GitTransport


# Valid Python with UTF-8 text and a deliberate exception: the saved copy must
# never be executed by preparation, scientific execution, resume, or recovery.
NOTEBOOK_CODE = (
    "# Active hypothesis study — ordinary code provenance\n"
    "def provenance_fixture():\n"
    "    return 'τ'\n"
    "\n"
    "raise RuntimeError('An archived source copy must never execute')\n"
)


def inline_config():
    cfg = config()
    cfg["grammars"] = ["hold"]
    cfg["search"].update(rounds=2, heldout_size=4)
    return cfg


def file_bytes(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def test_plain_code_is_saved_exactly_and_never_executed(tmp_path, monkeypatch):
    cfg = inline_config()
    folder = tmp_path / "inline_complete"
    harness = Harness(monkeypatch, folder, cfg)

    run.prepare_run(cfg, folder, notebook_code=NOTEBOOK_CODE)
    result = run.execute_study(cfg, folder, notebook_code=NOTEBOOK_CODE)

    assert result["manifest"]["status"] == "completed"
    assert len(harness.calls) == 12
    assert len(result["records"]) == 12
    assert sorted(path.name for path in (folder / "source_code").iterdir()) == ["ah_notebook.py"]
    assert (folder / "source_code" / "ah_notebook.py").read_bytes() == NOTEBOOK_CODE.encode("utf-8")
    assert json.loads((folder / "source_hashes.json").read_text()) == {
        "ah_notebook.py": hashlib.sha256(NOTEBOOK_CODE.encode("utf-8")).hexdigest()
    }
    assert str(folder / "source_code") not in sys.path
    checked = restore.verify_resume_compatibility(
        folder, cfg, None, environment_info(), notebook_code=NOTEBOOK_CODE)
    assert checked["source_hashes_verified"]
    assert checked["environment_compatible"]
    restore.verify_integrity(folder)


def test_changed_code_is_rejected_before_mutation_and_same_code_resumes(tmp_path, monkeypatch):
    cfg = inline_config()
    folder = tmp_path / "inline_interrupted"
    harness = Harness(monkeypatch, folder, cfg)
    harness.interrupt_cid = "hold_seed42_epsilon_mixture_round002"
    with pytest.raises(KeyboardInterrupt, match="fixture interrupt"):
        run.execute_study(cfg, folder, notebook_code=NOTEBOOK_CODE)

    pending = read_jsonl(folder / "planned_experiments.jsonl")[-1]
    before_files = file_bytes(folder)
    before_calls = (len(harness.calls), len(harness.fits), len(harness.proposals))

    def unexpected_science(*args, **kwargs):
        raise AssertionError("Changed code reached physical model construction")

    with monkeypatch.context() as guard:
        guard.setattr(run, "build_physics", unexpected_science)
        # Even an extra newline changes the exact executed-code fingerprint.
        with pytest.raises(ValueError, match="source hashes differ"):
            run.execute_study(cfg, folder, resume=True, notebook_code=NOTEBOOK_CODE + "\n")
    assert file_bytes(folder) == before_files
    assert (len(harness.calls), len(harness.fits), len(harness.proposals)) == before_calls

    result = run.execute_study(cfg, folder, resume=True, notebook_code=NOTEBOOK_CODE)
    assert result["manifest"]["status"] == "completed"
    assert harness.calls[before_calls[0]][1] == pending["protocol"]
    assert len(harness.proposals) == before_calls[2]
    assert result["manifest"]["physical_outcomes_durable"] == 12
    assert (folder / "source_code" / "ah_notebook.py").read_bytes() == NOTEBOOK_CODE.encode("utf-8")


def test_remote_inline_checkpoint_restores_exact_code_and_rejects_mismatch(tmp_path, monkeypatch):
    cfg = inline_config()
    cfg["github"].update(repository="owner/repo", branch="main", results_path="results_v7")
    folder = tmp_path / "inline_remote"
    run.prepare_run(cfg, folder, notebook_code=NOTEBOOK_CODE)
    transport = GitTransport()
    transport.install(monkeypatch)
    published = github._publish(folder, cfg, "checkpoint", "fixture")

    target = tmp_path / "inline_restored"
    restored = restore.restore_run_from_github(
        "owner/repo", "results_v7/inline_remote", target, token="fixture",
        expected_config=cfg, notebook_code=NOTEBOOK_CODE)
    assert restored["status"] == "restored_verified"
    assert restored["commit_sha"] == published["commit_sha"]
    assert restored["source_hashes_verified"]
    assert restored["integrity"]["status"] == "verified_snapshot"
    assert (target / "source_code" / "ah_notebook.py").read_bytes() == NOTEBOOK_CODE.encode("utf-8")
    assert (target / "source_hashes.json").read_bytes() == (folder / "source_hashes.json").read_bytes()
    assert (target / "config.json").read_bytes() == (folder / "config.json").read_bytes()

    rejected = tmp_path / "inline_rejected"
    with pytest.raises(ValueError, match="source hashes differ"):
        restore.restore_run_from_github(
            "owner/repo", "results_v7/inline_remote", rejected, token="fixture",
            expected_config=cfg, notebook_code=NOTEBOOK_CODE + "# changed implementation\n")
    assert not rejected.exists()
    assert not list(tmp_path.glob("inline_rejected.restore-*"))
    assert (target / "source_code" / "ah_notebook.py").read_bytes() == NOTEBOOK_CODE.encode("utf-8")
