"""Offline integrity tests for local checkpoint restoration and source migration."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = next(p for p in [ROOT / "src", ROOT / "modules"] if (p / "ah_recovery.py").is_file())
sys.path.insert(0, str(SOURCE))
import ah_recovery as recovery

PENDING_PROTOCOL = {"grammar": "hold", "segments": [
    {"mode": "I", "duration_s": 52.92025975188375, "coeff": [-7.169596619310917]},
    {"mode": "I", "duration_s": 162.5581759319173, "coeff": [-4.988578711071472]},
    {"mode": "V", "duration_s": 54.62362446478597, "coeff": [3.4]},
    {"mode": "I", "duration_s": 135.47136387457553, "coeff": [-5.725899379638882]},
    {"mode": "V", "duration_s": 130.28317183487735, "coeff": [3.7287664811614363]},
    {"mode": "V", "duration_s": 64.14340414196002, "coeff": [3.795297553283102]},
], "observation_time_s": 600.}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def checkpoint(tmp_path):
    run = tmp_path / recovery.PINNED_RUN_ID
    run.mkdir()
    with zipfile.ZipFile(ROOT / "tests/fixtures/rounding_original_source.zip") as bundle:
        bundle.extractall(run / "source_code")
    write_json(run / "source_hashes.json", recovery.ORIGINAL_SOURCE_HASHES)
    config = {"profile": "FULL", "run_id": recovery.PINNED_RUN_ID}
    write_json(run / "config.json", config)
    write_json(run / "manifest.json", {"status": "failed", "run_id": recovery.PINNED_RUN_ID,
                                        "observations": 34, "actual_simulator_calls": 34})
    write_json(run / "failure.json", {"status": "failed", "type": "ValueError", "message": recovery.FAILURE_MESSAGE})
    write_json(run / "environment.json", {"python": "saved-environment"})
    records, plans = [], []
    (run / "traces").mkdir()
    for index in range(34):
        cid = (f"hold_seed42_information_initial{index:03d}" if index < 32
               else f"hold_seed42_information_round{index-31:03d}")
        trace_path = f"traces/{cid}.npz"
        buffer = io.BytesIO()
        np.savez_compressed(buffer, t_s=np.array([0., 600.]), value=np.array([index, index + 1]))
        (run / trace_path).write_bytes(buffer.getvalue())
        records.append({"candidate_id": cid, "trace_path": trace_path})
        plans.append({"candidate_id": cid, "stage": "initial" if index < 32 else "active"})
    pending = {"candidate_id": "hold_seed42_information_round003", "stage": "active",
               "round": 3, "protocol": copy.deepcopy(PENDING_PROTOCOL)}
    plans.append(pending)
    write_rows(run / "evaluations.jsonl", records)
    write_rows(run / "planned_experiments.jsonl", plans)
    write_rows(run / "posterior_history.jsonl", [{"campaign": "hold_seed42_information", "round": 2}])
    write_rows(run / "proposals.jsonl", [{"candidate_id": "preserved-proposal"}])
    source = tmp_path / "replacement_source"
    shutil.copytree(run / "source_code", source)
    for name in ["ah_run.py", "ah_physics.py"]:
        with (source / name).open("a") as stream:
            stream.write("\n# Explicit reviewed replacement fixture; never executed.\n")
    shutil.copyfile(SOURCE / "ah_recovery.py", source / "ah_recovery.py")
    new_hashes = recovery._source_hashes(source)
    return run, source, new_hashes


def migrate(fixture):
    run, source, hashes = fixture
    return recovery.migrate_rounding_repair(run, source,
        expected_old_hashes=recovery.ORIGINAL_SOURCE_HASHES, approved_new_hashes=hashes)


def test_migration_preserves_all_evidence_failure_and_original_source(checkpoint):
    run, source, hashes = checkpoint
    before = recovery._checkpoint_inventory(run)["evidence_sha256"]
    original_failure = (run / "failure.json").read_bytes()
    original_manifest = (run / "manifest.json").read_bytes()
    receipt = migrate(checkpoint)
    archive = run / receipt["archive_relative_path"]
    assert receipt["status"] == "completed"
    assert receipt["preserved_observations"] == 34
    assert receipt["remote_writes"] is False
    assert receipt["pending_candidate_ids"] == ["hold_seed42_information_round003"]
    assert recovery._checkpoint_inventory(run)["evidence_sha256"] == before
    assert recovery._source_hashes(run / "source_code") == hashes
    assert recovery._source_hashes(archive / "source_code") == recovery.ORIGINAL_SOURCE_HASHES
    assert (archive / "failure.json").read_bytes() == original_failure
    assert (archive / "manifest.json").read_bytes() == original_manifest
    assert (run / "manifest.json").read_bytes() == original_manifest
    for change in receipt["changes"]:
        assert recovery._sha((archive / change["unified_diff"]).read_bytes()) == change["diff_sha256"]
    assert migrate(checkpoint) == receipt


def test_new_release_resume_needs_no_migration_archive(checkpoint):
    run, source, hashes = checkpoint
    for name in hashes:
        shutil.copyfile(source / name, run / "source_code" / name)
    write_json(run / "source_hashes.json", hashes)
    write_json(run / "manifest.json", {"status": "running", "observations": 34})
    before = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    receipt = migrate(checkpoint)
    assert receipt["status"] == "already_compatible"
    assert not (run / "source_migrations").exists()
    assert before == {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}


def test_migration_rejects_unknown_existing_source_before_archive(checkpoint):
    run, _, _ = checkpoint
    with (run / "source_code/ah_features.py").open("a") as stream:
        stream.write("# unknown change\n")
    with pytest.raises(ValueError, match="exact audited original"):
        migrate(checkpoint)
    assert not (run / "source_migrations").exists()


def test_migration_rejects_unapproved_target_bytes(checkpoint):
    run, source, _ = checkpoint
    with (source / "ah_physics.py").open("a") as stream:
        stream.write("# mismatching target bytes\n")
    with pytest.raises(ValueError, match="approved source map"):
        migrate(checkpoint)
    assert not (run / "source_migrations").exists()


def test_migration_rejects_outside_allowlist_even_with_matching_target_map(checkpoint):
    run, source, _ = checkpoint
    with (source / "ah_features.py").open("a") as stream:
        stream.write("# unrelated scientific change\n")
    with pytest.raises(ValueError, match="outside the explicit"):
        recovery.migrate_rounding_repair(run, source, expected_old_hashes=recovery.ORIGINAL_SOURCE_HASHES,
                                         approved_new_hashes=recovery._source_hashes(source))
    assert not (run / "source_migrations").exists()


def test_migration_refuses_missing_trace(checkpoint):
    run, _, _ = checkpoint
    next((run / "traces").glob("*.npz")).unlink()
    with pytest.raises(ValueError, match="Missing or linked observation trace"):
        migrate(checkpoint)
    assert not (run / "source_migrations").exists()


def test_migration_refuses_a_real_out_of_bounds_readout(checkpoint):
    run, _, _ = checkpoint
    rows = recovery._rows(run / "planned_experiments.jsonl")
    rows[-1]["protocol"]["observation_time_s"] = 601.
    write_rows(run / "planned_experiments.jsonl", rows)
    with pytest.raises(ValueError, match="authorized floating-point"):
        migrate(checkpoint)
    assert not (run / "source_migrations").exists()


def test_interrupted_install_can_finish_from_preserved_archive(checkpoint, monkeypatch):
    run, _, hashes = checkpoint
    write = recovery._atomic_bytes
    def interrupt(path, data):
        if Path(path) == run / "source_code/ah_run.py":
            raise KeyboardInterrupt("fixture interruption")
        return write(path, data)
    monkeypatch.setattr(recovery, "_atomic_bytes", interrupt)
    with pytest.raises(KeyboardInterrupt):
        migrate(checkpoint)
    receipt = recovery._json(run / "source_migrations" / recovery.REPAIR_ID / "receipt.json")
    assert receipt["status"] == "prepared"
    assert recovery._source_hashes(run / "source_code") != recovery.ORIGINAL_SOURCE_HASHES
    monkeypatch.setattr(recovery, "_atomic_bytes", write)
    finished = migrate(checkpoint)
    assert finished["status"] == "completed"
    assert recovery._source_hashes(run / "source_code") == hashes


class FakePinnedGit:
    """Only immutable GET metadata/blob content, with real Git blob identities."""
    def __init__(self, run):
        self.files = {p.relative_to(run).as_posix(): p.read_bytes() for p in run.rglob("*") if p.is_file()}
        self.blobs = {}
        self.entries = []
        self.calls = []
        self.raw_calls = []
        self.root = "repos/" + recovery.PINNED_REPOSITORY
        for path, raw in self.files.items():
            digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            self.blobs[digest] = raw
            self.entries.append({"path": path, "type": "blob", "mode": "100644", "sha": digest, "size": len(raw)})

    def get(self, route, token):
        self.calls.append(route)
        if route == self.root + "/git/commits/" + recovery.PINNED_COMMIT:
            return {"sha": recovery.PINNED_COMMIT, "tree": {"sha": "root-tree"}}
        components = recovery.PINNED_RESULTS_PATH.split("/")
        for index, component in enumerate(components):
            before = "root-tree" if index == 0 else "level-" + str(index)
            if route == self.root + "/git/trees/" + before:
                return {"truncated": False, "tree": [{"path": component, "type": "tree", "sha": "level-" + str(index + 1)}]}
        if route == self.root + "/git/trees/level-3?recursive=1":
            return {"truncated": False, "tree": copy.deepcopy(self.entries)}
        prefix = self.root + "/git/blobs/"
        if route.startswith(prefix):
            digest = route[len(prefix):]
            return {"sha": digest, "encoding": "base64", "content": base64.b64encode(self.blobs[digest]).decode()}
        raise AssertionError("Unexpected checkpoint GET route")

    def raw(self, relative):
        self.raw_calls.append(relative.as_posix())
        return self.files[relative.as_posix()]


def test_restore_preserves_all_blobs_and_34_observations(checkpoint, monkeypatch, tmp_path):
    run, _, _ = checkpoint
    fake = FakePinnedGit(run)
    monkeypatch.setattr(recovery, "_github_get_json", fake.get)
    destination = tmp_path / "restored" / recovery.PINNED_RUN_ID
    receipt = recovery.restore_pinned_checkpoint(destination, token="offline-fixture-token")
    assert receipt["observations_preserved"] == 34
    assert receipt["commit_sha"] == recovery.PINNED_COMMIT
    assert receipt["remote_writes"] is False
    assert len(receipt["downloaded_blobs"]) == len(fake.files)
    for path, original in fake.files.items():
        assert (destination / path).read_bytes() == original
    assert not list(destination.parent.glob(destination.name + ".restore-*"))


def test_public_restore_uses_five_api_gets_and_immutable_raw_content(checkpoint, monkeypatch, tmp_path):
    run, _, _ = checkpoint
    fake = FakePinnedGit(run)
    monkeypatch.setattr(recovery, "_github_get_json", fake.get)
    monkeypatch.setattr(recovery, "_github_raw_bytes", fake.raw)
    destination = tmp_path / "public-restored"
    recovery.restore_pinned_checkpoint(destination, token="")
    assert len(fake.calls) == 5
    assert len(fake.raw_calls) == len(fake.files)
    assert recovery._checkpoint_inventory(destination)["observations"] == 34


def test_restore_rejects_tampered_blob_without_installing_destination(checkpoint, monkeypatch, tmp_path):
    run, _, _ = checkpoint
    fake = FakePinnedGit(run)
    digest = fake.entries[0]["sha"]
    fake.blobs[digest] += b"tampering"
    monkeypatch.setattr(recovery, "_github_get_json", fake.get)
    destination = tmp_path / "bad-restore"
    with pytest.raises(ValueError, match="integrity verification"):
        recovery.restore_pinned_checkpoint(destination, token="offline-fixture-token")
    assert not destination.exists()
    assert not list(tmp_path.glob(destination.name + ".restore-*"))


def test_restore_refuses_existing_destination_before_network(checkpoint, monkeypatch):
    run, _, _ = checkpoint
    def forbidden(*args):
        raise AssertionError("Network should not be reached")
    monkeypatch.setattr(recovery, "_github_get_json", forbidden)
    with pytest.raises(ValueError, match="existing destination"):
        recovery.restore_pinned_checkpoint(run, token="offline-fixture-token")
