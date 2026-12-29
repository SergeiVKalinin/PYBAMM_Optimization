"""Incremental publication and exact recovery against a simulated Git transport."""
from __future__ import annotations
import base64
import copy
import hashlib
import io
import json
import sys
from pathlib import Path
import urllib.error

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "active_v7"))
import ah_github as github
import ah_restore as restore


def git_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


class GitTransport:
    """Immutable trees/commits plus a non-forced branch update, with fault injection."""
    def __init__(self):
        self.blobs = {}
        self.trees = {"tree0": {"unrelated_project/keep.txt": "preserved"}}
        self.commits = {"commit0": {"tree": {"sha": "tree0"}, "parents": []}}
        self.head = "commit0"
        self.calls = []
        self.fail_patch = False
        self.concurrent_once = False
        self.maximum_tree_batch = None
        self.tree_rejections = 0
        self.remote_reads = 0

    def request(self, token, method, route, payload=None, retries=2):
        self.calls.append((method, route, copy.deepcopy(payload)))
        if method == "GET" and route == "repos/owner/repo":
            return {"permissions": {"push": True}}
        if method == "GET" and "/git/ref/heads/" in route:
            return {"object": {"sha": self.head}}
        if method == "GET" and "/git/commits/" in route:
            return self.commits[route.rsplit("/", 1)[1]]
        if method == "GET" and "/compare/" in route:
            base, head = route.split("/compare/", 1)[1].split("?", 1)[0].split("...")
            pending, seen = [head], set()
            while pending:
                candidate = pending.pop()
                if candidate == base:
                    return {"merge_base_commit": {"sha": base}}
                if candidate not in seen:
                    seen.add(candidate)
                    pending.extend(self.commits[candidate]["parents"])
            return {"merge_base_commit": {"sha": "commit0"}}
        if method == "GET" and "/commits/" in route:
            ref = route.rsplit("/", 1)[1]
            return {"sha": self.head if ref == "main" else ref}
        if method == "GET" and "/contents/" in route:
            from urllib.parse import unquote
            relative, ref = route.split("/contents/", 1)[1].split("?ref=")
            tree = self.trees[self.commits[ref]["tree"]["sha"]]
            sha = tree.get(unquote(relative))
            if sha is None:
                raise github.GitHubExportError("absent", status=404)
            return {"content": base64.b64encode(self.blobs[sha]).decode()}
        if method == "GET" and "/git/blobs/" in route:
            data = self.blobs[route.rsplit("/", 1)[1]]
            return {"content": base64.b64encode(data).decode(), "encoding": "base64"}
        if method == "POST" and route.endswith("/git/blobs"):
            data = base64.b64decode(payload["content"])
            sha = git_sha(data)
            self.blobs[sha] = data
            return {"sha": sha}
        if method == "POST" and route.endswith("/git/trees"):
            if self.maximum_tree_batch and len(payload["tree"]) > self.maximum_tree_batch:
                self.tree_rejections += 1
                raise github.GitHubExportError("Input too large", status=422)
            value = dict(self.trees[payload["base_tree"]])
            for entry in payload["tree"]:
                if entry["sha"] is None:
                    value.pop(entry["path"], None)
                else:
                    value[entry["path"]] = entry["sha"]
            sha = "tree" + str(len(self.trees))
            self.trees[sha] = value
            return {"sha": sha}
        if method == "POST" and route.endswith("/git/commits"):
            sha = "commit" + str(len(self.commits))
            self.commits[sha] = {"tree": {"sha": payload["tree"]}, "parents": payload["parents"]}
            return {"sha": sha}
        if method == "PATCH" and "/git/refs/heads/" in route:
            assert payload["force"] is False
            if self.fail_patch:
                raise github.GitHubExportError("temporary ref failure", status=502)
            if self.concurrent_once:
                self.concurrent_once = False
                data = b"other notebook progressed"
                blob = git_sha(data)
                self.blobs[blob] = data
                tree = dict(self.trees[self.commits[self.head]["tree"]["sha"]])
                tree["another_run/progress.json"] = blob
                tree_sha = "tree" + str(len(self.trees))
                self.trees[tree_sha] = tree
                head = "commit" + str(len(self.commits))
                self.commits[head] = {"tree": {"sha": tree_sha}, "parents": [self.head]}
                self.head = head
                raise github.GitHubExportError("branch advanced", status=409)
            candidate = self.commits[payload["sha"]]
            if candidate["parents"] != [self.head]:
                raise github.GitHubExportError("not a fast forward", status=422)
            self.head = payload["sha"]
            return {"object": {"sha": self.head}}
        raise AssertionError((method, route))

    def remote_tree(self, request, token, repository, commit, directory):
        self.remote_reads += 1
        tree = self.trees[self.commits[commit]["tree"]["sha"]]
        prefix = directory + "/"
        return {path[len(prefix):]: {"sha": sha, "mode": "100644", "type": "blob", "size": len(self.blobs[sha])}
                for path, sha in tree.items() if path.startswith(prefix)}

    def install(self, monkeypatch):
        monkeypatch.setattr(github, "_request", self.request)
        monkeypatch.setattr(restore, "_remote_tree", self.remote_tree)


def prepare_run(tmp_path, name="campaign_v6"):
    run = tmp_path / name
    run.mkdir()
    cfg = {"schema_version": "active-hypotheses-7.0", "profile": "LIGHT", "run_id": name,
           "github": {"repository": "owner/repo", "branch": "main", "results_path": "results_v7",
                      "max_blob_mib": 1, "max_commit_retries": 4}}
    env = {"python": "3.13.18", "packages": {}}
    manifest = {"run_id": name, "created_utc": "2026-12-28T12:00:00Z", "status": "running",
                "physical_outcomes_durable": 1, "physical_attempts_total": 1, "observations": 1}
    for filename, value in (("config.json", cfg), ("environment.json", env), ("manifest.json", manifest)):
        (run / filename).write_text(json.dumps(value))
    source = run / "source_code"
    source.mkdir()
    code = b"VALUE = 6\n"
    (source / "ah_fixture.py").write_bytes(code)
    (run / "source_hashes.json").write_text(json.dumps({"ah_fixture.py": hashlib.sha256(code).hexdigest()}))
    (run / "evaluations.jsonl").write_text('{"candidate_id":"one"}\n')
    return run, cfg, env


def test_changed_paths_and_failed_upload_cache_are_distinct(tmp_path, monkeypatch):
    run, cfg, _ = prepare_run(tmp_path)
    transport = GitTransport()
    transport.install(monkeypatch)
    first = github._publish(run, cfg, "started", "fixture")
    original = json.loads((run / ".github_committed_index.json").read_text())
    assert first["changed_paths"] == first["published_files"]
    (run / "new_evidence.txt").write_text("durable observation")
    transport.fail_patch = True
    with pytest.raises(github.GitHubExportError, match="temporary"):
        github._publish(run, cfg, "checkpoint", "fixture")
    assert json.loads((run / ".github_committed_index.json").read_text()) == original
    assert "new_evidence.txt" in json.loads((run / ".github_blob_cache.json").read_text())["blobs"]
    transport.fail_patch = False
    start = len(transport.calls)
    result = github._publish(run, cfg, "checkpoint", "fixture")
    changes = [entry["path"] for method, _, payload in transport.calls[start:]
               if method == "POST" and payload and "base_tree" in payload for entry in payload["tree"]]
    assert "results_v7/campaign_v6/new_evidence.txt" in changes
    assert not any(path.endswith("config.json") for path in changes)
    assert result["changed_paths"] < result["published_files"]
    assert json.loads((run / ".github_committed_index.json").read_text())["commit_sha"] == transport.head


def test_tree_422_is_split_and_concurrent_progress_is_preserved(tmp_path, monkeypatch):
    run, cfg, _ = prepare_run(tmp_path)
    for j in range(12):
        (run / f"state{j:02}.json").write_text(json.dumps({"iteration": j}))
    transport = GitTransport()
    transport.maximum_tree_batch = 3
    transport.concurrent_once = True
    transport.install(monkeypatch)
    result = github._publish(run, cfg, "checkpoint", "fixture")
    assert transport.tree_rejections > 0
    tree = transport.trees[transport.commits[result["commit_sha"]]["tree"]["sha"]]
    assert tree["unrelated_project/keep.txt"] == "preserved"
    assert "another_run/progress.json" in tree
    assert all("results_v7/campaign_v6/state%02d.json" % j in tree for j in range(12))
    assert result["manifest_verified"]


def test_committed_index_is_not_trusted_after_branch_changes(tmp_path, monkeypatch):
    run, cfg, _ = prepare_run(tmp_path)
    transport = GitTransport()
    transport.install(monkeypatch)
    github._publish(run, cfg, "checkpoint", "fixture")
    read_count = transport.remote_reads
    github._publish(run, cfg, "checkpoint", "fixture")
    assert transport.remote_reads == read_count
    # A foreign commit invalidates the fast path; inspect the current run tree.
    old = transport.head
    transport.commits["foreign"] = {"tree": transport.commits[old]["tree"], "parents": [old]}
    transport.head = "foreign"
    github._publish(run, cfg, "checkpoint", "fixture")
    assert transport.remote_reads > read_count


def test_chunked_journals_and_binary_parts_restore_exactly(tmp_path, monkeypatch):
    run, cfg, env = prepare_run(tmp_path)
    journal = b"".join((json.dumps({"candidate_id": f"sample_{j}", "values": "x"*1200})+"\n").encode() for j in range(2200))
    (run / "evaluations.jsonl").write_bytes(journal)
    binary = b"01234567" * (300_000)
    (run / "large_trace.bin").write_bytes(binary)
    (run / "empty_journal.jsonl").write_bytes(b"")
    (run / "latest_verified_publication.json").write_text('{"commit_sha":"stale"}')
    transport = GitTransport()
    transport.install(monkeypatch)
    receipt = github._publish(run, cfg, "checkpoint", "fixture")
    entries = transport.remote_tree(None, None, None, receipt["commit_sha"], "results_v7/campaign_v6")
    assert "evaluations.jsonl" not in entries
    assert "evaluations.jsonl.chunks.json" in entries
    assert "latest_verified_publication.json" not in entries
    assert "large_trace.bin.parts.json" in entries
    target = tmp_path / "restored"
    result = restore.restore_run_from_github("owner/repo", "results_v7/campaign_v6", target,
        token="fixture", current_environment=env)
    assert (target / "evaluations.jsonl").read_bytes() == journal
    assert (target / "large_trace.bin").read_bytes() == binary
    assert (target / "empty_journal.jsonl").read_bytes() == b""
    assert result["integrity"]["status"] == "verified_snapshot"
    assert json.loads((target / "latest_verified_publication.json").read_text())["commit_sha"] == receipt["commit_sha"]
    assert not list(target.rglob("*.gz"))
    assert not list(target.rglob("*.parts.json"))


def test_completed_journal_chunks_are_reused_and_old_tail_removed(tmp_path, monkeypatch):
    run, cfg, _ = prepare_run(tmp_path)
    (run / "posterior_history.jsonl").write_bytes(b"a"*(github.JOURNAL_CHUNK_BYTES + 20))
    transport = GitTransport()
    transport.install(monkeypatch)
    first = github._publish(run, cfg, "checkpoint", "fixture")
    entries1 = transport.remote_tree(None, None, None, first["commit_sha"], "results_v7/campaign_v6")
    old_chunks = sorted(x for x in entries1 if x.startswith("journal_chunks/posterior_history"))
    with (run / "posterior_history.jsonl").open("ab") as out:
        out.write(b"new evidence\n")
    start = len(transport.calls)
    second = github._publish(run, cfg, "checkpoint", "fixture")
    entries2 = transport.remote_tree(None, None, None, second["commit_sha"], "results_v7/campaign_v6")
    assert old_chunks[0] in entries2
    assert old_chunks[1] not in entries2
    updates = [x for method, _, payload in transport.calls[start:] if method == "POST" and payload and "base_tree" in payload for x in payload["tree"]]
    assert not any(x["path"].endswith(old_chunks[0]) for x in updates)
    assert any(x["path"].endswith(old_chunks[1]) and x["sha"] is None for x in updates)


def test_corrupt_compressed_chunk_is_rejected_without_partial_restore(tmp_path, monkeypatch):
    run, cfg, env = prepare_run(tmp_path)
    transport = GitTransport()
    transport.install(monkeypatch)
    first = github._publish(run, cfg, "checkpoint", "fixture")
    entries = transport.remote_tree(None, None, None, first["commit_sha"], "results_v7/campaign_v6")
    chunk = next(value for path, value in entries.items() if path.startswith("journal_chunks/"))
    transport.blobs[chunk["sha"]] = b"X" * chunk["size"]
    target = tmp_path / "corrupt_restore"
    with pytest.raises(ValueError, match="checksum"):
        restore.restore_run_from_github("owner/repo", "results_v7/campaign_v6", target,
            token="fixture", current_environment=env)
    assert not target.exists()
    assert not list(tmp_path.glob("corrupt_restore.restore-*"))


def test_transient_post_errors_retry_but_ref_timeout_stays_recoverable(monkeypatch):
    sleeps, calls = [], []
    class Reply:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"sha":"ok"}'
    def urlopen(request, timeout):
        calls.append(request.method)
        if len(calls) < 3:
            raise urllib.error.HTTPError(request.full_url, 502, "temporary", {}, io.BytesIO(b'{"message":"temporary"}'))
        return Reply()
    monkeypatch.setattr(github.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(github.time, "sleep", sleeps.append)
    assert github._request("fixture", "POST", "repos/owner/repo/git/blobs", {"content":"x"})["sha"] == "ok"
    assert calls == ["POST"]*3 and sleeps == [2,4]
    def timeout(request, timeout):
        calls.append(request.method)
        raise TimeoutError()
    calls.clear()
    monkeypatch.setattr(github.urllib.request, "urlopen", timeout)
    with pytest.raises(github.GitHubExportError, match="network"):
        github._request("fixture", "PATCH", "repos/owner/repo/git/refs/heads/main", {"sha":"ok"})
    assert calls == ["PATCH"]

