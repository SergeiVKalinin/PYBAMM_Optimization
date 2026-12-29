"""Offline regressions for durable publication through concurrent Git updates.

Run with ``python -m unittest discover -s recovery_work/tests -v``.
The fake implements the Git-data operations and ancestry that matter here; no
credential, network access, or scientific simulation dependencies are needed.
"""

from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import parse_qs, unquote, urlsplit


SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import ah_github


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


class FakeGitHub:
    """A small immutable object store with fast-forward-only branch updates."""

    repository = "example/checkpoints"
    branch = "main"

    def __init__(self, files=None):
        self.route = "repos/" + self.repository
        self.blobs = {}
        self.trees = {}
        self.tree_entries = {}
        self.commits = {}
        self.blob_uploads = Counter()
        self.patch_attempts = []
        self.ref_updates = []
        self.candidate_commits = []
        self.concurrent_commits = []
        self.before_patch = None
        self.after_blob_upload = None
        initial = {"README.md": b"Existing repository content.\n"}
        initial.update(files or {})
        flat = {path: self.store_blob(data) for path, data in initial.items()}
        self.head = self.store_commit(self.store_tree(flat), [])

    def store_blob(self, data):
        sha = blob_sha(data)
        self.blobs[sha] = data
        return sha

    def store_tree(self, flat):
        """Store flattened trees plus GitHub's immediate-child representation."""
        flat = dict(flat)
        serialized = json.dumps(sorted(flat.items()), separators=(",", ":")).encode()
        sha = hashlib.sha1(b"tree\0" + serialized).hexdigest()
        self.trees[sha] = flat
        directories = {}
        entries = []
        for path, value in sorted(flat.items()):
            if "/" in path:
                directory, rest = path.split("/", 1)
                directories.setdefault(directory, {})[rest] = value
            else:
                entries.append({"path": path, "type": "blob", "mode": "100644", "sha": value})
        for directory, contents in sorted(directories.items()):
            entries.append({"path": directory, "type": "tree", "mode": "040000",
                            "sha": self.store_tree(contents)})
        self.tree_entries[sha] = entries
        return sha

    def store_commit(self, tree, parents, message="Concurrent repository update"):
        serialized = json.dumps([tree, parents, message, len(self.commits)]).encode()
        sha = hashlib.sha1(b"commit\0" + serialized).hexdigest()
        self.commits[sha] = {"sha": sha, "tree": {"sha": tree},
                             "parents": [{"sha": parent} for parent in parents]}
        return sha

    def tree_at(self, commit=None):
        return self.trees[self.commits[commit or self.head]["tree"]["sha"]]

    def read(self, path, commit=None):
        return self.blobs[self.tree_at(commit)[path]]

    def is_ancestor(self, ancestor, descendant):
        pending = [descendant]
        seen = set()
        while pending:
            sha = pending.pop()
            if sha == ancestor:
                return True
            if sha not in seen:
                seen.add(sha)
                pending.extend(parent["sha"] for parent in self.commits[sha]["parents"])
        return False

    def advance(self, changes):
        flat = dict(self.tree_at())
        for path, data in changes.items():
            if data is None:
                flat.pop(path, None)
            else:
                flat[path] = self.store_blob(data)
        self.head = self.store_commit(self.store_tree(flat), [self.head])
        self.concurrent_commits.append(self.head)
        return self.head

    def update_ref(self, candidate):
        if not self.is_ancestor(self.head, candidate):
            raise ah_github.GitHubExportError(
                "GitHub HTTP 422: Update is not a fast forward", status=422)
        self.head = candidate
        self.ref_updates.append(candidate)

    def request(self, token, method, route, payload=None, retries=2):
        parsed = urlsplit(route)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        if method == "GET" and path == self.route:
            return {"archived": False, "permissions": {"push": True}}
        if method == "GET" and path == self.route + "/git/ref/heads/" + self.branch:
            return {"object": {"sha": self.head}}
        if method == "GET" and path.startswith(self.route + "/git/commits/"):
            return self.commits[path.rsplit("/", 1)[1]]
        if method == "GET" and path.startswith(self.route + "/git/trees/"):
            sha = path.rsplit("/", 1)[1]
            if query.get("recursive") == ["1"]:
                entries = [{"path": name, "type": "blob", "mode": "100644", "sha": value}
                           for name, value in sorted(self.trees[sha].items())]
            else:
                entries = self.tree_entries[sha]
            return {"sha": sha, "tree": entries, "truncated": False}
        if method == "GET" and path.startswith(self.route + "/contents/"):
            relative = path[len(self.route + "/contents/"):]
            ref = query.get("ref", [self.head])[0]
            ref = self.head if ref == self.branch else ref
            if relative not in self.tree_at(ref):
                raise ah_github.GitHubExportError("GitHub HTTP 404: Not Found", status=404)
            data = self.read(relative, ref)
            return {"content": base64.b64encode(data).decode("ascii"),
                    "encoding": "base64", "sha": blob_sha(data)}
        if method == "GET" and path.startswith(self.route + "/compare/"):
            base, latest = path[len(self.route + "/compare/"):].split("...", 1)
            if base == latest:
                status, merge_base = "identical", base
            elif self.is_ancestor(base, latest):
                status, merge_base = "ahead", base
            elif self.is_ancestor(latest, base):
                status, merge_base = "behind", latest
            else:
                status, merge_base = "diverged", None
            return {"status": status, "base_commit": {"sha": base},
                    "merge_base_commit": {"sha": merge_base},
                    "ahead_by": int(status in {"ahead", "diverged"}),
                    "behind_by": int(status in {"behind", "diverged"})}
        if method == "POST" and path == self.route + "/git/blobs":
            assert payload["encoding"] == "base64"
            sha = self.store_blob(base64.b64decode(payload["content"]))
            self.blob_uploads[sha] += 1
            if self.after_blob_upload:
                self.after_blob_upload(self, sha)
            return {"sha": sha}
        if method == "POST" and path == self.route + "/git/trees":
            flat = dict(self.trees[payload["base_tree"]])
            for change in payload["tree"]:
                assert change["type"] == "blob"
                if change["sha"] is None:
                    flat.pop(change["path"], None)
                else:
                    assert change["sha"] in self.blobs
                    flat[change["path"]] = change["sha"]
            return {"sha": self.store_tree(flat)}
        if method == "POST" and path == self.route + "/git/commits":
            sha = self.store_commit(payload["tree"], payload["parents"], payload["message"])
            self.candidate_commits.append(sha)
            return {"sha": sha}
        if method == "PATCH" and path == self.route + "/git/refs/heads/" + self.branch:
            assert payload.get("force") is False, "A publication must never force-push."
            candidate = payload["sha"]
            self.patch_attempts.append(candidate)
            if self.before_patch:
                self.before_patch(self, candidate)
            self.update_ref(candidate)
            return {"object": {"sha": self.head}}
        raise AssertionError(f"Unexpected fake GitHub request: {method} {route}")


class PublicationRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name) / "run-v7-regression"
        self.run_dir.mkdir()
        self.manifest = {"run_id": self.run_dir.name, "created_utc": "2026-01-01T00:00:00Z",
                         "physical_outcomes_durable": 4, "physical_attempts_total": 4,
                         "observations": 4, "status": "running"}
        self.cfg = {"github": {"repository": FakeGitHub.repository, "branch": FakeGitHub.branch,
                               "results_path": "results_v7", "max_commit_retries": 3}}
        fixtures = {"manifest.json": self.manifest, "config.json": {"simulation": "test-fixture"},
                    "environment.json": {"python": "test-runtime"},
                    "source_hashes.json": {"ah_run.py": "fixture-source-hash"}}
        for name, value in fixtures.items():
            (self.run_dir / name).write_text(json.dumps(value, sort_keys=True) + "\n")
        (self.run_dir / "physical_outcomes.jsonl").write_bytes(b'{"attempt":1,"durable":true}\n')
        (self.run_dir / "notes.txt").write_bytes(b"A local checkpoint artifact.\n")
        self.destination = "results_v7/" + self.run_dir.name
        self.manifest_path = self.destination + "/manifest.json"
        self.api = FakeGitHub()
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(ah_github, "_request", self.api.request).start()
        mock.patch.object(ah_github.time, "sleep", return_value=None).start()

    def publish(self):
        return ah_github._publish(self.run_dir, self.cfg, "checkpoint", "unused-test-token")

    def assert_manifest_published(self, result):
        self.assertEqual(result["status"], "published")
        self.assertTrue(result["manifest_verified"])
        self.assertTrue(self.api.is_ancestor(result["commit_sha"], self.api.head))
        self.assertEqual(self.api.read(self.manifest_path, result["commit_sha"]),
                         (self.run_dir / "manifest.json").read_bytes())
        index = json.loads((self.run_dir / ".github_committed_index.json").read_text())
        self.assertEqual(index["commit_sha"], result["commit_sha"])

    def test_non_fast_forward_422_rebases_without_losing_concurrent_tree_changes(self):
        concurrent_path = "docs/concurrent-edit.txt"
        concurrent_bytes = b"An unrelated contributor's durable edit.\n"
        raced = []

        def race_once(api, candidate):
            if not raced:
                raced.append(api.advance({concurrent_path: concurrent_bytes}))

        self.api.before_patch = race_once
        result = self.publish()

        self.assert_manifest_published(result)
        self.assertEqual(self.api.read("README.md"), b"Existing repository content.\n")
        self.assertEqual(self.api.read(concurrent_path), concurrent_bytes)
        self.assertTrue(self.api.is_ancestor(raced[0], result["commit_sha"]))
        self.assertNotEqual(self.api.patch_attempts[0], result["commit_sha"])
        self.assertTrue(all(count == 1 for count in self.api.blob_uploads.values()),
                        "Immutable blob objects should be reused while rebasing.")

    def test_repeated_reference_races_are_bounded_and_leave_local_checkpoint_intact(self):
        original_manifest = (self.run_dir / "manifest.json").read_bytes()

        def race_every_time(api, candidate):
            name = f"concurrent/edit-{len(api.concurrent_commits)}.txt"
            api.advance({name: b"Keep this concurrent update.\n"})

        self.api.before_patch = race_every_time
        with self.assertRaises(ah_github.GitHubExportError):
            self.publish()

        self.assertGreater(len(self.api.patch_attempts), 0)
        self.assertLessEqual(len(self.api.patch_attempts), self.cfg["github"]["max_commit_retries"])
        self.assertFalse(self.api.ref_updates)
        self.assertNotIn(self.manifest_path, self.api.tree_at())
        self.assertFalse((self.run_dir / ".github_committed_index.json").exists())
        self.assertTrue((self.run_dir / ".github_blob_cache.json").exists())
        self.assertEqual((self.run_dir / "manifest.json").read_bytes(), original_manifest)
        for index in range(len(self.api.concurrent_commits)):
            self.assertEqual(self.api.read(f"concurrent/edit-{index}.txt"),
                             b"Keep this concurrent update.\n")

    def test_unrelated_422_fails_promptly_even_when_branch_has_advanced(self):
        def validation_error(api, candidate):
            api.advance({"docs/other-update.txt": b"Independent branch update.\n"})
            raise ah_github.GitHubExportError("GitHub HTTP 422: Validation Failed", status=422)

        self.api.before_patch = validation_error
        with self.assertRaisesRegex(ah_github.GitHubExportError, "Validation Failed"):
            self.publish()

        self.assertEqual(len(self.api.patch_attempts), 1,
                         "An unrelated validation failure is not a retryable ref race.")
        self.assertFalse(self.api.ref_updates)
        self.assertNotIn(self.manifest_path, self.api.tree_at())
        self.assertFalse((self.run_dir / ".github_committed_index.json").exists())

    def test_lost_success_response_recognizes_candidate_ancestor_without_overwrite(self):
        self._assert_applied_but_failed_response_is_recognized(status=None)

    def test_applied_patch_then_502_recognizes_candidate_ancestor_without_overwrite(self):
        self._assert_applied_but_failed_response_is_recognized(status=502)

    def _assert_applied_but_failed_response_is_recognized(self, status):
        # An already-durable publication must be recognized even when there is
        # no commit retry left; success does not consume another write attempt.
        self.cfg["github"]["max_commit_retries"] = 1
        accepted = []
        descendant = []

        def accepted_but_response_lost(api, candidate):
            if not accepted:
                api.update_ref(candidate)
                accepted.append(candidate)
                descendant.append(api.advance({"docs/after-publication.txt":
                                               b"Committed after the publication succeeded.\n"}))
                message = ("GitHub network request failed; local results are preserved."
                           if status is None else "GitHub HTTP 502: Bad Gateway")
                raise ah_github.GitHubExportError(message, status=status)

        self.api.before_patch = accepted_but_response_lost
        result = self.publish()

        self.assert_manifest_published(result)
        self.assertEqual(self.api.head, descendant[0])
        self.assertTrue(self.api.is_ancestor(accepted[0], self.api.head))
        self.assertEqual(self.api.ref_updates, accepted,
                         "A verified ancestor must not trigger another branch update.")
        self.assertEqual(self.api.candidate_commits, accepted,
                         "A successful publication must not create a replacement commit.")
        self.assertEqual(self.api.read("docs/after-publication.txt"),
                         b"Committed after the publication succeeded.\n")

    def test_502_before_reference_update_can_retry_and_publish(self):
        original_head = self.api.head
        failed_candidates = []

        def unavailable_once(api, candidate):
            if not failed_candidates:
                failed_candidates.append(candidate)
                raise ah_github.GitHubExportError("GitHub HTTP 502: Bad Gateway", status=502)

        self.api.before_patch = unavailable_once
        result = self.publish()

        self.assert_manifest_published(result)
        self.assertEqual(self.api.ref_updates, [result["commit_sha"]])
        self.assertNotEqual(self.api.head, original_head)
        self.assertGreater(len(self.api.patch_attempts), 1,
                           "An unapplied failed request requires another reference update attempt.")
        self.assertEqual(self.api.read("README.md"), b"Existing repository content.\n")
        self.assertTrue(all(count == 1 for count in self.api.blob_uploads.values()))

    def test_existing_newer_same_run_outcomes_are_not_overwritten(self):
        newer = dict(self.manifest, physical_outcomes_durable=5)
        newer_bytes = json.dumps(newer, sort_keys=True).encode()
        remote_head = self.api.advance({self.manifest_path: newer_bytes})

        with self.assertRaisesRegex(ah_github.GitHubExportError, "newer outcomes"):
            self.publish()

        self.assertEqual(self.api.head, remote_head)
        self.assertEqual(self.api.read(self.manifest_path), newer_bytes)
        self.assertFalse(self.api.ref_updates)
        self.assertFalse((self.run_dir / ".github_committed_index.json").exists())

    def test_newer_same_run_outcomes_arriving_during_upload_are_not_overwritten(self):
        newer = dict(self.manifest, physical_outcomes_durable=9)
        newer_bytes = json.dumps(newer, sort_keys=True).encode()
        advanced = []

        def advance_during_upload(api, sha):
            if not advanced:
                advanced.append(api.advance({self.manifest_path: newer_bytes,
                                             "docs/during-upload.txt": b"Concurrent work.\n"}))

        self.api.after_blob_upload = advance_during_upload
        with self.assertRaisesRegex(ah_github.GitHubExportError, "newer outcomes"):
            self.publish()

        self.assertEqual(self.api.head, advanced[0])
        self.assertEqual(self.api.read(self.manifest_path), newer_bytes)
        self.assertEqual(self.api.read("docs/during-upload.txt"), b"Concurrent work.\n")
        self.assertFalse(self.api.ref_updates)
        self.assertFalse((self.run_dir / ".github_committed_index.json").exists())

    def test_blob_cache_is_reusable_after_failed_publication(self):
        def fail_validation(api, candidate):
            raise ah_github.GitHubExportError("GitHub HTTP 422: Validation Failed", status=422)

        self.api.before_patch = fail_validation
        with self.assertRaises(ah_github.GitHubExportError):
            self.publish()

        cache_path = self.run_dir / ".github_blob_cache.json"
        failed_cache = json.loads(cache_path.read_text())
        self.assertFalse((self.run_dir / ".github_committed_index.json").exists())
        stable_entries = {path: entry for path, entry in failed_cache["blobs"].items()
                          if path != "checkpoint_integrity.json"}
        self.assertIn("manifest.json", stable_entries)
        self.assertTrue(any(path.startswith("journal_chunks/") for path in stable_entries))
        uploads_before = dict(self.api.blob_uploads)

        self.api.before_patch = None
        result = self.publish()

        self.assert_manifest_published(result)
        saved_cache = json.loads(cache_path.read_text())
        for path, entry in stable_entries.items():
            self.assertEqual(saved_cache["blobs"][path], entry)
            self.assertEqual(self.api.blob_uploads[entry["sha"]], uploads_before[entry["sha"]],
                             f"Cached immutable blob was needlessly reuploaded: {path}")


if __name__ == "__main__":
    unittest.main()
