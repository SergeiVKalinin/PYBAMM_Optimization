"""Audited local recovery of the December 2026 FULL readout-boundary failure.

This module performs no GitHub writes and no simulations. A source migration
requires both the frozen original hash map and the notebook's explicitly
approved replacement map. Observations, prospective plans and traces are never
rewritten. Original source and failure metadata remain in a durable archive.
"""
from __future__ import annotations

import base64
import copy
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


PINNED_REPOSITORY = "SergeiVKalinin/PYBAMM_Optimization"
PINNED_COMMIT = "3900f4995b7b2bdac15b388e1ccaa6682220825d"
PINNED_RUN_ID = "20261224T211646Z_active_v2_full_42fbff"
PINNED_RESULTS_PATH = "4 Hypothesis Based Discovery/results_v2/" + PINNED_RUN_ID
REPAIR_ID = "20261224_rounding_boundary_v1"
FAILURE_MESSAGE = "A prescheduled observation_time_s must lie in (0, probe duration]."
ORIGINAL_SOURCE_HASHES = {
    "ah_actions.py": "74e6b8985703dc9df651c18b44b2133fc260077cc8dffbfa0a76b56347252b97",
    "ah_features.py": "d428104cba8efe79b192aca9bd41af7e5963794487f5eebd19ad74f2774b7341",
    "ah_github.py": "4d28ab6e6234d6560f2497a1566d186706661fcee6eaf2f8661607e15a4e5941",
    "ah_grammar.py": "c4d1a817833e8974a54d493303bec4b7ab02acbbc8167441d03ce1d833027b19",
    "ah_hypotheses.py": "5d3df91d999ed79b0c8d21d45b994373648add58136d7ff08b1f92a3e43448da",
    "ah_physics.py": "4dc304ec82cba6485f7b999480858b69773f17e453e2c8e86acc6277d4eb5846",
    "ah_reporting.py": "ed7e665205d23fc79a9561b64f1c5d4c6c47405eb6c184134eedfdfd7acdc578",
    "ah_run.py": "11a43a91522dbf1b03935660d7ed705e09ba64c5d50f143f9b7d53e2a7ac4203",
    "ah_search.py": "1f8481abe2c62a3867c79b084681516043e53ad7492cac8b4a076e5349cde7cf",
}
_CHANGED_MODULES = {"ah_physics.py", "ah_run.py"}
_ADDED_MODULES = {"ah_recovery.py"}
_JOURNALS = ("evaluations.jsonl", "planned_experiments.jsonl",
             "posterior_history.jsonl", "proposals.jsonl")
_METADATA = ("config.json", "manifest.json", "failure.json", "environment.json",
             "source_hashes.json", "publication_receipt.json", "calibration.json",
             "mechanisms.json", "budget.json", "checkpoint_restore_receipt.json")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _atomic_json(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def _safe_relative(value):
    value = str(value)
    path = PurePosixPath(value)
    if (not value or "\\" in value or "\x00" in value or path.is_absolute()
            or any(p in {"", ".", ".."} for p in value.split("/"))):
        raise ValueError("Unsafe checkpoint-relative path")
    return path


def _source_hashes(source_dir):
    source_dir = Path(source_dir)
    result = {}
    for path in sorted(source_dir.glob("ah_*.py")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Recovery refuses linked or nonregular source files")
        result[path.name] = _sha(path.read_bytes())
    return result


def _rows(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Required checkpoint journal is missing: " + path.name)
    result = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                result.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"Incomplete {path.name} at row {index}; recovery will not alter it") from exc
    return result


def _checkpoint_inventory(run_dir):
    """Validate durable rows and collect immutable evidence content digests."""
    run_dir = Path(run_dir)
    manifest = _json(run_dir / "manifest.json")
    evaluations = _rows(run_dir / "evaluations.jsonl")
    plans = _rows(run_dir / "planned_experiments.jsonl")
    for label, rows in [("evaluation", evaluations), ("plan", plans)]:
        ids = [row["candidate_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate identity in " + label + " journal")
    if manifest.get("observations") != len(evaluations):
        raise ValueError("Manifest observation count differs from durable journal")
    plan_ids = {row["candidate_id"] for row in plans}
    ids = {row["candidate_id"] for row in evaluations}
    if not ids <= plan_ids:
        raise ValueError("An observation has no durable prospective plan")
    digests = {}
    for name in _JOURNALS:
        _rows(run_dir / name)
        digests[name] = _sha((run_dir / name).read_bytes())
    for record in evaluations:
        if record.get("trace_path"):
            relative = _safe_relative(record["trace_path"])
            path = run_dir.joinpath(*relative.parts)
            if not path.is_file() or path.is_symlink():
                raise ValueError("Missing or linked observation trace: " + str(relative))
            digests[relative.as_posix()] = _sha(path.read_bytes())
    return {"observations": len(evaluations),
            "candidate_ids": [row["candidate_id"] for row in evaluations],
            "pending_plans": [row for row in plans if row["candidate_id"] not in ids],
            "evidence_sha256": digests}


def _validate_boundary_failure(run_dir, inventory):
    manifest = _json(Path(run_dir) / "manifest.json")
    failure = _json(Path(run_dir) / "failure.json")
    config = _json(Path(run_dir) / "config.json")
    if (manifest.get("status") != "failed" or failure.get("type") != "ValueError"
            or failure.get("message") != FAILURE_MESSAGE or config.get("profile") != "FULL"):
        raise ValueError("This repair applies only to the recorded FULL readout-boundary failure")
    pending = inventory["pending_plans"]
    if len(pending) != 1 or pending[0].get("stage") != "active":
        raise ValueError("Expected exactly one durable pending adaptive plan")
    protocol = pending[0]["protocol"]
    durations = [float(seg["duration_s"]) for seg in protocol["segments"]]
    # Python 3.12+ changed float sum accumulation. Use fsum to classify the
    # recorded represented durations consistently when restoring on 3.11 too:
    # this FULL plan's accurately summed horizon is one ULP below 600 seconds.
    horizon = math.fsum(durations)
    readout = float(protocol["observation_time_s"])
    if (not all(math.isfinite(value) and value > 0 for value in durations)
            or not math.isfinite(readout) or not 0 < readout - horizon <= 1e-9):
        raise ValueError("Pending plan does not exhibit the authorized floating-point boundary error")


def _check_target(source_dir, expected_old_hashes, approved_new_hashes):
    if expected_old_hashes != ORIGINAL_SOURCE_HASHES:
        raise ValueError("The expected original source map is not the audited nine-module release")
    if set(approved_new_hashes) != set(ORIGINAL_SOURCE_HASHES) | _ADDED_MODULES:
        raise ValueError("Approved repair must contain only the nine original modules and ah_recovery.py")
    if any(approved_new_hashes[name] != digest for name, digest in ORIGINAL_SOURCE_HASHES.items()
           if name not in _CHANGED_MODULES):
        raise ValueError("Repair changes a module outside the explicit physics/run allowlist")
    if any(approved_new_hashes[name] == ORIGINAL_SOURCE_HASHES[name] for name in _CHANGED_MODULES):
        raise ValueError("Both the boundary fix and pending-plan resume fix must be present")
    actual = _source_hashes(source_dir)
    if actual != approved_new_hashes:
        raise ValueError("Replacement source bytes differ from the notebook's approved source map")
    return actual


def migrate_rounding_repair(run_dir, source_dir, *, expected_old_hashes, approved_new_hashes):
    """Install only the reviewed local repair, with a recoverable provenance archive.

    Call only for an explicit resume. ``approved_new_hashes`` must be the
    notebook's embedded EXPECTED_MODULE_HASHES, never hashes invented at resume
    time. The receipt records the untouched scientific journals and original
    source bytes. If installation is interrupted, an unchanged prepared archive
    permits completion; arbitrary source or evidence changes are rejected.
    """
    run_dir, source_dir = Path(run_dir), Path(source_dir)
    approved_new_hashes = dict(approved_new_hashes)
    _check_target(source_dir, expected_old_hashes, approved_new_hashes)
    archive = run_dir / "source_migrations" / REPAIR_ID
    receipt_path = archive / "receipt.json"
    saved_map = _json(run_dir / "source_hashes.json")
    if not archive.exists() and saved_map == approved_new_hashes:
        if _source_hashes(run_dir / "source_code") != approved_new_hashes:
            raise ValueError("Compatible source map does not match the saved source bytes")
        return {"status": "already_compatible", "checked_utc": _utc(),
                "source_hashes": approved_new_hashes, "source_migration_required": False,
                "observations_rewritten": False, "remote_writes": False}
    if receipt_path.exists():
        receipt = _json(receipt_path)
        if (receipt.get("repair_id") != REPAIR_ID
                or receipt.get("old_source_hashes") != ORIGINAL_SOURCE_HASHES
                or receipt.get("new_source_hashes") != approved_new_hashes):
            raise ValueError("Existing recovery receipt does not authorize this source transition")
        if _source_hashes(archive / "source_code") != ORIGINAL_SOURCE_HASHES:
            raise ValueError("Archived original source is missing or has changed")
        for name, digest in receipt["archived_metadata_sha256"].items():
            if _sha((archive / name).read_bytes()) != digest:
                raise ValueError("Archived failure metadata changed: " + name)
        if receipt.get("status") == "completed":
            if saved_map != approved_new_hashes or _source_hashes(run_dir / "source_code") != approved_new_hashes:
                raise ValueError("Completed migration source bytes no longer match its receipt")
            return receipt
        if receipt.get("status") != "prepared" or saved_map not in (ORIGINAL_SOURCE_HASHES, approved_new_hashes):
            raise ValueError("Unrecognized partial migration state")
        inventory = _checkpoint_inventory(run_dir)
        if inventory["evidence_sha256"] != receipt["preserved_evidence_sha256"]:
            raise ValueError("Scientific journals or traces changed during an unfinished migration")
        current = _source_hashes(run_dir / "source_code")
        if not set(current) <= set(approved_new_hashes) or not set(ORIGINAL_SOURCE_HASHES) <= set(current):
            raise ValueError("Unexpected files in partial source migration")
        for name, digest in current.items():
            if digest not in {ORIGINAL_SOURCE_HASHES.get(name), approved_new_hashes[name]}:
                raise ValueError("Partial migration contains an unapproved source file: " + name)
    else:
        if archive.exists():
            raise ValueError("Recovery archive exists without a durable receipt; preserve it for inspection")
        if saved_map != ORIGINAL_SOURCE_HASHES or _source_hashes(run_dir / "source_code") != ORIGINAL_SOURCE_HASHES:
            raise ValueError("Saved source is not the exact audited original release")
        inventory = _checkpoint_inventory(run_dir)
        _validate_boundary_failure(run_dir, inventory)
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=REPAIR_ID + ".", dir=archive.parent))
        try:
            shutil.copytree(run_dir / "source_code", temporary / "source_code")
            metadata_hashes = {}
            for name in _METADATA:
                path = run_dir / name
                if path.exists():
                    if path.is_symlink() or not path.is_file():
                        raise ValueError("Recovery refuses linked metadata: " + name)
                    raw = path.read_bytes()
                    (temporary / name).write_bytes(raw)
                    metadata_hashes[name] = _sha(raw)
            changes = []
            for name in sorted(_CHANGED_MODULES | _ADDED_MODULES):
                before = (run_dir / "source_code" / name).read_text() if name in ORIGINAL_SOURCE_HASHES else ""
                after = (source_dir / name).read_text()
                diff_path = "diffs/" + name + ".diff"
                diff = "".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                    fromfile="original/" + name, tofile="repaired/" + name))
                (temporary / "diffs").mkdir(exist_ok=True)
                (temporary / diff_path).write_text(diff)
                changes.append({"path": name, "old_sha256": ORIGINAL_SOURCE_HASHES.get(name),
                                "new_sha256": approved_new_hashes[name], "unified_diff": diff_path,
                                "diff_sha256": _sha(diff.encode())})
            receipt = {"repair_id": REPAIR_ID, "status": "prepared", "prepared_utc": _utc(),
                "purpose": "Tolerate a sub-nanosecond representation error at the planned probe boundary and replay the already saved pending action",
                "archive_relative_path": archive.relative_to(run_dir).as_posix(),
                "old_source_hashes": copy.deepcopy(ORIGINAL_SOURCE_HASHES),
                "new_source_hashes": approved_new_hashes, "changes": changes,
                "archived_metadata_sha256": metadata_hashes,
                "preserved_evidence_sha256": inventory["evidence_sha256"],
                "preserved_observations": inventory["observations"],
                "preserved_candidate_ids": inventory["candidate_ids"],
                "pending_candidate_ids": [p["candidate_id"] for p in inventory["pending_plans"]],
                "scientific_settings_changed": False, "observations_rewritten": False,
                "remote_writes": False}
            _atomic_json(temporary / "receipt.json", receipt)
            os.replace(temporary, archive)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    for name in sorted(approved_new_hashes):
        data = (source_dir / name).read_bytes()
        if _sha(data) != approved_new_hashes[name]:
            raise ValueError("Approved source changed during installation")
        _atomic_bytes(run_dir / "source_code" / name, data)
    _atomic_json(run_dir / "source_hashes.json", approved_new_hashes)
    if _source_hashes(run_dir / "source_code") != approved_new_hashes:
        raise ValueError("Installed source verification failed; original archive is preserved")
    if _checkpoint_inventory(run_dir)["evidence_sha256"] != receipt["preserved_evidence_sha256"]:
        raise ValueError("Scientific evidence changed during source migration")
    receipt.update(status="completed", completed_utc=_utc())
    _atomic_json(receipt_path, receipt)
    _atomic_json(run_dir / "source_migration_receipt.json", receipt)
    return receipt


def _github_get_json(route, token):
    """GET only; no token is persisted or included in errors."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "PyBaMM-Checkpoint-Recovery",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request("https://api.github.com/" + route.lstrip("/"), headers=headers, method="GET")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"Checkpoint restore GET failed (GitHub HTTP {exc.code}); destination was not replaced") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError("Checkpoint restore network request failed; destination was not replaced") from None


def _restore_split_files(staging):
    """Reassemble the exporter's declared oversized files, verifying every part."""
    index = staging / "github_large_files.json"
    if not index.exists():
        return []
    restored = []
    for item in _json(index).get("split_artifacts", []):
        relative = _safe_relative(item["original_path"])
        destination = staging.joinpath(*relative.parts)
        if destination.exists():
            raise ValueError("Split-file manifest would overwrite an existing checkpoint artifact")
        digest = hashlib.sha256()
        total = 0
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            for part in item["parts"]:
                part_path = staging.joinpath(*_safe_relative(part["path"]).parts)
                raw = part_path.read_bytes()
                if len(raw) != part["bytes"] or _sha(raw) != part["sha256"]:
                    raise ValueError("Split checkpoint part failed integrity verification")
                stream.write(raw)
                digest.update(raw)
                total += len(raw)
        if total != item["original_bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError("Reconstructed checkpoint file failed integrity verification")
        restored.append({"path": relative.as_posix(), "sha256": digest.hexdigest(), "bytes": total})
    return restored


def _github_raw_bytes(relative):
    """Fetch immutable public content without spending one API request per file."""
    path = PINNED_RESULTS_PATH + "/" + relative.as_posix()
    url = ("https://raw.githubusercontent.com/" + PINNED_REPOSITORY + "/" + PINNED_COMMIT
           + "/" + urllib.parse.quote(path, safe="/"))
    request = urllib.request.Request(url, headers={"User-Agent": "PyBaMM-Checkpoint-Recovery"}, method="GET")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"Checkpoint public content GET failed (HTTP {exc.code}); destination was not replaced") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError("Checkpoint public content request failed; destination was not replaced") from None


def restore_pinned_checkpoint(run_dir, token=None):
    """Restore the specified failed FULL checkpoint locally from its pinned commit.

    The destination must not exist. All downloads occur in a sibling staging
    directory, with Git blob identities, source hashes and durable observations
    verified before atomic installation. Uses the existing notebook secret
    getter when no token is supplied; public GET requests also work without one.
    """
    run_dir = Path(run_dir)
    if run_dir.exists() or run_dir.is_symlink():
        raise ValueError("Restore refuses an existing destination; resume it directly or choose an absent path")
    if token is None:
        from ah_github import github_token
        token = github_token()
    route = "repos/" + PINNED_REPOSITORY
    commit = _github_get_json(route + "/git/commits/" + PINNED_COMMIT, token)
    if commit.get("sha") != PINNED_COMMIT:
        raise ValueError("GitHub returned a different checkpoint commit")
    tree_sha = commit["tree"]["sha"]
    for component in _safe_relative(PINNED_RESULTS_PATH).parts:
        tree = _github_get_json(route + "/git/trees/" + tree_sha, token)
        if tree.get("truncated"):
            raise ValueError("Truncated Git tree cannot establish complete checkpoint provenance")
        entries = [e for e in tree["tree"] if e["path"] == component and e["type"] == "tree"]
        if len(entries) != 1:
            raise ValueError("Pinned checkpoint directory is missing or ambiguous")
        tree_sha = entries[0]["sha"]
    tree = _github_get_json(route + "/git/trees/" + tree_sha + "?recursive=1", token)
    if tree.get("truncated"):
        raise ValueError("Truncated checkpoint file listing; no partial restore is installed")
    entries = []
    seen = set()
    for entry in tree["tree"]:
        relative = _safe_relative(entry["path"])
        if entry["type"] == "tree":
            continue
        if entry["type"] != "blob" or entry.get("mode") not in {"100644", "100755"}:
            raise ValueError("Checkpoint contains a link, submodule or unsupported entry")
        if relative.as_posix() in seen or not re.fullmatch(r"[0-9a-f]{40}", entry["sha"]):
            raise ValueError("Invalid or duplicate checkpoint blob identity")
        seen.add(relative.as_posix())
        entries.append((relative, entry))
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=run_dir.name + ".restore-", dir=run_dir.parent))
    try:
        blobs = []
        for relative, entry in entries:
            if token:
                blob = _github_get_json(route + "/git/blobs/" + entry["sha"], token)
                if blob.get("sha") != entry["sha"] or blob.get("encoding") != "base64":
                    raise ValueError("GitHub blob identity or encoding differs from the pinned tree")
                raw = base64.b64decode("".join(blob["content"].split()), validate=True)
            else:
                raw = _github_raw_bytes(relative)
            git_digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            if git_digest != entry["sha"] or ("size" in entry and len(raw) != entry["size"]):
                raise ValueError("Downloaded Git blob content failed integrity verification")
            destination = staging.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            blobs.append({"path": relative.as_posix(), "git_blob_sha": git_digest,
                          "sha256": _sha(raw), "bytes": len(raw)})
        split_files = _restore_split_files(staging)
        if (_json(staging / "source_hashes.json") != ORIGINAL_SOURCE_HASHES
                or _source_hashes(staging / "source_code") != ORIGINAL_SOURCE_HASHES):
            raise ValueError("Pinned checkpoint does not contain the audited original source release")
        inventory = _checkpoint_inventory(staging)
        _validate_boundary_failure(staging, inventory)
        manifest = _json(staging / "manifest.json")
        if (manifest.get("run_id") != PINNED_RUN_ID or inventory["observations"] != 34
                or [p["candidate_id"] for p in inventory["pending_plans"]]
                   != ["hold_seed42_information_round003"]):
            raise ValueError("Pinned checkpoint does not match the expected 34-observation FULL failure")
        receipt = {"status": "restored", "restored_utc": _utc(), "repository": PINNED_REPOSITORY,
            "commit_sha": PINNED_COMMIT, "repository_path": PINNED_RESULTS_PATH,
            "checkpoint_tree_sha": tree_sha, "destination": str(run_dir),
            "downloaded_blobs": blobs, "reconstructed_split_files": split_files,
            "observations_preserved": inventory["observations"],
            "preserved_evidence_sha256": inventory["evidence_sha256"],
            "pending_candidate_ids": [p["candidate_id"] for p in inventory["pending_plans"]],
            "remote_writes": False}
        _atomic_json(staging / "checkpoint_restore_receipt.json", receipt)
        if run_dir.exists():
            raise ValueError("Restore destination appeared during download; refusing replacement")
        os.replace(staging, run_dir)
        return receipt
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
