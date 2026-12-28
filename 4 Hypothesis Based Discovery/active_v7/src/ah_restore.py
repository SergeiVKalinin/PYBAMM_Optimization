"""Verified local/commit-pinned recovery for any V7 study checkpoint.

Recovery never migrates scientific settings or sources. Remote files are staged,
verified and installed atomically; credentials are never written to artifacts.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlparse


INTEGRITY_NAME = "checkpoint_integrity.json"
CRITICAL_PACKAGES = ("numpy", "scipy", "torch", "pybamm", "pybammsolvers", "casadi")
EXCLUDED_NAMES = {INTEGRITY_NAME, "publication_receipt.json", ".github_blob_cache.json",
                  "restore_receipt.json", "github_large_files.json", ".github_committed_index.json",
                  "latest_verified_publication.json"}


def sha256_file(path, size=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        remaining = size
        while remaining is None or remaining > 0:
            block = stream.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
        if remaining not in (None, 0):
            raise ValueError("Artifact is shorter than its verified checkpoint prefix")
    return digest.hexdigest()


def science_signature(cfg):
    payload = {k: v for k, v in cfg.items() if k not in {"github", "run_id"}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _relative(value):
    value = str(value)
    path = PurePosixPath(value)
    if (not value or "\\" in value or path.is_absolute()
            or any(part in {"", ".", ".."} for part in value.split("/"))):
        raise ValueError("Unsafe checkpoint artifact path")
    return path.as_posix()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def write_integrity_manifest(run_dir):
    """Describe an immutable publication snapshot, excluding transport metadata."""
    root = Path(run_dir)
    files = {}
    for path in sorted(root.rglob("*")):
        if (not path.is_file() or path.is_symlink() or path.name in EXCLUDED_NAMES
                or path.suffix in {".tmp", ".pyc", ".zip"}
                or any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in path.relative_to(root).parts)):
            continue
        relative = path.relative_to(root).as_posix()
        files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    required = {"manifest.json", "config.json", "environment.json", "source_hashes.json"}
    if not required.issubset(files):
        raise ValueError("Checkpoint must contain manifest, configuration, environment and source hashes")
    cfg = json.loads((root / "config.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    value = {"schema_version": "active-hypotheses-checkpoint-1", "run_id": manifest["run_id"],
             "science_signature": science_signature(cfg), "status": manifest.get("status"),
             "created_utc": datetime.now(timezone.utc).isoformat(), "files": files}
    _atomic_json(root / INTEGRITY_NAME, value)
    return value


def verify_integrity(run_dir, allow_local_progress=False):
    """Verify a snapshot, or immutable files and append-only local progress.

    Local crash recovery can legitimately contain journal rows after the last
    publication. Their saved prefix must remain intact; newer traces are also
    checked against per-row hashes when available. Scientific/source/environment
    compatibility is checked separately before any resume mutation.
    """
    root = Path(run_dir)
    index_path = root / INTEGRITY_NAME
    if not index_path.exists():
        if allow_local_progress:
            return {"status": "local_prepublication", "verified_files": 0}
        raise ValueError("No checkpoint_integrity.json; this is not a verified V7 checkpoint")
    index = json.loads(index_path.read_text())
    if index.get("schema_version") != "active-hypotheses-checkpoint-1":
        raise ValueError("Unsupported checkpoint integrity schema")
    immutable_roots = {"source_code", "traces", "candidate_pools", "seed_designs", "campaign_designs", "frozen_forecasts"}
    immutable_names = {"config.json", "environment.json", "source_hashes.json"}
    verified = 0
    for name, expected in index["files"].items():
        relative = _relative(name)
        path = root / relative
        immutable = PurePosixPath(relative).parts[0] in immutable_roots or relative in immutable_names
        append_only = relative.endswith(".jsonl")
        if allow_local_progress and not immutable and not append_only:
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing or unsafe checkpoint artifact: " + relative)
        expected_size = int(expected["bytes"])
        actual_size = path.stat().st_size
        if allow_local_progress and append_only:
            if actual_size < expected_size or sha256_file(path, expected_size) != expected["sha256"]:
                raise ValueError("Checkpoint journal prefix differs: " + relative)
        elif actual_size != expected_size or sha256_file(path) != expected["sha256"]:
            raise ValueError("Checkpoint SHA256/size mismatch: " + relative)
        verified += 1
    return {"status": "verified_local_progress" if allow_local_progress else "verified_snapshot",
            "verified_files": verified, "run_id": index.get("run_id")}


def verify_resume_compatibility(run_dir, cfg, source_dir, current_environment, notebook_code=None):
    root = Path(run_dir)
    saved_cfg = json.loads((root / "config.json").read_text())
    if science_signature(saved_cfg) != science_signature(cfg):
        raise ValueError("Resume requires identical scientific settings; use a new run for changed settings")
    saved_sources = json.loads((root / "source_hashes.json").read_text())
    if notebook_code is not None:
        current_sources = {"ah_notebook.py": hashlib.sha256(notebook_code.encode("utf-8")).hexdigest()}
    else:
        supplied_root = Path(source_dir) if source_dir is not None else root / "source_code"
        current_sources = {p.name: sha256_file(p) for p in sorted(supplied_root.glob("ah_*.py"))}
    archived_sources = {p.name: sha256_file(p) for p in sorted((root / "source_code").glob("ah_*.py"))}
    if not saved_sources or saved_sources != current_sources or saved_sources != archived_sources:
        raise ValueError("Resume source hashes differ; use the same notebook code or start a new run")
    saved_environment = json.loads((root / "environment.json").read_text())
    problems = []
    if saved_environment.get("python", "").split(".")[:2] != current_environment.get("python", "").split(".")[:2]:
        problems.append("Python major/minor")
    for name in CRITICAL_PACKAGES:
        old = saved_environment.get("packages", {}).get(name)
        current = current_environment.get("packages", {}).get(name)
        if old != current:
            problems.append(f"{name}: archived {old}, current {current}")
    if problems:
        raise ValueError("Resume environment is incompatible: " + "; ".join(problems))
    return {"source_hashes_verified": True, "environment_compatible": True,
            "science_signature": science_signature(cfg)}


def verify_journal_traces(run_dir, records):
    root = Path(run_dir)
    checked = {}
    ids = set()
    for row in records:
        cid = row["candidate_id"]
        if cid in ids:
            raise ValueError("Duplicate durable candidate ID: " + cid)
        ids.add(cid)
        path = row.get("trace_path")
        if not path:
            continue
        relative = _relative(path)
        target = root / relative
        if not target.is_file() or target.is_symlink():
            raise ValueError("Missing referenced physical trace: " + relative)
        digest = row.get("trace_sha256")
        if digest:
            if relative not in checked:
                checked[relative] = sha256_file(target)
            actual = checked[relative]
            if actual != digest:
                raise ValueError("Physical trace checksum mismatch: " + relative)
    return {"records_checked": len(records), "trace_checksums_verified": len(checked)}


def _remote_tree(request, token, repository, commit_sha, run_path):
    route = "repos/" + repository
    commit = request(token, "GET", route + "/git/commits/" + commit_sha)
    tree_sha = commit["tree"]["sha"]
    for part in PurePosixPath(_relative(run_path)).parts:
        tree = request(token, "GET", route + "/git/trees/" + tree_sha)
        matching = [entry for entry in tree["tree"] if entry["path"] == part and entry["type"] == "tree"]
        if len(matching) != 1:
            raise ValueError("Checkpoint directory is absent at the pinned commit")
        tree_sha = matching[0]["sha"]
    tree = request(token, "GET", route + "/git/trees/" + tree_sha + "?recursive=1")
    if tree.get("truncated"):
        raise ValueError("GitHub checkpoint tree is truncated; restore from its complete results ZIP instead")
    return {entry["path"]: entry for entry in tree["tree"] if entry["type"] == "blob"}


def _restore_chunked_journal(staging, relative, expected, download):
    """Rebuild a canonical JSONL journal from verified compressed byte chunks."""
    metadata_path = download(relative + ".chunks.json")
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("schema_version") != "jsonl-gzip-chunks-1"
            or metadata.get("original_path") != relative
            or metadata.get("sha256") != expected["sha256"]
            or int(metadata.get("original_bytes", -1)) != int(expected["bytes"])):
        raise ValueError("Chunked-journal metadata does not match the integrity manifest")
    original = staging / _relative(relative)
    original.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with original.open("wb") as output:
        for chunk in metadata["chunks"]:
            name = _relative(chunk["path"])
            if not name.startswith("journal_chunks/" + relative + "/"):
                raise ValueError("Chunked-journal part is outside its declared journal")
            path = download(name)
            if path.stat().st_size != int(chunk["bytes"]) or sha256_file(path) != chunk["sha256"]:
                raise ValueError("Compressed journal chunk checksum mismatch")
            length = int(chunk["uncompressed_bytes"])
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Invalid uncompressed journal chunk size")
            with gzip.open(path, "rb") as stream:
                data = stream.read(length + 1)
            if len(data) != length or hashlib.sha256(data).hexdigest() != chunk["uncompressed_sha256"]:
                raise ValueError("Decompressed journal chunk checksum mismatch")
            output.write(data)
            total += length
            path.unlink()
    if total != int(expected["bytes"]) or sha256_file(original) != expected["sha256"]:
        raise ValueError("Reconstructed journal differs from the integrity manifest")
    metadata_path.unlink()


def restore_run_from_github(repository, run_path, destination, ref="main", token=None,
                            source_dir=None, expected_config=None, current_environment=None, notebook_code=None):
    """Restore one run at the latest commit of ref, pinned before any download."""
    from ah_github import _request, github_token
    from ah_reporting import environment_info
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Repository must have the form owner/name")
    run_path = _relative(run_path)
    target = Path(destination).resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError("Restore destination must be absent or empty; existing local work is preserved")
    credential = token or github_token() or ""
    route = "repos/" + repository
    # The commit endpoint accepts a branch, tag or full SHA. Every subsequent
    # request uses its immutable SHA, never a moving branch reference.
    pinned = _request(credential, "GET", route + "/commits/" + quote(str(ref), safe=""))["sha"]
    entries = _remote_tree(_request, credential, repository, pinned, run_path)
    if INTEGRITY_NAME not in entries:
        raise ValueError("The requested result directory has no verified V7 checkpoint manifest")
    staging = target.with_name(target.name + ".restore-" + uuid.uuid4().hex[:10])
    staging.mkdir(parents=True, exist_ok=False)
    try:
        def download(relative):
            name = _relative(relative)
            entry = entries.get(name)
            if entry is None or entry.get("mode") == "120000":
                raise ValueError("Missing or unsafe remote artifact: " + name)
            blob = _request(credential, "GET", route + "/git/blobs/" + entry["sha"])
            if blob.get("encoding") != "base64":
                raise ValueError("Unsupported GitHub blob encoding")
            data = base64.b64decode(blob["content"], validate=False)
            if len(data) != int(entry.get("size", len(data))):
                raise ValueError("Remote artifact length differs: " + name)
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return path
        index = json.loads(download(INTEGRITY_NAME).read_text())
        for relative, expected in index["files"].items():
            relative = _relative(relative)
            if relative + ".chunks.json" in entries:
                _restore_chunked_journal(staging, relative, expected, download)
            elif relative in entries:
                download(relative)
            else:
                metadata = json.loads(download(relative + ".parts.json").read_text())
                if metadata.get("original_path") != relative or metadata.get("sha256") != expected["sha256"]:
                    raise ValueError("Split-artifact metadata does not match the integrity manifest")
                original = staging / relative
                original.parent.mkdir(parents=True, exist_ok=True)
                with original.open("wb") as output:
                    for part in metadata["parts"]:
                        path = download(part["path"])
                        if path.stat().st_size != int(part["bytes"]) or sha256_file(path) != part["sha256"]:
                            raise ValueError("Split-artifact part checksum mismatch")
                        with path.open("rb") as stream:
                            shutil.copyfileobj(stream, output)
                        path.unlink()
                (staging / (relative + ".parts.json")).unlink()
        integrity = verify_integrity(staging)
        saved_cfg = json.loads((staging / "config.json").read_text())
        compatible = verify_resume_compatibility(staging, expected_config or saved_cfg,
            source_dir or staging / "source_code", current_environment or environment_info(), notebook_code=notebook_code)
        rows = [json.loads(line) for line in (staging / "evaluations.jsonl").read_text().splitlines() if line.strip()] if (staging / "evaluations.jsonl").exists() else []
        verify_journal_traces(staging, rows)
        receipt = {"status": "restored_verified", "repository": repository, "commit_sha": pinned,
                   "run_path": run_path, "integrity": integrity, **compatible}
        _atomic_json(staging / "restore_receipt.json", receipt)
        manifest = json.loads((staging / "manifest.json").read_text())
        _atomic_json(staging / "latest_verified_publication.json", {
            "status": "published", "stage": "restored_checkpoint", "repository": repository,
            "commit_sha": pinned,
            "results_url": "https://github.com/" + repository + "/tree/" + pinned + "/" + quote(run_path, safe="/"),
            "manifest_verified": True, "resumable": True,
            "physical_attempts_at_snapshot": manifest.get("physical_attempts_total", manifest.get("actual_simulator_calls", 0)),
            "logical_observations_at_snapshot": manifest.get("observations", 0)})
        if target.exists():
            target.rmdir()
        staging.replace(target)
        return {**receipt, "run_dir": str(target)}
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def restore_from_github_url(url, destination, **kwargs):
    parsed = urlparse(str(url))
    parts = [unquote(part) for part in parsed.path.strip("/").split("/")]
    if parsed.netloc.lower() != "github.com" or len(parts) < 5 or parts[2] not in {"tree", "blob"}:
        raise ValueError("Provide a GitHub tree URL for the saved run, preferably commit-pinned")
    path = "/".join(parts[4:])
    if parts[2] == "blob" and path.endswith("/manifest.json"):
        path = path[:-len("/manifest.json")]
    return restore_run_from_github("/".join(parts[:2]), path, destination, ref=parts[3], **kwargs)
