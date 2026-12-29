"""Optional authenticated GitHub export for a self-contained notebook run.

Authentication is local to the notebook runtime. A ChatGPT connector session is
not inherited by Colab. No credential is written to an artifact or printed.
The exporter preserves the current repository tree and never force-pushes.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from random import SystemRandom


class GitHubExportError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def github_token():
    """Get a notebook-runtime secret without exposing it in outputs."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata
        token = userdata.get("GITHUB_TOKEN")
        return str(token).strip() if token else None
    except (ImportError, KeyError, RuntimeError):
        return None
    except Exception:
        # Colab's SecretNotFoundError and NotebookAccessError are optional types.
        return None


def _settings(cfg):
    values = dict(cfg.get("github", {}))
    values.setdefault("mode", "required")
    values.setdefault("required", False)
    values.setdefault("repository", "SergeiVKalinin/PYBAMM_Optimization")
    values.setdefault("branch", "main")
    values.setdefault("results_path", "4 Hypothesis Based Discovery/results_v7")
    values.setdefault("max_blob_mib", 30)
    values.setdefault("max_commit_retries", 8)
    return values


def _request(token, method, route, payload=None, retries=2):
    url = "https://api.github.com/" + route.lstrip("/")
    encoded = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "PyBaMM-Active-Hypotheses-Notebook", "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=encoded, method=method, headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read()
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as exc:
            content = exc.read()
            try:
                message = json.loads(content).get("message", "GitHub request failed")
            except (ValueError, UnicodeError):
                message = "GitHub request failed"
            message = (str(message).replace(token, "[redacted]") if token else str(message))[:300]
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            raise GitHubExportError(f"GitHub HTTP {exc.code}: {message}", status=exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            # A reference update may have succeeded despite a network timeout.
            # Its caller checks the branch before deciding whether to retry.
            if method in {"GET", "POST"} and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            raise GitHubExportError("GitHub network request failed; local results are preserved.") from None


def _validate_settings(settings, run_dir):
    repository = settings["repository"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GitHub repository must have the form owner/name")
    branch = str(settings["branch"])
    if not branch or branch.startswith("/") or ".." in branch or "?" in branch or "#" in branch:
        raise ValueError("Invalid GitHub branch name")
    prefix = str(settings["results_path"]).strip("/")
    if not prefix or any(part in {"", ".", ".."} for part in prefix.split("/")):
        raise ValueError("results_path must be a repository-relative directory")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_dir.name):
        raise ValueError("Run directory name must be a safe, unique run identifier")
    size = float(settings["max_blob_mib"])
    if not 1 <= size < 45:
        raise ValueError("max_blob_mib must be at least 1 and below 45 MiB")
    return repository, branch, prefix + "/" + run_dir.name


def _iter_files(run_dir, stage):
    # Fresh preflight is small; resumed preflight must publish a complete coherent
    # snapshot, including any local progress after the prior remote checkpoint.
    choices = sorted(run_dir.rglob("*"))
    for path in choices:
        if not path.is_file() or path.is_symlink() or path.suffix in {".tmp", ".pyc", ".zip"}:
            continue
        relative = path.relative_to(run_dir)
        if any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in relative.parts):
            continue
        if path.name in {"publication_receipt.json", "latest_verified_publication.json", ".github_blob_cache.json", ".github_committed_index.json"}:
            continue
        yield relative.as_posix(), path


JOURNAL_CHUNK_BYTES = 1024 * 1024
TREE_BATCH_SIZE = 80


def _prepare_payload(run_dir, settings, stage):
    """Describe one immutable snapshot without rewriting growing remote journals.

    Canonical JSONL files remain ordinary local journals. GitHub stores fixed-size
    gzip byte chunks and a small reconstruction manifest; completed byte chunks
    never change. Recovery recreates byte-identical local journals before checking
    the scientific integrity manifest. Other large artifacts retain binary parts.
    """
    from ah_restore import write_integrity_manifest
    write_integrity_manifest(run_dir)
    limit = int(float(settings["max_blob_mib"]) * 1024 * 1024)
    output, storage = [], []
    for relative, path in _iter_files(run_dir, stage):
        length = path.stat().st_size
        if path.suffix == ".jsonl":
            chunks, digest = [], hashlib.sha256()
            with path.open("rb") as stream:
                index = 0
                while True:
                    data = stream.read(min(JOURNAL_CHUNK_BYTES, limit))
                    if not data:
                        break
                    digest.update(data)
                    compressed = gzip.compress(data, compresslevel=6, mtime=0)
                    compressed_sha = hashlib.sha256(compressed).hexdigest()
                    name = f"journal_chunks/{relative}/{index:06d}_{compressed_sha[:20]}.gz"
                    chunks.append({"path": name, "bytes": len(compressed),
                                   "sha256": compressed_sha, "uncompressed_bytes": len(data),
                                   "uncompressed_sha256": hashlib.sha256(data).hexdigest()})
                    output.append({"path": name, "data": compressed})
                    index += 1
            metadata = {"schema_version": "jsonl-gzip-chunks-1", "original_path": relative,
                        "original_bytes": length, "sha256": digest.hexdigest(), "chunks": chunks,
                        "reconstruction": "Decompress listed chunks and concatenate bytes in order."}
            output.append({"path": relative + ".chunks.json",
                           "data": json.dumps(metadata, indent=2).encode()})
            continue
        if length <= limit:
            output.append({"path": relative, "file": path, "offset": 0, "length": length})
            continue
        parts, digest = [], hashlib.sha256()
        with path.open("rb") as stream:
            index = 0
            while True:
                data = stream.read(limit)
                if not data:
                    break
                digest.update(data)
                name = relative + f".part{index:04d}"
                parts.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
                output.append({"path": name, "file": path, "offset": index * limit, "length": len(data)})
                index += 1
        metadata = {"original_path": relative, "original_bytes": length, "sha256": digest.hexdigest(),
                    "reconstruction": "Concatenate listed parts and verify original SHA256.", "parts": parts}
        storage.append(metadata)
        output.append({"path": relative + ".parts.json", "data": json.dumps(metadata, indent=2).encode()})
    if storage:
        output.append({"path": "github_large_files.json", "data": json.dumps({"split_artifacts": storage}, indent=2).encode()})
    return output, storage


def _read_payload(item):
    if "data" in item:
        return item["data"]
    with item["file"].open("rb") as stream:
        stream.seek(item["offset"])
        return stream.read(item["length"])


def _load_index(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _atomic_index(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
    temporary.replace(path)


def _bounded_tree_update(token, route, base_tree, updates):
    """Apply small immutable tree deltas, splitting the observed HTTP-422 case."""
    def apply(base, batch):
        try:
            return _request(token, "POST", route + "/git/trees",
                            {"base_tree": base, "tree": batch})["sha"]
        except GitHubExportError as exc:
            if exc.status != 422 or len(batch) <= 1:
                raise
            middle = len(batch) // 2
            return apply(apply(base, batch[:middle]), batch[middle:])
    tree = base_tree
    for offset in range(0, len(updates), TREE_BATCH_SIZE):
        tree = apply(tree, updates[offset:offset + TREE_BATCH_SIZE])
    return tree


def _transport_path(path):
    return (path.startswith("journal_chunks/") or path.endswith((".chunks.json", ".parts.json"))
            or bool(re.search(r"\.part\d{4}$", path)) or path == "github_large_files.json")


def _commit_reached_branch(token, route, candidate, observed_head):
    """Recognize a successful update even if its response was lost and main moved."""
    if candidate == observed_head:
        return True
    comparison = _request(token, "GET", route + "/compare/" + candidate + "..." + observed_head
                          + "?per_page=1")
    return comparison.get("merge_base_commit", {}).get("sha") == candidate


def _publish(run_dir, cfg, stage, token):
    settings = _settings(cfg)
    repository, branch, destination = _validate_settings(settings, run_dir)
    route = f"repos/{repository}"
    meta = _request(token, "GET", route)
    if meta.get("archived"):
        raise GitHubExportError("The destination repository is archived")
    if meta.get("permissions", {}).get("push") is False:
        raise GitHubExportError("The notebook credential has no push permission for this repository")
    branch_component = urllib.parse.quote(branch, safe="/")
    ref_route = route + "/git/ref/heads/" + branch_component
    update_route = route + "/git/refs/heads/" + branch_component
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("A run manifest must exist before GitHub publication")
    payloads, split_metadata = _prepare_payload(run_dir, settings, stage)
    manifest_bytes = manifest_path.read_bytes()
    local_manifest = json.loads(manifest_bytes)
    cache_file = run_dir / ".github_blob_cache.json"
    committed_file = run_dir / ".github_committed_index.json"
    cache = _load_index(cache_file)
    if cache.get("repository") != repository:
        cache = {"repository": repository, "blobs": {}}
    cache.setdefault("blobs", {})
    committed = _load_index(committed_file)
    scope = {"repository": repository, "branch": branch, "destination": destination}
    if any(committed.get(key) != value for key, value in scope.items()):
        committed = {}
    new_paths = {item["path"] for item in payloads}
    transformed_originals = ({entry["original_path"] for entry in split_metadata}
                            | {item["path"][:-len(".chunks.json")] for item in payloads
                               if item["path"].endswith(".chunks.json")})
    def read_branch_snapshot():
        # The manifest, prior paths and base tree must refer to one immutable head.
        head = _request(token, "GET", ref_route)["object"]["sha"]
        head_commit = _request(token, "GET", route + "/git/commits/" + head)
        existing_route = (route + "/contents/" + urllib.parse.quote(destination + "/manifest.json", safe="/")
                          + "?ref=" + head)
        try:
            existing = _request(token, "GET", existing_route, retries=0)
        except GitHubExportError as exc:
            if exc.status != 404:
                raise
            existing = None
        if existing:
            old = json.loads(base64.b64decode(existing["content"]))
            if (old.get("run_id") != local_manifest.get("run_id") or
                    old.get("created_utc") != local_manifest.get("created_utc")):
                raise GitHubExportError("The results directory belongs to another run; choose a new run_id")
            if int(old.get("physical_outcomes_durable", 0)) > int(local_manifest.get("physical_outcomes_durable", 0)):
                raise GitHubExportError("GitHub has newer outcomes for this run; restore that checkpoint before continuing")
            if committed.get("commit_sha") == head:
                prior = dict(committed.get("paths", {}))
            else:
                from ah_restore import _remote_tree
                prior = {path: value["sha"] for path, value in
                         _remote_tree(_request, token, repository, head, destination).items()}
        else:
            prior = {}
        return head, head_commit, prior

    attempts = max(1, int(settings["max_commit_retries"]))
    _, _, prior = read_branch_snapshot()
    elements, byte_count, uploaded_bytes, uploaded_blobs = {}, 0, 0, 0
    for item in payloads:
        data = _read_payload(item)
        byte_count += len(data)
        digest = hashlib.sha256(data).hexdigest()
        cached = cache["blobs"].get(item["path"], {})
        uploaded_this = False
        git_sha = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if prior.get(item["path"]) == git_sha:
            blob_sha = git_sha
        elif cached.get("digest") == digest:
            blob_sha = cached["sha"]
        else:
            blob = _request(token, "POST", route + "/git/blobs",
                            {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"})
            blob_sha = blob["sha"]
            uploaded_bytes += len(data)
            uploaded_blobs += 1
            uploaded_this = True
        elements[item["path"]] = blob_sha
        cache["blobs"][item["path"]] = {"digest": digest, "sha": blob_sha}
        if uploaded_this:
            _atomic_index(cache_file, cache)
    _atomic_index(cache_file, cache)

    # Blob transfer is the long operation. Refresh the base AFTER it, then rebuild
    # both tree and parent on each race; never overwrite another writer's tree.
    commit_sha = None
    for attempt in range(attempts):
        head, head_commit, prior = read_branch_snapshot()
        updates = [{"path": destination + "/" + path, "mode": "100644", "type": "blob", "sha": sha}
                   for path, sha in elements.items() if prior.get(path) != sha]
        deleted = {path for path in prior if path not in new_paths
                   and (_transport_path(path) or path in transformed_originals)}
        updates.extend({"path": destination + "/" + path, "mode": "100644", "type": "blob", "sha": None}
                       for path in sorted(deleted))
        tree_sha = _bounded_tree_update(token, route, head_commit["tree"]["sha"], updates)
        if not updates:
            commit_sha = head
            break
        commit = _request(token, "POST", route + "/git/commits", {
            "message": f"Store {stage} active hypothesis run {run_dir.name}",
            "tree": tree_sha, "parents": [head]})
        commit_sha = commit["sha"]
        try:
            _request(token, "PATCH", update_route, {"sha": commit_sha, "force": False}, retries=0)
            break
        except GitHubExportError as exc:
            non_fast_forward = (exc.status == 422 and
                                any(text in str(exc).lower() for text in ("fast forward", "fast-forward")))
            if exc.status not in {None, 409, 500, 502, 503, 504} and not non_fast_forward:
                raise
            latest = _request(token, "GET", ref_route)["object"]["sha"]
            if _commit_reached_branch(token, route, commit_sha, latest):
                break
            if attempt + 1 >= attempts:
                raise GitHubExportError(
                    f"GitHub checkpoint could not be published after {attempts} commit attempts. "
                    "Local results and uploaded blobs are preserved; retry publication. " + str(exc),
                    status=exc.status) from None
            # A separate system RNG leaves the scientific/search streams untouched.
            print(f"GitHub checkpoint update not yet verified; retrying commit "
                  f"{attempt + 2}/{attempts} from the latest branch head.", flush=True)
            time.sleep(min(2 ** attempt, 8) + SystemRandom().random())
    else:
        raise GitHubExportError("Concurrent branch updates prevented publication; retry upload without rerunning simulations")
    verify_route = (route + "/contents/" + urllib.parse.quote(destination + "/manifest.json", safe="/")
                    + "?ref=" + commit_sha)
    remote_bytes = base64.b64decode(_request(token, "GET", verify_route)["content"])
    if hashlib.sha256(remote_bytes).digest() != hashlib.sha256(manifest_bytes).digest():
        raise GitHubExportError("The committed manifest differs from the local snapshot; inspect the commit before retrying")
    # Uploaded blobs can exist after a failed publication. Only this separately
    # verified index is allowed to represent the committed repository state.
    committed_paths = {path: sha for path, sha in prior.items() if path not in deleted}
    committed_paths.update(elements)
    _atomic_index(committed_file, {**scope, "commit_sha": commit_sha, "paths": committed_paths})
    cache["blobs"] = {path: value for path, value in cache["blobs"].items() if path in new_paths}
    _atomic_index(cache_file, cache)
    result_url = "https://github.com/" + repository + "/tree/" + commit_sha + "/" + urllib.parse.quote(destination, safe="/")
    return {"status": "published", "stage": stage, "repository": repository, "branch": branch,
            "commit_sha": commit_sha, "results_url": result_url, "manifest_verified": True,
            "published_files": len(elements), "published_bytes": byte_count,
            "changed_paths": len(updates), "uploaded_blobs": uploaded_blobs, "uploaded_bytes": uploaded_bytes,
            "commit_attempts": attempt + 1,
            "split_artifacts": split_metadata,
            "journal_storage": "immutable gzip chunks; exact local reconstruction on restore",
            "physical_attempts_at_snapshot": local_manifest.get("physical_attempts_total", local_manifest.get("actual_simulator_calls", 0)),
            "logical_observations_at_snapshot": local_manifest.get("observations", 0),
            "checkpoint_integrity": "checkpoint_integrity.json", "resumable": True}


def publish_results(run_dir, cfg, stage="completed"):
    """Publish one coherent result bundle, or explicitly retain a local-only run.

    cfg['github']['mode'] is 'auto', 'required', or 'off'. 'auto' attempts export
    only when a runtime credential is available. Set required=True (or mode
    'required') to abort before an expensive campaign when the preflight fails.
    """
    run_dir = Path(run_dir)
    settings = _settings(cfg)
    mode = str(settings.get("mode", "auto")).lower()
    required = bool(settings.get("required")) or mode == "required"
    if mode in {"off", "disabled", "false"}:
        return {"status": "disabled", "stage": stage, "local_results": str(run_dir)}
    token = github_token()
    if not token:
        message = "GitHub export is not configured in this runtime. Set a GITHUB_TOKEN secret with repository Contents write permission; local results remain available."
        if required:
            raise GitHubExportError(message)
        print(message)
        return {"status": "not_configured", "stage": stage, "local_results": str(run_dir)}
    try:
        result = _publish(run_dir, cfg, stage, token)
    except Exception as exc:
        message = str(exc).replace(token, "[redacted]")
        if required:
            raise GitHubExportError(message, getattr(exc, "status", None)) from None
        print("GitHub publication failed. Local results are preserved; upload can be retried without simulation. " + message)
        return {"status": "failed", "stage": stage, "error": message, "local_results": str(run_dir)}
    print(f"GitHub {stage} publication verified: {result['results_url']}")
    return result


def preflight_publish(run_dir, cfg):
    """Perform the small authenticated write check before campaign execution."""
    return publish_results(run_dir, cfg, stage="started")

