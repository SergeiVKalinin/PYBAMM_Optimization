"""Optional authenticated GitHub export for a self-contained notebook run.

Authentication is local to the notebook runtime. A ChatGPT connector session is
not inherited by Colab. No credential is written to an artifact or printed.
The exporter preserves the current repository tree and never force-pushes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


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
    values.setdefault("results_path", "4 Hypothesis Based Discovery/results_v3")
    values.setdefault("max_blob_mib", 30)
    values.setdefault("max_commit_retries", 3)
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
            if method == "GET" and attempt < retries:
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
        if path.name in {"publication_receipt.json", ".github_blob_cache.json"}:
            continue
        yield relative.as_posix(), path


def _prepare_payload(run_dir, settings, stage):
    """Return replayable upload records, splitting oversized binary artifacts.

    A split artifact gets adjacent .partNNNN files plus .parts.json explaining
    reconstruction and the SHA256 of the original. Nothing is silently omitted.
    The ordinary LIGHT/FULL trace shards are normally well below this limit.
    """
    from ah_restore import write_integrity_manifest
    write_integrity_manifest(run_dir)
    limit = int(float(settings["max_blob_mib"]) * 1024 * 1024)
    output, storage = [], []
    for relative, path in _iter_files(run_dir, stage):
        length = path.stat().st_size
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
                    "reconstruction": "Concatenate the listed parts in order as binary bytes, then verify sha256.", "parts": parts}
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


def _publish(run_dir, cfg, stage, token):
    settings = _settings(cfg)
    repository, branch, destination = _validate_settings(settings, run_dir)
    route = f"repos/{repository}"
    meta = _request(token, "GET", route)
    if meta.get("archived"):
        raise GitHubExportError("The destination repository is archived")
    permission = meta.get("permissions", {}).get("push")
    if permission is False:
        raise GitHubExportError("The notebook credential has no push permission for this repository")
    branch_component = urllib.parse.quote(branch, safe="/")
    ref_route = route + "/git/ref/heads/" + branch_component
    update_route = route + "/git/refs/heads/" + branch_component
    _request(token, "GET", ref_route)
    if not (run_dir / "manifest.json").exists():
        raise ValueError("A run manifest must exist before GitHub publication")
    # The first publication establishes directory ownership. A different run
    # must choose a new directory, rather than overwriting an existing result.
    existing_route = route + "/contents/" + urllib.parse.quote(destination + "/manifest.json", safe="/") + "?ref=" + urllib.parse.quote(branch, safe="")
    try:
        existing = _request(token, "GET", existing_route, retries=0)
    except GitHubExportError as exc:
        if exc.status != 404:
            raise
        existing = None
    if existing:
        old = json.loads(base64.b64decode(existing["content"]))
        local = json.loads((run_dir / "manifest.json").read_text())
        old_created, local_created = old.get("created_utc"), local.get("created_utc")
        if old.get("run_id") != local.get("run_id") or (old_created and local_created and old_created != local_created):
            raise GitHubExportError("The results directory already belongs to another run; choose a new run_id")
    payloads, split_metadata = _prepare_payload(run_dir, settings, stage)
    elements, byte_count = [], 0
    cache_file = run_dir / ".github_blob_cache.json"
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    if cache.get("repository") != repository:
        cache = {"repository": repository, "blobs": {}}
    cache.setdefault("blobs", {})
    manifest_bytes = (run_dir / "manifest.json").read_bytes()
    for item in payloads:
        data = _read_payload(item)
        byte_count += len(data)
        digest = hashlib.sha256(data).hexdigest()
        cached = cache["blobs"].get(item["path"], {})
        if cached.get("digest") == digest:
            blob_sha = cached["sha"]
        else:
            blob = _request(token, "POST", route + "/git/blobs", {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"}, retries=0)
            blob_sha = blob["sha"]
            cache["blobs"][item["path"]] = {"digest": digest, "sha": blob_sha}
            temporary = cache_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(cache, indent=2))
            temporary.replace(cache_file)
        elements.append({"path": destination + "/" + item["path"], "mode": "100644", "type": "blob", "sha": blob_sha})
    new_paths = {item["path"] for item in payloads}
    commit_sha = None
    for attempt in range(int(settings["max_commit_retries"])):
        head = _request(token, "GET", ref_route)["object"]["sha"]
        head_commit = _request(token, "GET", route + "/git/commits/" + head)
        updates = list(elements)
        if existing:
            from ah_restore import _remote_tree
            prior_entries = _remote_tree(_request, token, repository, head, destination)
            # Remove stale large-file representations only inside this owned run.
            # This prevents a newer split file being shadowed by an older original,
            # and removes leftover parts when an artifact becomes small again.
            split_originals = {entry["original_path"] for entry in split_metadata}
            for path in prior_entries:
                transport_part = bool(re.search(r"\.part\d{4}$", path)) or path.endswith(".parts.json") or path == "github_large_files.json"
                if path not in new_paths and (transport_part or path in split_originals):
                    updates.append({"path": destination + "/" + path, "mode": "100644", "type": "blob", "sha": None})
        tree = _request(token, "POST", route + "/git/trees", {"base_tree": head_commit["tree"]["sha"], "tree": updates}, retries=0)
        commit = _request(token, "POST", route + "/git/commits", {
            "message": f"Store {stage} active hypothesis run {run_dir.name}", "tree": tree["sha"], "parents": [head]}, retries=0)
        commit_sha = commit["sha"]
        try:
            _request(token, "PATCH", update_route, {"sha": commit_sha, "force": False}, retries=0)
            break
        except GitHubExportError as exc:
            latest = _request(token, "GET", ref_route)["object"]["sha"]
            if latest == commit_sha:
                break  # PATCH succeeded but its response was lost.
            if latest != head and attempt + 1 < int(settings["max_commit_retries"]):
                continue  # Rebuild on the new parent; never force-update.
            raise exc
    else:
        raise GitHubExportError("Concurrent branch updates prevented publication; retry upload without rerunning simulations")
    verify_route = route + "/contents/" + urllib.parse.quote(destination + "/manifest.json", safe="/") + "?ref=" + commit_sha
    remote = _request(token, "GET", verify_route)
    remote_bytes = base64.b64decode(remote["content"])
    if hashlib.sha256(remote_bytes).digest() != hashlib.sha256(manifest_bytes).digest():
        raise GitHubExportError("The committed manifest differs from the local manifest; inspect the commit before retrying")
    result_url = "https://github.com/" + repository + "/tree/" + commit_sha + "/" + urllib.parse.quote(destination, safe="/")
    return {"status": "published", "stage": stage, "repository": repository, "branch": branch,
            "commit_sha": commit_sha, "results_url": result_url, "manifest_verified": True,
            "published_files": len(elements), "published_bytes": byte_count, "split_artifacts": split_metadata,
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

