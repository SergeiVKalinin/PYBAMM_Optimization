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
import subprocess
import tempfile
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
    values.setdefault("results_path", "2 Evolutionary Control/results_direct_v1")
    values.setdefault("max_blob_mib", 40)
    values.setdefault("max_commit_retries", 3)
    return values


def _request(token, method, route, payload=None, retries=2):
    url = "https://api.github.com/" + route.lstrip("/")
    encoded = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=encoded, method=method, headers={
        "Accept": "application/vnd.github+json", "Authorization": "Bearer " + token,
        "User-Agent": "PyBaMM-Grammar-Notebook", "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as exc:
            content = exc.read()
            try:
                message = json.loads(content).get("message", "GitHub request failed")
            except (ValueError, UnicodeError):
                message = "GitHub request failed"
            message = str(message).replace(token, "[redacted]")[:300]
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
    if stage == "started":
        choices = [run_dir / name for name in ("manifest.json", "config.json", "environment.json")]
    else:
        choices = sorted(run_dir.rglob("*"))
    for path in choices:
        if not path.is_file() or path.is_symlink() or path.suffix in {".tmp", ".pyc", ".zip"}:
            continue
        relative = path.relative_to(run_dir)
        if any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in relative.parts):
            continue
        if path.name in {"publication_receipt.json"}:
            continue
        yield relative.as_posix(), path


def _prepare_payload(run_dir, settings, stage, include_paths=None):
    """Return replayable upload records, splitting oversized binary artifacts.

    A split artifact gets adjacent .partNNNN files plus .parts.json explaining
    reconstruction and the SHA256 of the original. Nothing is silently omitted.
    The ordinary LIGHT/FULL trace shards are normally well below this limit.
    """
    limit = int(float(settings["max_blob_mib"]) * 1024 * 1024)
    output, storage = [], []
    chosen = _iter_files(run_dir, stage) if include_paths is None else (
        (relative, run_dir / relative) for relative in sorted(set(include_paths) | {"manifest.json"}))
    for relative, path in chosen:
        if not path.is_file() or path.is_symlink():
            raise GitHubExportError(f"Missing or unsafe publication path: {relative}")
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
    if storage and include_paths is None:
        output.append({"path": "github_large_files.json", "data": json.dumps({"split_artifacts": storage}, indent=2).encode()})
    return output, storage


def _read_payload(item):
    if "data" in item:
        return item["data"]
    with item["file"].open("rb") as stream:
        stream.seek(item["offset"])
        return stream.read(item["length"])


def _git(work, token, *args, data=None, check=True, timeout=1800):
    """Run Git with an ephemeral askpass helper; secrets never enter a URL or file."""
    env = os.environ.copy()
    env.update(GITHUB_TOKEN=token, GIT_ASKPASS=str(work / "askpass.sh"),
               GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_LFS_SKIP_SMUDGE="1")
    # Suppress inherited tracing, which could disclose authentication headers.
    for key in tuple(env):
        if key.startswith(("GIT_TRACE", "GIT_CURL_VERBOSE")):
            env.pop(key, None)
    command = ["git", "-c", "credential.helper=", "-C", str(work / "repo"), *args]
    try:
        result = subprocess.run(command, input=data, capture_output=True, env=env, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        raise GitHubExportError("Git unavailable or timed out. Local results are preserved; retry publication.") from None
    if check and result.returncode:
        detail = result.stderr.decode(errors="replace").replace(token, "[redacted]")[-1400:].strip()
        raise GitHubExportError("Git publication failed: " + detail)
    return result


def _git_snapshot(work, token, remote, branch, destination, payloads, stage, run_dir, settings, append_only=False):
    """Build a Git tree without checking out unrelated repository files.

    A blobless fetch retrieves the existing commit/tree, not its notebooks and
    historical numerical data. Git's native pack transfer uploads new objects
    in one push, avoiding per-trace REST API rate limits.
    """
    (work / "repo").mkdir()
    helper = work / "askpass.sh"
    helper.write_text('#!/bin/sh\ncase "$1" in\n  *Username*) printf "%s\\n" x-access-token ;;\n  *) printf "%s\\n" "$GITHUB_TOKEN" ;;\nesac\n')
    helper.chmod(0o700)
    _git(work, token, "init", "-q")
    _git(work, token, "remote", "add", "origin", remote)
    _git(work, token, "config", "user.name", "PyBaMM Colab")
    _git(work, token, "config", "user.email", "pybamm-colab@users.noreply.github.com")
    entries, byte_count = [], 0
    for i, item in enumerate(payloads):
        data = _read_payload(item)
        byte_count += len(data)
        sha = _git(work, token, "hash-object", "-w", "--stdin", data=data).stdout.decode().strip()
        expected = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if sha != expected:
            raise GitHubExportError("Local Git object integrity check failed.")
        entries.append((destination + "/" + item["path"], sha))
        if (i + 1) % 250 == 0:
            print(f"Prepared {i+1}/{len(payloads)} result files", flush=True)
    manifest_path = destination + "/manifest.json"
    local = json.loads((run_dir / "manifest.json").read_text())
    ref = "refs/heads/" + branch
    for attempt in range(int(settings["max_commit_retries"])):
        _git(work, token, "fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "origin", ref)
        head = _git(work, token, "rev-parse", "FETCH_HEAD").stdout.decode().strip()
        existing = _git(work, token, "show", head + ":" + manifest_path, check=False)
        if existing.returncode == 0:
            old = json.loads(existing.stdout)
            if old.get("run_id") != local.get("run_id") or old.get("created_utc") != local.get("created_utc"):
                raise GitHubExportError("Destination belongs to another run; choose a new run_id.")
            if append_only:
                old_units=old.get("durable_units", [])
                new_units=local.get("durable_units", [])
                if old_units != new_units[:len(old_units)]:
                    raise GitHubExportError("Remote checkpoint lineage differs; restore the newest run before continuing.")
            if old.get("status") == "completed" and stage != "completed":
                raise GitHubExportError("Refusing to overwrite a completed run with a partial checkpoint.")
        # A failed show is expected on the initial commit only if the path is absent.
        elif _git(work, token, "ls-tree", head, "--", manifest_path).stdout:
            raise GitHubExportError("Existing run manifest could not be read.")
        _git(work, token, "read-tree", head)
        previous = _git(work, token, "ls-files", "-z", "--", destination + "/").stdout.split(b"\0")
        # Replace the exact snapshot for this run alone (also removes stale split parts).
        remove = b"" if append_only else b"".join(b"0 " + b"0" * 40 + b"\t" + path + b"\0" for path in previous if path)
        add = b"".join(f"100644 {sha}\t{path}\0".encode() for path, sha in entries)
        _git(work, token, "update-index", "-z", "--index-info", data=remove + add)
        tree = _git(work, token, "write-tree", "--missing-ok").stdout.decode().strip()
        commit = _git(work, token, "commit-tree", tree, "-p", head, "-m",
                      f"Store {stage} direct trajectory charging run {run_dir.name}").stdout.decode().strip()
        print(f"Pushing {stage} snapshot: {len(entries)} files ({byte_count/2**20:.1f} MiB uncompressed Git content)", flush=True)
        pushed = _git(work, token, "push", "--porcelain", "origin", commit + ":" + ref, check=False)
        if pushed.returncode == 0:
            return commit, len(entries), byte_count
        # Recheck in case the response was lost, or rebase on a concurrently advanced branch.
        latest = _git(work, token, "ls-remote", "origin", ref).stdout.decode().split()
        if latest and latest[0] == commit:
            return commit, len(entries), byte_count
        if latest and latest[0] != head and attempt + 1 < int(settings["max_commit_retries"]):
            continue
        detail = pushed.stderr.decode(errors="replace").replace(token, "[redacted]")[-1400:].strip()
        raise GitHubExportError("Git push failed: " + detail)
    raise GitHubExportError("Concurrent branch changes prevented publication; retry without rerunning simulations.")


def _publish(run_dir, cfg, stage, token, include_paths=None):
    settings = _settings(cfg)
    repository, branch, destination = _validate_settings(settings, run_dir)
    route = f"repos/{repository}"
    meta = _request(token, "GET", route)
    if meta.get("archived"):
        raise GitHubExportError("The destination repository is archived")
    if meta.get("permissions", {}).get("push") is False:
        raise GitHubExportError("The notebook credential has no push permission for this repository")
    if not (run_dir / "manifest.json").exists():
        raise ValueError("A run manifest must exist before GitHub publication")
    manifest_bytes = (run_dir / "manifest.json").read_bytes()
    payloads, split_metadata = _prepare_payload(run_dir, settings, stage, include_paths=include_paths)
    with tempfile.TemporaryDirectory(prefix="pybamm_git_") as folder:
        commit_sha, file_count, byte_count = _git_snapshot(
            Path(folder), token, "https://github.com/" + repository + ".git", branch,
            destination, payloads, stage, run_dir, settings, append_only=include_paths is not None)
    # Verify the manifest directly in GitHub's committed tree, independent of
    # the Contents API's inline-file size limit. The Git blob ID covers every byte.
    committed = _request(token, "GET", route + "/git/commits/" + commit_sha)
    tree_sha = committed["tree"]["sha"]
    for name in (destination + "/manifest.json").split("/"):
        listing = _request(token, "GET", route + "/git/trees/" + tree_sha)
        tree_entry = next((item for item in listing["tree"] if item["path"] == name), None)
        if tree_entry is None:
            raise GitHubExportError("The committed run manifest was not found.")
        tree_sha = tree_entry["sha"]
    expected_sha = hashlib.sha1(f"blob {len(manifest_bytes)}\0".encode() + manifest_bytes).hexdigest()
    if tree_sha != expected_sha:
        raise GitHubExportError("The committed manifest differs from the local manifest; inspect the commit before retrying")
    result_url = "https://github.com/" + repository + "/tree/" + commit_sha + "/" + urllib.parse.quote(destination, safe="/")
    return {"status": "published", "stage": stage, "repository": repository, "branch": branch,
            "commit_sha": commit_sha, "results_url": result_url, "manifest_verified": True,
            "published_files": file_count, "published_bytes": byte_count, "split_artifacts": split_metadata}

def publish_results(run_dir, cfg, stage="completed", include_paths=None):
    """Publish one coherent result bundle, or explicitly retain a local-only run.

    cfg['github']['mode'] is 'auto', 'required', or 'off'. 'auto' attempts export
    only when a runtime credential is available. Set required=True (or mode
    'required') to abort before an expensive campaign when the preflight fails.
    """
    run_dir = Path(run_dir)
    settings = _settings(cfg)
    mode = str(settings.get("mode", "required")).lower()
    if mode not in {"auto", "required", "off"}:
        raise ValueError("GITHUB_MODE must be required, auto, or off.")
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
        result = _publish(run_dir, cfg, stage, token, include_paths=include_paths)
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
