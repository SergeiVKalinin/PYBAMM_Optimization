"""Read-only ingestion of Evolutionary_Grammar_Search schema 1.0 archives.

No producer code is imported and no simulations are run. GitHub data are pinned
to one commit before any files are downloaded. Physical measurements, cache
aliases and logical campaign memberships are kept distinct.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

DEFAULT_REPOSITORY = "SergeiVKalinin/PYBAMM_Optimization"
INPUT_SECTION = "2 Evolutionary Control"
DAMAGE_TARGETS = ("gross_mAh", "peak_mAh", "dead_mAh", "exposure_mAh_min")
GRAMMARS = {"hold", "ramp", "lagrange", "fourier"}


class ArchiveNotReady(RuntimeError):
    """The selected source has no usable published evaluation archive yet."""


class ArchiveIntegrityError(ValueError):
    """Conflicting identities or artifact bytes invalidate the source snapshot."""


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")


def safe_relative(name):
    p = PurePosixPath(str(name))
    if p.is_absolute() or ".." in p.parts or "\\" in str(name) or not p.parts:
        raise ValueError(f"Invalid archive-relative path: {name!r}")
    return p.as_posix()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name}: malformed JSON on line {number}") from exc
    return rows


def read_rows(root, stem):
    root = Path(root)
    if (root / (stem + ".jsonl")).exists():
        return read_jsonl(root / (stem + ".jsonl"))
    path = root / (stem + ".csv")
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if not isinstance(value, str):
                continue
            if value == "":
                row[key] = None
            else:
                try:
                    row[key] = json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    if value in ("True", "False"):
                        row[key] = value == "True"
    return rows


def is_true(value):
    return value is True or (isinstance(value, (bool, np.bool_)) and bool(value)) or (
        isinstance(value, (int, float)) and value == 1
    ) or (isinstance(value, str) and value.lower() in ("true", "1"))


def _http(url, token=None):
    headers = {"User-Agent": "PyBaMM-posthoc-archive/1.0"}
    if token:
        headers["Authorization"] = "Bearer " + token
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(
                    f"GitHub returned HTTP {exc.code}. Check repository/ref access and API rate limits."
                ) from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("Could not read GitHub after three attempts; local folders and ZIPs are also supported.") from None
        time.sleep(1 + attempt)
    raise RuntimeError("Unreachable download state")


class GitHubSnapshot:
    def __init__(self, repository=DEFAULT_REPOSITORY, ref="main", token=None):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
            raise ValueError("repository must be owner/name")
        self.repository = repository
        self.token = token if token is not None else os.environ.get("GITHUB_TOKEN")
        base = "https://api.github.com/repos/" + repository
        commit = json.loads(_http(base + "/commits/" + urllib.parse.quote(ref, safe=""), self.token))
        self.commit = commit["sha"]
        tree = json.loads(_http(base + "/git/trees/" + commit["commit"]["tree"]["sha"] + "?recursive=1", self.token))
        if tree.get("truncated"):
            raise RuntimeError("GitHub returned an incomplete file tree. Use a downloaded run folder/ZIP.")
        self.files = {item["path"]: item for item in tree["tree"] if item["type"] == "blob"}

    def raw(self, path):
        path = safe_relative(path)
        url = "https://raw.githubusercontent.com/" + self.repository + "/" + self.commit + "/" + urllib.parse.quote(path, safe="/")
        return _http(url, self.token)

    def has(self, path):
        return path in self.files or path + ".parts.json" in self.files

    def artifact(self, path):
        if path in self.files:
            return self.raw(path)
        meta_path = path + ".parts.json"
        if meta_path not in self.files:
            raise FileNotFoundError(path)
        meta = json.loads(self.raw(meta_path))
        run_prefix = path[: -len(safe_relative(meta["original_path"]))]
        pieces = []
        for item in meta["parts"]:
            data = self.raw(run_prefix + safe_relative(item["path"]))
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("Split artifact integrity check failed: " + item["path"])
            pieces.append(data)
        data = b"".join(pieces)
        if len(data) != meta["original_bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError("Reconstructed artifact integrity check failed: " + path)
        return data

    def discover(self):
        rows = []
        pattern = re.compile(r"^" + re.escape(INPUT_SECTION) + r"/results[^/]*/[^/]+/manifest\.json$")
        for path in sorted(self.files):
            if not pattern.match(path):
                continue
            manifest = json.loads(self.raw(path))
            prefix = path.rsplit("/", 1)[0]
            rows.append({
                "run_id": manifest.get("run_id", prefix.rsplit("/", 1)[-1]),
                "path": prefix, "status": manifest.get("status", "unknown"),
                "updated_utc": manifest.get("updated_utc", ""),
                "has_evaluations": self.has(prefix + "/evaluations.jsonl") or self.has(prefix + "/evaluations.csv"),
                "evaluation_records": manifest.get("evaluation_records"),
                "actual_simulator_calls": manifest.get("actual_candidate_simulator_calls"),
                "commit": self.commit,
            })
        return pd.DataFrame(rows, columns=["run_id", "path", "status", "updated_utc", "has_evaluations",
                                           "evaluation_records", "actual_simulator_calls", "commit"])


def select_run(inventory, run_id=None, allow_partial=False):
    if inventory.empty:
        raise ArchiveNotReady("No run manifests were found under Evolutionary Control/results*.")
    candidates = inventory
    if run_id:
        candidates = candidates[(candidates.run_id == run_id) | (candidates.path == run_id)]
        if candidates.empty:
            raise ArchiveNotReady(f"Run {run_id!r} was not found at this source snapshot.")
        if len(candidates) != 1:
            raise ValueError("Run ID occurs in multiple result roots; specify its full repository path.")
    else:
        # Follow the newest run even while its measurements are being uploaded.
        # Falling back to an older completed archive could silently analyze a
        # different LIGHT/FULL experiment than the user is currently running.
        candidates = candidates.sort_values(["updated_utc", "run_id"]).tail(1)
    ready = candidates[candidates.has_evaluations.astype(bool)]
    if not allow_partial:
        ready = ready[ready.status.eq("completed")]
    if ready.empty:
        details = "; ".join(f"{r.run_id}: {r.status}, evaluations={'yes' if r.has_evaluations else 'not uploaded'}"
                            for r in candidates.itertuples())
        raise ArchiveNotReady(
            "No completed evaluation archive is available. The producer uploads metadata at startup "
            "and the measurement files when its final publication completes. " + details
        )
    return ready.sort_values(["updated_utc", "run_id"]).iloc[-1].to_dict()


@dataclass
class Archive:
    root: Path
    config: dict
    manifest: dict
    source: dict
    records: list
    protocols: dict
    history: list


def _validate_manifest_file(root, relative, manifest, required=True):
    relative = safe_relative(relative)
    path = Path(root) / relative
    if not path.exists():
        if required:
            raise FileNotFoundError(relative)
        return None
    index = {item["path"]: item for item in manifest.get("artifacts", [])}
    item = index.get(relative)
    if item is None:
        raise ArchiveIntegrityError(f"{relative} has no integrity record in the source manifest.")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != item["bytes"] or digest != item["sha256"]:
        raise ArchiveIntegrityError(f"Source manifest checksum/size mismatch: {relative}")
    return {"path": relative, "bytes": len(data), "sha256": digest}


def open_local_archive(root, allow_partial=False, source=None):
    root = Path(root).resolve()
    if not (root / "manifest.json").exists():
        raise ValueError("Select one run directory containing manifest.json and config.json.")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "completed" and not allow_partial:
        raise ArchiveNotReady(f"Run status is {manifest.get('status')!r}; complete the producer or explicitly enable partial analysis.")
    _validate_manifest_file(root, "config.json", manifest)
    config = json.loads((root / "config.json").read_text())
    if str(config.get("schema_version")) not in ("1", "1.0"):
        raise ValueError("Only Evolutionary_Grammar_Search export schema 1.0 is supported.")
    if "run_id" in config:
        config_id, manifest_id = config["run_id"], manifest.get("run_id")
        if (not isinstance(config_id, str) or not config_id.strip() or
                not isinstance(manifest_id, str) or not manifest_id.strip() or
                config_id != manifest_id):
            raise ArchiveIntegrityError("Configuration and manifest run identities disagree or are invalid.")
    ledger = next((x for x in ("evaluations.jsonl", "evaluations.csv") if (root / x).exists()), None)
    if ledger is None:
        raise ArchiveNotReady("The run contains metadata but has not published evaluations yet.")
    verified = [_validate_manifest_file(root, ledger, manifest)]
    records = read_rows(root, "evaluations")
    if not records:
        raise ArchiveNotReady("The published evaluation ledger is empty.")
    ids = [r.get("candidate_id") for r in records]
    if any(not isinstance(cid, str) or not cid for cid in ids) or len(ids) != len(set(ids)):
        raise ValueError("Physical ledger candidate IDs must be nonempty and unique within one run.")
    protocols = {}
    if (root / "protocols.jsonl").exists():
        verified.append(_validate_manifest_file(root, "protocols.jsonl", manifest))
        for item in read_jsonl(root / "protocols.jsonl"):
            cid, protocol = item["candidate_id"], item["protocol"]
            if cid in protocols and protocols[cid] != protocol:
                raise ArchiveIntegrityError("Conflicting protocol entries for candidate: " + str(cid))
            protocols[cid] = protocol
    for row in records:
        if isinstance(row.get("protocol"), dict):
            cid, protocol = row["candidate_id"], row["protocol"]
            # Python container equality compares numerically equal int/float
            # values equally, without relying on serialized key order.
            if cid in protocols and protocols[cid] != protocol:
                raise ArchiveIntegrityError("Conflicting protocol copies for candidate: " + cid)
            protocols.setdefault(cid, protocol)
    history = []
    if (root / "campaign_history.csv").exists():
        verified.append(_validate_manifest_file(root, "campaign_history.csv", manifest))
        history = read_rows(root, "campaign_history")
    receipt = dict(source or {"kind": "local", "path": str(root)})
    receipt.update(run_id=manifest.get("run_id", root.name), status=manifest.get("status"),
                   source_manifest_sha256=hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
                   verified_tables=verified, selective_materialization=True)
    return Archive(root, config, manifest, receipt, records, protocols, history)


def open_zip_archive(path, cache_dir, allow_partial=False):
    path = Path(path)
    destination = Path(cache_dir) / ("zip_" + hashlib.sha256(path.read_bytes()).hexdigest()[:16])
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            name = safe_relative(entry.filename)
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symbolic links are not accepted in a run ZIP.")
            target = destination / name
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
    manifests = list(destination.rglob("manifest.json"))
    roots = [p.parent for p in manifests if (p.parent / "config.json").exists()]
    if len(roots) != 1:
        raise ValueError("ZIP must contain exactly one run with a manifest and configuration.")
    return open_local_archive(roots[0], allow_partial, {"kind": "zip", "path": str(path.resolve())})


def materialize_github_run(snapshot, selected, cache_dir, allow_partial=False, workers=6):
    prefix = selected["path"]
    root = Path(cache_dir) / snapshot.commit / selected["run_id"]
    root.mkdir(parents=True, exist_ok=True)
    manifest_bytes = snapshot.raw(prefix + "/manifest.json")
    manifest = json.loads(manifest_bytes)
    (root / "manifest.json").write_bytes(manifest_bytes)
    index = {item["path"]: item for item in manifest.get("artifacts", [])}

    def fetch(relative):
        relative = safe_relative(relative)
        item = index.get(relative)
        if item is None:
            raise ValueError("Artifact is absent from manifest: " + relative)
        path = root / relative
        if path.exists():
            try:
                return _validate_manifest_file(root, relative, manifest)
            except ValueError:
                pass
        data = snapshot.artifact(prefix + "/" + relative)
        if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("Remote artifact integrity mismatch: " + relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".download")
        temporary.write_bytes(data)
        temporary.replace(path)
        return {"path": relative, "bytes": len(data), "sha256": item["sha256"]}

    base = ["config.json"]
    for names in (("evaluations.jsonl", "evaluations.csv"), ("protocols.jsonl",),
                  ("campaign_history.csv",), ("mechanisms.json",), ("calibration.json",), ("environment.json",)):
        found = next((p for p in names if snapshot.has(prefix + "/" + p)), None)
        if found:
            base.append(found)
    for name in base:
        fetch(name)
    records = read_rows(root, "evaluations")
    # Full/partial failure records are retained; only common-target traces are needed for fitting.
    required = sorted({safe_relative(r.get("trace_path") or f"traces/{r['candidate_id']}.npz")
                       for r in records if is_true(r.get("target_reached"))})
    available = [p for p in required if snapshot.has(prefix + "/" + p)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        receipts = list(pool.map(fetch, available))
    source = {"kind": "github", "repository": snapshot.repository, "commit": snapshot.commit,
              "run_path": prefix, "downloaded_trace_count": len(receipts),
              "missing_trace_paths": sorted(set(required) - set(available))}
    return open_local_archive(root, allow_partial=allow_partial, source=source)


def build_dataset(archive, extract_features, executed_command_key, cohort="target_reached"):
    if cohort not in ("target_reached", "within_diagnostic_window"):
        raise ValueError("Unknown analysis cohort")
    records, config = archive.records, archive.config
    run_id = archive.source["run_id"]
    physics_id = hashlib.sha256(json.dumps(config.get("physics"), sort_keys=True).encode()).hexdigest()
    memberships = {}
    for row in archive.history:
        memberships.setdefault(row["candidate_id"], []).append(row)
    ledger_by_id = {r["candidate_id"]: r for r in records}
    exclusions, candidates, catalogue = [], [], {}
    traces_verified, trace_keys = set(), {}
    for row in records:
        cid = row["candidate_id"]
        reason = None
        if not is_true(row.get("target_reached")):
            reason = "not_target_reached:" + str(row.get("status"))
        elif cohort == "within_diagnostic_window" and not is_true(row.get("within_diagnostic_window")):
            reason = "outside_diagnostic_window"
        protocol = archive.protocols.get(cid)
        if reason is None and protocol is None:
            reason = "missing_protocol"
        if reason:
            exclusions.append({"candidate_id": cid, "reason": reason, "status": row.get("status")})
            continue
        relative = row.get("trace_path") or f"traces/{cid}.npz"
        if not (archive.root / safe_relative(relative)).exists() and row.get("cached_from") in ledger_by_id:
            origin = ledger_by_id[row["cached_from"]]
            relative = origin.get("trace_path") or f"traces/{origin['candidate_id']}.npz"
        try:
            _validate_manifest_file(archive.root, relative, archive.manifest)
            with np.load(archive.root / safe_relative(relative), allow_pickle=False) as z:
                trace = {name: z[name] for name in z.files}
            features, definitions, diagnostics = extract_features(trace, protocol, config)
            key = executed_command_key(trace)
            traces_verified.add(relative)
            trace_keys[cid] = sorted(trace)
            # The event-defined duration is an integrity check, not a new target.
            actual_duration = (float(trace["t_s"][-1]) - float(trace["t_s"][0])) / 60
            if not np.isclose(actual_duration, float(row["time_min"]), rtol=1e-6, atol=1e-6):
                raise ValueError("Trace duration disagrees with recorded time-to-target")
        except ArchiveIntegrityError:
            # Corruption must not quietly change which scientific cases enter
            # the cohort. A missing/invalid trace is separately reported below.
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            exclusions.append({"candidate_id": cid, "reason": type(exc).__name__ + ":" + str(exc), "status": row.get("status")})
            continue
        for definition in definitions:
            name = definition["name"]
            if name in catalogue and catalogue[name] != definition:
                raise ValueError("Feature definition changed across protocols: " + name)
            catalogue[name] = definition
        origins = memberships.get(cid, [row])
        families = {str(r.get("grammar")) for r in origins if r.get("grammar") in GRAMMARS}
        shared = row.get("selection_reason") == "shared_initial" or row.get("method") == "initial"
        if shared:
            families.update(config.get("grammars", GRAMMARS))
        seeds = {int(r.get("seed", row.get("seed", -1))) for r in origins}
        methods = {str(r.get("method", row.get("method", "unknown"))) for r in origins}
        item = {
            "sample_id": run_id + ":" + cid, "candidate_id": cid, "run_id": run_id,
            "group_id": physics_id[:12] + ":" + str(key),
            "physical_program_key": row.get("physical_program_key"),
            "grammar": next(iter(families)) if len(families) == 1 else "shared",
            "seed": next(iter(seeds)) if len(seeds) == 1 else -1,
            "method": next(iter(methods)) if len(methods) == 1 else "shared",
            "grammar_memberships": "|".join(sorted(families)), "method_memberships": "|".join(sorted(methods)),
            "generation": row.get("generation", 0), "target_reached": True,
            "within_diagnostic_window": is_true(row.get("within_diagnostic_window")),
            "actual_simulation": is_true(row.get("actual_simulation", True)),
            "status": row.get("status"), "trace_path": relative,
            "time_min": row.get("time_min"), **{t: row.get(t) for t in DAMAGE_TARGETS},
            **features, **{"diag__" + k: v for k, v in diagnostics.items()},
        }
        candidates.append(item)
    raw = pd.DataFrame(candidates)
    aliases, unique_rows = [], []
    if not raw.empty:
        # Take the transitive union of both equivalence relations. Reassigning
        # physical groups independently can split A~B (physical) and B~C
        # (executed command) into separate train/test groups.
        parent = list(range(len(raw)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[max(a, b)] = min(a, b)

        identities = {}
        for i, row in raw.iterrows():
            keys = [("executed", row["group_id"])]
            physical = row.get("physical_program_key")
            if isinstance(physical, str) and physical:
                keys.append(("physical", physical))
            for key in keys:
                if key in identities:
                    union(i, identities[key])
                else:
                    identities[key] = i
        original_groups = raw["group_id"].tolist()
        raw["group_id"] = [original_groups[find(i)] for i in range(len(raw))]
        for group, members in raw.groupby("group_id", sort=False):
            # Prefer an actual solve; otherwise preserve deterministic first appearance.
            representative = members.sort_values("actual_simulation", ascending=False, kind="stable").iloc[0].to_dict()
            families = set("|".join(members.grammar_memberships).split("|")) - {""}
            methods = set("|".join(members.method_memberships).split("|")) - {""}
            seeds = set(members.seed)
            representative.update(
                grammar=next(iter(families)) if len(families) == 1 else "shared",
                method=next(iter(methods)) if len(methods) == 1 else "shared",
                seed=next(iter(seeds)) if len(seeds) == 1 else -1,
                grammar_memberships="|".join(sorted(families)), method_memberships="|".join(sorted(methods)),
                alias_count=len(members),
            )
            unique_rows.append(representative)
            for row in members.to_dict("records"):
                aliases.append({"sample_id": row["sample_id"], "representative_id": representative["sample_id"],
                                "group_id": group, "grammar": row["grammar"], "method": row["method"],
                                "cache_or_equivalent": row["sample_id"] != representative["sample_id"],
                                **{"delta_" + t: float(row[t]) - float(representative[t])
                                   if row.get(t) is not None and representative.get(t) is not None else None
                                   for t in ("time_min",) + DAMAGE_TARGETS}})
    frame = pd.DataFrame(unique_rows)
    source = dict(archive.source, physics_fingerprint=physics_id, cohort=cohort,
                  ledger_rows=len(records), logical_history_rows=len(archive.history),
                  verified_trace_count=len(traces_verified), usable_before_dedup=len(raw),
                  independent_command_rows=len(frame), excluded_rows=len(exclusions),
                  cache_hits=sum(is_true(r.get("cache_hit")) for r in records),
                  actual_simulator_calls=sum(is_true(r.get("actual_simulation", True)) for r in records))
    return {"frame": frame, "catalog": list(catalogue.values()), "exclusions": pd.DataFrame(exclusions),
            "aliases": pd.DataFrame(aliases), "source": source, "trace_channels": trace_keys,
            "ledger": pd.DataFrame(records)}


def operation_contrasts(archive):
    """Local observed parent-child differences; never call these isolated causal effects."""
    by_id = {r["candidate_id"]: r for r in archive.records}
    rows = []
    for child in archive.records:
        parents = child.get("parents") or []
        if not isinstance(parents, list):
            continue
        for parent_id in parents:
            parent = by_id.get(parent_id)
            valid = parent is not None and is_true(parent.get("target_reached")) and is_true(child.get("target_reached"))
            row = {"run_id": archive.source["run_id"], "child_id": child["candidate_id"], "parent_id": parent_id,
                   "operator": child.get("operator", ""), "parent_count": len(parents),
                   "both_reached_target": valid,
                   "interpretation": "observed local edit response; compound operations are not isolated"}
            for target in ("time_min",) + DAMAGE_TARGETS:
                a, b = (parent or {}).get(target), child.get(target)
                row["delta_" + target] = float(b) - float(a) if valid and a is not None and b is not None else None
            rows.append(row)
    return pd.DataFrame(rows, columns=["run_id", "child_id", "parent_id", "operator", "parent_count",
                                      "both_reached_target", "interpretation"] + ["delta_" + t for t in ("time_min",) + DAMAGE_TARGETS])
