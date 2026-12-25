"""Compressed, hash-verified parameter features and posterior node weights."""
from __future__ import annotations
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import numpy as np
from ah_parameters import parameter_grid, functional_parameter_features


def parameters_enabled(config):
    return bool(config.get("functional_parameters", {}).get("enabled", False))


def _inside(run_dir, relative):
    root = Path(run_dir).resolve()
    path = (root / str(relative)).resolve()
    if path == root or root not in path.parents:
        raise ValueError("Parameter sidecar must stay within its run directory")
    return path


@lru_cache(maxsize=512)
def _read_tensor(path, expected_sha, grid_id, node_count, stat_signature):
    p = Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Parameter feature checksum mismatch: " + p.name)
    with np.load(p, allow_pickle=False) as data:
        if str(data["grid_id"].item()) != grid_id:
            raise ValueError("Parameter features belong to another prior grid")
        tensor = np.asarray(data["features"], dtype=float)
    if tensor.shape != (4, int(node_count)) or np.any(~np.isfinite(tensor)) or np.any(tensor < 0):
        raise ValueError("Invalid parameter-dependent electrical feature tensor")
    tensor.setflags(write=False)
    return tensor


def load_parameter_features(record, run_dir, config):
    """Load observed functionals for all prior nodes, without damage labels."""
    grid = parameter_grid(config)
    if record.get("functional_parameter_grid_id") != grid["grid_id"]:
        raise ValueError("Observed functional parameters do not match this prior grid")
    if "parameter_features" in record:
        tensor = np.asarray(record["parameter_features"], float)
        if tensor.shape != (4, grid["nodes_per_hypothesis"]) or np.any(~np.isfinite(tensor)) or np.any(tensor < 0):
            raise ValueError("Invalid in-memory functional parameter tensor")
        return tensor
    relative, checksum = record.get("parameter_feature_path"), record.get("parameter_feature_sha256")
    if not relative or not checksum:
        raise ValueError("Eligible V4 observation lacks its parameter-feature sidecar")
    path = _inside(run_dir, relative)
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _read_tensor(str(path), checksum, grid["grid_id"], grid["nodes_per_hypothesis"], signature)


def persist_parameter_features(record, trace, run_dir, config):
    """Write one physical observation's tensor before appending its JSON row."""
    if not parameters_enabled(config) or not record.get("eligible_damage"):
        return
    if record.get("parameter_feature_path"):
        load_parameter_features(record, run_dir, config)
        return
    if not trace:
        relative = record.get("trace_path")
        if not relative:
            raise ValueError("Parameter inference requires the realized voltage/current trace")
        with np.load(_inside(run_dir, relative), allow_pickle=False) as data:
            trace = {key: data[key] for key in data.files}
    grid = parameter_grid(config)
    tensor = functional_parameter_features(trace, config, observation_time_s=record["observation_time_s"])
    if tensor.shape != (4, grid["nodes_per_hypothesis"]) or np.any(~np.isfinite(tensor)) or np.any(tensor < 0):
        raise ValueError("Invalid functional parameter tensor")
    physical_id = str(record.get("physical_observation_id", record["candidate_id"]))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", physical_id):
        physical_id = hashlib.sha256(physical_id.encode()).hexdigest()
    relative = "parameter_features/" + physical_id + ".npz"
    path = _inside(run_dir, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, features=tensor, grid_id=np.asarray(grid["grid_id"]),
                            observation_time_s=float(record["observation_time_s"]))
    temp.replace(path)
    record.update(parameter_feature_path=relative,
                  parameter_feature_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  functional_parameter_grid_id=grid["grid_id"], parameter_feature_shape=list(tensor.shape),
                  parameter_feature_source="realized prescheduled electrical prefix; full prior grid")


def training_records_with_parameters(records, run_dir, config):
    """Temporary DKL input copies; tensors are never serialized in JSON rows."""
    if not parameters_enabled(config):
        return records
    out = []
    for record in records:
        value = dict(record)
        if value.get("eligible_damage"):
            value["parameter_features"] = load_parameter_features(value, run_dir, config)
            value["parameter_grid_id"] = value["functional_parameter_grid_id"]
        out.append(value)
    return out


def persist_posterior_weights(snapshot, run_dir):
    raw = snapshot.pop("_parameter_weights", None)
    if raw is None:
        return snapshot
    weights = np.asarray(raw, float)
    if weights.ndim != 2 or weights.shape[0] != 4 or np.any(weights < 0) or not np.allclose(weights.sum(1), 1):
        raise ValueError("Invalid parameter posterior weights")
    campaign = str(snapshot["campaign"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", campaign):
        raise ValueError("Unsafe campaign identity")
    suffix = "prior" if int(snapshot["round"]) < 0 else f"round{int(snapshot['round']):04d}"
    relative = f"parameter_posteriors/{campaign}_{suffix}.npz"
    path = _inside(run_dir, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, weights=weights, grid_id=np.asarray(snapshot["functional_parameter_grid_id"]))
    temp.replace(path)
    snapshot["parameter_posterior_path"] = relative
    snapshot["parameter_posterior_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def verify_parameter_sidecars(run_dir, records, history, config):
    if not parameters_enabled(config):
        return
    # A same-process resume must re-read durable bytes, even if a previous
    # fitting step populated the cache. Stat signatures also protect live fits.
    _read_tensor.cache_clear()
    seen = set()
    for record in records:
        if record.get("eligible_damage") and record.get("parameter_feature_path") not in seen:
            load_parameter_features(record, run_dir, config)
            seen.add(record.get("parameter_feature_path"))
    grid = parameter_grid(config)
    for snapshot in history:
        relative = snapshot.get("parameter_posterior_path")
        if not relative:
            raise ValueError("V4 parameter history lacks its saved posterior weights")
        path = _inside(run_dir, relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot.get("parameter_posterior_sha256"):
            raise ValueError("Parameter posterior checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            if str(data["grid_id"].item()) != grid["grid_id"]:
                raise ValueError("Parameter posterior belongs to a different prior grid")
            weights = np.asarray(data["weights"], float)
        if weights.shape != (4, grid["nodes_per_hypothesis"]) or np.any(weights < 0) or not np.allclose(weights.sum(1), 1):
            raise ValueError("Invalid resumed parameter posterior weights")
