"""Persistent experiment journal and diagnostics for fixed-grammar battery search.

All plotted damage values are simulator outputs. Optimizer rewards and failure
penalties are deliberately kept separate from those physical measurements.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


GRAMMAR_COLORS = {"hold": "#4267ac", "ramp": "#d47828", "lagrange": "#238b63", "fourier": "#9258a5"}
CONTROL_COLORS = {0: "#b9d8f6", 1: "#bce8c8"}
METHOD_MARKERS = {"random":"o","dkl-random":"D","ga":"s","dkl-ga":"^","gflownet":"P","dkl-gflownet":"X"}


def json_safe(value):
    """JSON-compatible scientific values, with unavailable numbers as null."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()
                if str(k).lower() not in {"token", "access_token", "github_token", "authorization", "password"}}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    """Replace a JSON file atomically so checkpoints cannot be half-written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(data + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(json_safe(value), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def environment_record():
    versions = {}
    for name in ("pybamm", "pybammsolvers", "numpy", "scipy", "pandas", "matplotlib", "torch", "nbformat", "nbclient"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "packages": versions}


def refresh_manifest(run_dir, status=None, **extra):
    run_dir = Path(run_dir)
    path = run_dir / "manifest.json"
    current = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "run_id": run_dir.name}
    if status is not None:
        current["status"] = status
    current.update(json_safe(extra))
    current["updated_utc"] = datetime.now(timezone.utc).isoformat()
    artifacts = []
    for file in sorted(run_dir.rglob("*")):
        if not file.is_file() or file.is_symlink() or file == path or file.suffix in {".tmp", ".zip", ".pyc"}:
            continue
        if any(part in {"__pycache__", ".ipynb_checkpoints", ".git", "_checkpoints"} for part in file.relative_to(run_dir).parts):
            continue
        artifacts.append({"path": file.relative_to(run_dir).as_posix(), "bytes": file.stat().st_size,
                          "sha256": file_digest(file)})
    current["artifacts"] = artifacts
    current["total_artifact_bytes"] = sum(a["bytes"] for a in artifacts)
    save_json(path, current)
    return current


class DiskProposalLedger:
    """Stream the complete HEAVY proposal archive; cache only final pools for plotting."""
    def __init__(self,path):
        self.path=Path(path); self.count=0; self.selected_count=0; self.columns=set(); self.latest={}
        for row in self: self._index(row)
    def __iter__(self):
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip(): yield json.loads(line)
    def __len__(self): return self.count
    def _index(self,row):
        self.count+=1; self.selected_count+=int(bool(row.get("selected",False))); self.columns.update(row)
        if "dkl" in str(row["method"]).lower():
            key=(row["grammar"],row["method"],row["seed"])
            gen=row["generation"]
            if key not in self.latest or gen>self.latest[key][0]: self.latest[key]=(gen,[])
            if gen==self.latest[key][0]:
                self.latest[key][1].append({k:row.get(k) for k in ("generation","pred_mean","pred_std","acquisition","latent","selected","selection_reason")})
    def append(self,row):
        append_jsonl(self.path,row); self._index(row)

class RunJournal:
    """Append-only experiment records with atomic per-candidate trace files.

    The object is callable as journal(event, payload), matching run_campaign.
    Reopening an existing directory preserves its records; a fresh experiment
    must use a new run_id. Numerical failures are saved like any other outcome.
    """

    def __init__(self, run_dir, cfg):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "traces").mkdir(exist_ok=True)
        (self.run_dir / "figures").mkdir(exist_ok=True)
        self.records = read_jsonl(self.run_dir / "evaluations.jsonl")
        self.proposals = DiskProposalLedger(self.run_dir / "proposals.jsonl") if cfg.get("profile")=="HEAVY" else read_jsonl(self.run_dir / "proposals.jsonl")
        self.generations = read_jsonl(self.run_dir / "generations.jsonl")
        self.protocols = {r["candidate_id"]: r["protocol"] for r in read_jsonl(self.run_dir / "protocols.jsonl")}
        existing = self.run_dir / "config.json"
        if existing.exists() and json.loads(existing.read_text()) != json_safe(cfg):
            raise ValueError("Existing run directory has a different configuration; choose a new run_id.")
        save_json(existing, cfg)
        save_json(self.run_dir / "environment.json", environment_record())
        manifest_path = self.run_dir / "manifest.json"
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        refresh_manifest(self.run_dir, status="started", created_utc=previous.get("created_utc", datetime.now(timezone.utc).isoformat()))

    def save_evaluation(self, record, trace=None, protocol=None):
        record = dict(record)
        cid = str(record["candidate_id"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", cid):
            raise ValueError("candidate_id must be a safe file name")
        if trace:
            arrays = {}
            for key, value in trace.items():
                if value is None:
                    continue
                array = np.asarray(value)
                if array.dtype == object:
                    array = array.astype(str)
                arrays[key] = array
            destination = self.run_dir / "traces" / f"{cid}.npz"
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **arrays)
            os.replace(temporary, destination)
            record["trace_path"] = f"traces/{cid}.npz"
        if protocol is None:
            protocol = record.get("protocol")
        if protocol is not None and cid not in self.protocols:
            self.protocols[cid] = protocol
            append_jsonl(self.run_dir / "protocols.jsonl", {"candidate_id": cid, "protocol": protocol})
        clean = json_safe(record)
        self.records.append(clean)
        append_jsonl(self.run_dir / "evaluations.jsonl", clean)
        return clean

    def save_proposals(self, rows):
        for row in rows:
            clean = json_safe(row)
            self.proposals.append(clean)
            if not isinstance(self.proposals, DiskProposalLedger): append_jsonl(self.run_dir / "proposals.jsonl", clean)

    def __call__(self, event, payload):
        if event == "evaluation":
            self.save_evaluation(payload["record"], payload.get("trace"), payload.get("protocol"))
        elif event == "proposal":
            self.save_proposals([payload])
        elif event == "proposals":
            self.save_proposals(payload)
        elif event == "generation":
            clean = json_safe(payload)
            self.generations.append(clean)
            append_jsonl(self.run_dir / "generations.jsonl", clean)
        elif event == "checkpoint":
            # Latest recovery data; proposals already have their own ledger.
            clean = {key: value for key, value in payload.items() if key != "proposals"}
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{payload.get('grammar')}_{payload.get('method')}_{payload.get('seed')}.json")
            save_json(self.run_dir / "checkpoint" / name, clean)
        else:
            append_jsonl(self.run_dir / "events.jsonl", {"event": event, "payload": payload})

    def finalize(self, status="completed", **extra):
        return refresh_manifest(self.run_dir, status=status, evaluation_records=len(self.records),
                                proposal_records=len(self.proposals), **extra)


def records_frame(records):
    frame = pd.DataFrame([json_safe(r) for r in records])
    for column, default in (("candidate_id", ""), ("grammar", "unknown"), ("method", "initial"),
                            ("seed", 0), ("generation", -1), ("status", "unknown")):
        if column not in frame:
            frame[column] = default
    if "target_reached" not in frame:
        frame["target_reached"] = frame.get("completed", False)
    frame["target_reached"] = frame["target_reached"].fillna(False).astype(bool)
    if "time_min" not in frame:
        source = next((name for name in ("t_target_s", "time_to_target_s", "charging_time_s") if name in frame), None)
        frame["time_min"] = pd.to_numeric(frame[source], errors="coerce") / 60 if source else np.nan
    frame["time_min"] = pd.to_numeric(frame["time_min"], errors="coerce").where(frame["target_reached"])
    for column in ("gross_mAh", "peak_mAh", "dead_mAh", "exposure_mAh_min", "elapsed_s", "final_soc", "wall_s"):
        if column not in frame:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def pareto_indices(values):
    """Indices of finite, nondominated rows for two minimized objectives."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.empty(0, dtype=int)
    finite = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not len(finite): return np.empty(0,dtype=int)
    order=finite[np.lexsort((values[finite,1],values[finite,0]))]
    keep=[]; best_y=np.inf; best_x=np.nan
    for i in order:
        x,y=values[i]
        if y<best_y:
            keep.append(i); best_x=x; best_y=y
        elif y==best_y and x==best_x:
            keep.append(i)
    return np.asarray(sorted(keep),dtype=int)


def hypervolume_2d(values, reference):
    values = np.asarray(values, dtype=float).reshape(-1, 2)
    reference = np.asarray(reference, dtype=float)
    if not np.all(np.isfinite(reference)) or np.any(reference <= 0):
        raise ValueError("Hypervolume reference must be finite and positive")
    normalized = values / reference
    normalized = normalized[np.isfinite(normalized).all(axis=1) & (normalized >= 0).all(axis=1) & (normalized < 1).all(axis=1)]
    if len(normalized) == 0:
        return 0.0
    front = normalized[pareto_indices(normalized)]
    front = front[np.argsort(front[:, 0])]
    area, previous_y = 0.0, 1.0
    for x, y in front:
        if y < previous_y:
            area += (1.0 - x) * (previous_y - y)
            previous_y = y
    return float(area)


def _save_figure(fig, folder, name):
    path = Path(folder) / name
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _write_csv(path, rows):
    if isinstance(rows, DiskProposalLedger):
        columns=sorted(rows.columns) or ["candidate_id"]
    else:
        rows = [json_safe(row) for row in rows]
        columns = sorted(set().union(*(row.keys() for row in rows))) if rows else ["candidate_id"]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def _label(group):
    return " / ".join(str(v) for v in group)


def _window_violation(record):
    within = record.get("within_diagnostic_window")
    if isinstance(within, (bool, np.bool_)):
        return not bool(within)
    flags = record.get("window_flags")
    if isinstance(flags, dict):
        return any(bool(value) for value in flags.values())
    if isinstance(flags, (list, tuple)):
        return bool(flags)
    return isinstance(flags, str) and flags.strip().lower() not in {"", "[]", "{}", "none", "null"}


def plot_pareto(frame, folder):
    metrics = [("gross_mAh", "Gross deposited lithium [mAh]"), ("peak_mAh", "Peak active plated lithium [mAh]"),
               ("dead_mAh", "New dead lithium [mAh]"), ("exposure_mAh_min", "Plated-lithium exposure [mAh min]")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    successful = frame[frame.target_reached]
    groups = list(successful.groupby(["grammar", "method", "seed"], sort=False))
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        for key, group in groups:
            values = group[["time_min", metric]].to_numpy(float)
            good = np.isfinite(values).all(axis=1)
            values = values[good]
            if not len(values):
                continue
            color = GRAMMAR_COLORS.get(str(key[0]), "#555555")
            marker = METHOD_MARKERS.get(str(key[1]).lower(), "o")
            ax.scatter(values[:, 0], values[:, 1], color=color, marker=marker, alpha=.22, s=18)
            flagged = np.asarray([_window_violation(record) for record in group.loc[good].to_dict("records")])
            if flagged.any():
                ax.scatter(values[flagged, 0], values[flagged, 1], facecolors="none", edgecolors="#ba252e",
                           s=48, linewidths=1.1, label="Diagnostic-window excursion")
            front = values[pareto_indices(values)]
            front = front[np.argsort(front[:, 0])]
            ax.plot(front[:, 0], front[:, 1], color=color, marker=marker, linewidth=1.3, markersize=4, label=_label(key))
        if not groups:
            ax.text(.5, .5, "No protocol reached the target.\nPartial results remain in the evaluation table.", ha="center", va="center", transform=ax.transAxes)
        ax.set(xlabel="Time to target [min]", ylabel=ylabel)
        # Preserve severe-damage outcomes while keeping the low-damage front legible.
        ax.set_yscale("symlog", linthresh=.001 if metric == "dead_mAh" else 1.)
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        fig.legend(unique.values(), unique.keys(), loc="lower center", bbox_to_anchor=(.5, -.17), ncol=3, fontsize=8)
    fig.suptitle("Observed target-reaching protocols and nondominated fronts\nRed outlines: diagnostic-window excursions. Logarithmic damage axes, linear near zero.", y=1.025)
    return _save_figure(fig, folder, "pareto_fronts.png")


def plot_progress(frame, folder, cfg):
    search = cfg.get("search", {})
    reference = cfg.get("metrics", {}).get("hypervolume_reference", [180.0, 100.0])
    if isinstance(reference, dict):
        reference = [reference.get("time_min", 180), reference.get("gross_mAh", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for key, group in frame.groupby(["grammar", "method", "seed"], sort=False):
        group = group.reset_index(drop=True)
        color = GRAMMAR_COLORS.get(str(key[0]), "#555555")
        style = {"random":"--","dkl-random":"-.","ga":":","dkl-ga":"-","gflownet":(0,(5,1,1,1)),"dkl-gflownet":(0,(3,1,1,1,1,1))}.get(str(key[1]).lower(),"-")
        front_values, hv, completed = [], [], []
        for _, row in group.iterrows():
            if row.target_reached and np.isfinite(row.time_min) and np.isfinite(row.gross_mAh):
                front_values.append([row.time_min, row.gross_mAh])
            hv.append(hypervolume_2d(front_values, reference))
            completed.append(len(front_values))
        x = np.arange(1, len(group) + 1)
        axes[0].plot(x, hv, color=color, linestyle=style, label=_label(key))
        axes[1].plot(x, completed, color=color, linestyle=style)
        initial = group.get("sourceStage", group.get("source_stage", pd.Series("", index=group.index))).astype(str).eq("initial")
        initial = initial | (pd.to_numeric(group.generation, errors="coerce").fillna(-1) < 0)
        cached = group.get("cache_hit", pd.Series(False, index=group.index)).fillna(False).astype(bool)
        actual = group.get("actual_simulation", pd.Series(True, index=group.index)).fillna(True).astype(bool)
        elapsed = group.wall_s.fillna(0).where(~initial & ~cached & actual, 0).cumsum().to_numpy() / 60
        axes[2].plot(elapsed, hv, color=color, linestyle=style)
    axes[0].set(xlabel="Evaluation records within campaign", ylabel="Normalized time–gross-plating hypervolume")
    axes[1].set(xlabel="Evaluation records within campaign", ylabel="Target-reaching evaluations")
    axes[2].set(xlabel="Additional simulator time after shared initialization [min]", ylabel="Normalized hypervolume")
    for ax in axes:
        ax.grid(alpha=.2)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Reference point fixed at {float(reference[0]):g} min, {float(reference[1]):g} mAh; values outside it contribute zero\nSimulator time excludes DKL training; full wall time is recorded separately", fontsize=10)
    return _save_figure(fig, folder, "search_progress.png")


def plot_status(frame, folder):
    fig, axes = plt.subplots(1, 2, figsize=(13, 9))
    if len(frame):
        table = pd.crosstab(frame.grammar.astype(str) + " / " + frame.method.astype(str), frame.status)
        table.plot.barh(stacked=True, ax=axes[0], colormap="tab20")
        axes[0].set(xlabel="Evaluation records", ylabel="Campaign")
        incomplete = frame[~frame.target_reached]
        finite = incomplete.final_soc.dropna()
        if len(finite):
            axes[1].hist(finite, bins=min(15, max(3, len(finite))), color="#7c91a9", edgecolor="white")
        else:
            axes[1].text(.5, .5, "No finite incomplete-charge states", ha="center", transform=axes[1].transAxes)
    axes[1].set(xlabel="Final SOC of incomplete evaluations", ylabel="Count")
    fig.suptitle("Physical/model events, incomplete charging and numerical failures are separate outcomes")
    return _save_figure(fig, folder, "evaluation_outcomes.png")


def _latest_pools(proposals):
    if isinstance(proposals,DiskProposalLedger):
        return [(key,pd.DataFrame(rows)) for key,(_,rows) in proposals.latest.items()]
    if not proposals:
        return []
    frame = pd.DataFrame(proposals)
    for key, default in (("grammar", "unknown"), ("method", "unknown"), ("seed", 0), ("generation", 0)):
        if key not in frame:
            frame[key] = default
    pools = []
    for key, group in frame.groupby(["grammar", "method", "seed"], sort=False):
        if "dkl" not in str(key[1]).lower():
            continue
        selected = group[group.generation == group.generation.max()].copy()
        pools.append((key, selected))
    return pools


def plot_candidate_distributions(proposals, folder):
    pools = _latest_pools(proposals)
    nrows = max(1, len(pools))
    fig, axes = plt.subplots(nrows, 3, figsize=(13, 3.0 * nrows), squeeze=False)
    for row_index in range(nrows):
        if not pools:
            for ax in axes[row_index]:
                ax.text(.5, .5, "No DKL proposal pool recorded", ha="center", va="center", transform=ax.transAxes)
            continue
        key, pool = pools[row_index]
        for ax, field, title in zip(axes[row_index], ("pred_mean", "pred_std", "acquisition"),
                                   ("Predicted algorithm reward", "Predictive standard deviation", "UCB acquisition")):
            values = pd.to_numeric(pool.get(field, pd.Series(np.nan, index=pool.index)), errors="coerce")
            finite = values[np.isfinite(values)]
            selection = pool.get("selected", pd.Series(False, index=pool.index)).fillna(False).astype(bool)
            if len(finite):
                bins = np.histogram_bin_edges(finite, bins=min(20, max(3, len(finite) // 4)))
                ax.hist(finite, bins=bins, color="#c8cdd3", label="All proposals")
                chosen = values[selection & np.isfinite(values)]
                if len(chosen):
                    ax.hist(chosen, bins=bins, histtype="step", color="#be3838", linewidth=2, label="Selected")
                ax.legend(fontsize=7)
            else:
                ax.text(.5, .5, "DKL not active: scores unavailable\nFallback selections are logged", ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set(xlabel=title, ylabel="Count")
            ax.set_title(f"{_label(key)}; generation {int(pool.generation.iloc[0])}", fontsize=9)
    fig.suptitle("Candidate distributions before simulation selection", y=1.01)
    return _save_figure(fig, folder, "candidate_distributions.png")


def plot_latent(proposals, folder):
    pools = _latest_pools(proposals)
    n = max(1, len(pools))
    columns = min(2, n)
    rows = math.ceil(n / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6.2 * columns, 4.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for index in range(n):
        ax = list(axes.flat)[index]
        ax.set_visible(True)
        if not pools:
            ax.text(.5, .5, "No latent coordinates recorded", ha="center", va="center", transform=ax.transAxes)
            continue
        key, pool = pools[index]
        usable = [(j, value) for j, value in pool.get("latent", pd.Series(index=pool.index, dtype=object)).items()
                  if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2 and np.isfinite(np.asarray(value, float)).all()]
        if len(usable) < 2:
            ax.text(.5, .5, "No fitted DKL embedding in this pool", ha="center", va="center", transform=ax.transAxes)
        else:
            width = len(usable[0][1])
            usable = [(j, v) for j, v in usable if len(v) == width]
            latent = np.asarray([v for _, v in usable], dtype=float)
            centered = latent - latent.mean(axis=0)
            _, singular, right = np.linalg.svd(centered, full_matrices=False)
            xy = centered @ right[:2].T
            if xy.shape[1] == 1:
                xy = np.column_stack([xy[:, 0], np.zeros(len(xy))])
            ids = [j for j, _ in usable]
            p = pool.loc[ids]
            sigma = pd.to_numeric(p.get("pred_std", pd.Series(0.0, index=p.index)), errors="coerce").fillna(0)
            dots = ax.scatter(xy[:, 0], xy[:, 1], c=sigma, cmap="viridis", s=25, alpha=.8)
            fig.colorbar(dots, ax=ax, label="Predicted standard deviation")
            chosen = p.get("selected", pd.Series(False, index=p.index)).fillna(False).astype(bool).to_numpy()
            reasons = p.get("selection_reason", pd.Series("", index=p.index)).astype(str).to_numpy()
            random = chosen & np.asarray(["random" in value.lower() for value in reasons])
            top = chosen & ~random
            for mask, marker, color, title in ((top, "s", "#e34a33", "Prioritized"), (random, "D", "#1671bd", "Random")):
                if mask.any():
                    ax.scatter(xy[mask, 0], xy[mask, 1], facecolors="none", edgecolors=color, marker=marker, s=100, linewidths=1.8, label=title)
            if chosen.any():
                ax.legend(fontsize=8)
        ax.set(title=_label(key), xlabel="Latent principal component 1", ylabel="Latent principal component 2")
    fig.suptitle("Latest DKL pools: each panel uses its own fitted embedding and PCA projection\nAxes are not a common physical coordinate system", y=1.025, fontsize=10)
    return _save_figure(fig, folder, "latent_space.png")


def _control_spans(time, modes):
    if len(time) == 0:
        return []
    modes = np.asarray(modes)
    if modes.dtype.kind in {"U", "S", "O"}:
        modes = np.asarray([0 if str(m).upper() in {"I", "0"} else 1 for m in modes])
    changes = np.r_[0, np.flatnonzero(modes[1:] != modes[:-1]) + 1, len(time)]
    spans = []
    for left, right in zip(changes[:-1], changes[1:]):
        end = time[right] if right < len(time) else time[-1]
        spans.append((time[left], end, int(modes[left])))
    return spans


def plot_protocol_trace(run_dir, record, cfg, filename=None):
    run_dir = Path(run_dir)
    cid = str(record["candidate_id"])
    relative = record.get("trace_path") or f"traces/{cid}.npz"
    source = run_dir / relative
    if not source.exists():
        return None
    with np.load(source, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in archive.files}
    time = np.asarray(trace.get("t_s", []), float) / 60
    if not len(time):
        return None
    modes = np.asarray(trace.get("mode", np.zeros(len(time))), dtype=int)
    fig, axes = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
    for ax in axes:
        for start, end, mode in _control_spans(time, modes):
            ax.axvspan(start, end, color=CONTROL_COLORS.get(mode, "#dddddd"), alpha=.48, linewidth=0)
        ax.grid(alpha=.18)
    for ax, key, ylabel, command_mode in ((axes[0], "V_V", "Voltage [V]", 1), (axes[1], "I_A", "Current [A]\nnegative = charge", 0)):
        if key in trace:
            ax.plot(time, trace[key], color="#252525", label="Cell response")
        if "command" in trace:
            commanded = np.where(modes == command_mode, trace["command"], np.nan)
            ax.plot(time, commanded, linestyle="--", color="#bf4d18", linewidth=1, label="Applied command")
            if command_mode==1 and "raw_command" in trace and np.any(trace.get("voltage_clipped",0)):
                ax.plot(time,np.where(modes==1,trace["raw_command"],np.nan),ls=":",color="#a0498b",lw=1,label="Raw voltage waveform")
        if command_mode==1:
            ax.axhline(cfg["grammar"]["voltage_max_V"],ls=":",color="#a62d35",lw=1,label="Vmax")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=8)
    axes[2].plot(time, trace.get("soc", np.full(len(time), np.nan)), color="#252525")
    axes[2].axhline(cfg.get("physics", {}).get("target_soc", .8), linestyle=":", color="#a62d35", label="Target")
    axes[2].set_ylabel("Charge state")
    axes[2].legend(fontsize=8)
    for key, label, color in (("plated_mAh", "Active plated lithium", "#9c3b84"), ("dead_mAh", "Dead lithium", "#7b5c3c")):
        if key in trace:
            axes[3].plot(time, trace[key], label=label, color=color)
    axes[3].set_ylabel("Lithium inventory [mAh]")
    axes[3].legend(fontsize=8)
    if "gross_mAh" in trace:
        axes[4].plot(time, trace["gross_mAh"], color="#935824")
    axes[4].set(ylabel="Gross deposition [mAh]", xlabel="Elapsed time [min]")
    reached = bool(record.get("target_reached", record.get("completed", False)))
    time_min = record.get("time_min")
    if time_min is None or not np.isfinite(time_min):
        seconds = record.get("t_target_s", record.get("time_to_target_s"))
        time_min = seconds / 60 if seconds is not None and np.isfinite(seconds) else None
    timing = f"target in {time_min:.2f} min" if reached and time_min is not None else f"target not reached; observed {time[-1]:.2f} min"
    gross = record.get("gross_mAh")
    damage = f"gross deposition {gross:.4g} mAh" if gross is not None and np.isfinite(gross) else "gross deposition unavailable"
    fig.suptitle(f"{record.get('grammar', '')} / {record.get('method', '')} — {cid}\n{timing}; {damage}; {record.get('status', '')}\nProposed duration={record.get('planned_duration_s',0)/60:.2f} min; removed tail={record.get('duration_discarded_s',0)/60:.2f} min", y=1.015, fontsize=11)
    fig.legend(handles=[Patch(color=CONTROL_COLORS[0], label="Current control"), Patch(color=CONTROL_COLORS[1], label="Voltage control")],
               loc="lower center", bbox_to_anchor=(.5, -.015), ncol=2)
    return _save_figure(fig, run_dir / "figures", filename or f"protocol_{cid}.png")


def representative_records(frame):
    selections = []
    for grammar, group in frame[frame.target_reached].groupby("grammar", sort=False):
        valid = group[np.isfinite(group.time_min) & np.isfinite(group.gross_mAh)]
        if valid.empty:
            continue
        front = valid.iloc[pareto_indices(valid[["time_min", "gross_mAh"]].to_numpy(float))]
        values = front[["time_min", "gross_mAh"]].to_numpy(float)
        scale = np.maximum(np.ptp(values, axis=0), 1e-12)
        normalized = (values - values.min(axis=0)) / scale
        choices = [int(np.argmin(values[:, 0])), int(np.argmin(values[:, 1])), int(np.argmin(np.sum(normalized ** 2, axis=1)))]
        seen = set()
        for role, index in zip(("fastest", "lowest_plating", "balanced"), choices):
            row = front.iloc[index].to_dict()
            if row["candidate_id"] in seen:
                continue
            row["representative_role"] = role
            selections.append(row)
            seen.add(row["candidate_id"])
    return selections


def plot_grammar_usage(records, folder):
    rows = []
    for record in records:
        protocol = record.get("protocol")
        if not isinstance(protocol, dict):
            continue
        segments = protocol.get("segments", [])
        modes = [s.get("mode") for s in segments]
        rows.append({"grammar": record.get("grammar", protocol.get("grammar", "unknown")),
                     "segments": len(segments), "switches": sum(a != b for a, b in zip(modes[:-1], modes[1:])),
                     "parameters": sum(len(s.get("coeff", [])) + 1 + (2 if "phase" in s else 0) for s in segments)})
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, column, label in zip(axes, ("segments", "switches", "parameters"),
                                  ("Segment count", "Current/voltage switch count", "Continuous parameter count, including durations")):
        if len(table):
            for grammar, group in table.groupby("grammar", sort=False):
                ax.hist(group[column], bins=np.arange(group[column].min() - .5, group[column].max() + 1.5),
                        histtype="step", linewidth=1.6, label=grammar, color=GRAMMAR_COLORS.get(grammar))
        else:
            ax.text(.5, .5, "Protocol definitions unavailable", ha="center", transform=ax.transAxes)
        ax.set(xlabel=label, ylabel="Evaluated protocols")
    if len(table):
        axes[0].legend()
    fig.suptitle("Representation complexity: proposed variable-duration programs")
    return _save_figure(fig, folder, "grammar_usage.png")


def plot_truncation_diagnostics(frame, folder):
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for good,group in frame.groupby("target_reached"):
        label="Target reached" if good else "Incomplete / failed"
        axs[0].scatter(group.planned_duration_s/60,group.elapsed_s/60,s=15,alpha=.55,label=label)
        axs[1].scatter(group.segments_planned,group.segments_used,s=15,alpha=.55,label=label)
        axs[2].scatter(group.elapsed_s/60,group.final_soc,s=15,alpha=.55,label=label)
    max_t=max(float(frame.planned_duration_s.max()/60),1)
    axs[0].plot([0,max_t],[0,max_t],color="#777",ls=":")
    axs[0].set(xlabel="Planned duration [min]",ylabel="Executed duration [min]")
    axs[1].set(xlabel="Planned segments",ylabel="Executed segments")
    axs[2].set(xlabel="Executed duration [min]",ylabel="Final charge proxy")
    for ax in axs: ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Target-event truncation: planned vs executed waveform")
    return _save_figure(fig,folder,"truncation_diagnostics.png")

METHOD_COLORS=dict(zip(["Random","DKL-Random","GA","DKL-GA","GFlowNet","DKL-GFlowNet"],
                     ["#3974A4","#7EA9CE","#D08637","#8A5824","#278675","#74B5A2"]))
def extra_diagnostics(run_dir, frame, cfg):
    folder=run_dir/"figures"; out=[]
    G=pd.DataFrame(read_jsonl(run_dir/"generations.jsonl"))
    if len(G):
        _write_csv(run_dir/"generation_summary.csv",G.to_dict("records"))
        for field,title,fn in [("hypervolume_gross","Normalized time–gross hypervolume","generation_hypervolume.png"),("best_reward","Best scalar utility","generation_reward.png")]:
            fig,axs=plt.subplots(2,2,figsize=(12,7),squeeze=False)
            for ax,(family,group) in zip(axs.flat,G.groupby("grammar",sort=False)):
                for (method,seed),q in group.groupby(["method","seed"],sort=False):
                    ax.plot(q.generation,q[field],label=f"{method} / {seed}",color=METHOD_COLORS.get(method))
                ax.set(title=family,xlabel="Generation",ylabel=title); ax.grid(alpha=.2)
            h,l=axs.flat[0].get_legend_handles_labels()
            if h: fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,-.05),ncol=3,fontsize=9)
            out.append(_save_figure(fig,folder,fn))
        for family,group in frame.groupby("grammar",sort=False):
            fig,axs=plt.subplots(2,2,figsize=(11,8))
            for ax,(metric,label) in zip(axs.flat,[("gross_mAh","Gross mAh"),("peak_mAh","Peak mAh"),("dead_mAh","Dead Li mAh"),("exposure_mAh_min","Exposure mAh min")]):
                for (method,seed),q in group[group.target_reached].groupby(["method","seed"],sort=False):
                    a=q[["time_min",metric]].to_numpy(float); a=a[np.isfinite(a).all(1)]
                    if not len(a): continue
                    color=METHOD_COLORS.get(method)
                    ax.scatter(*a.T,c=color,s=12,alpha=.17)
                    front=a[pareto_indices(a)]; front=front[np.argsort(front[:,0])]
                    ax.plot(*front.T,c=color,marker=METHOD_MARKERS.get(method.lower(),"o"),ms=4,label=f"{method} / {seed}")
                ax.set(xlabel="Time to 80% [min]",ylabel=label,yscale="symlog"); ax.grid(alpha=.2)
            h,l=axs.flat[0].get_legend_handles_labels()
            if h: fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,-.04),ncol=3,fontsize=9)
            fig.suptitle(f"{family}: four observed time–damage fronts")
            out.append(_save_figure(fig,folder,f"pareto_{family}.png"))
        flow=G[G.get("flow_active",False)==True].copy() if "flow_active" in G else G.iloc[:0]
        if len(flow):
            fig,axs=plt.subplots(1,2,figsize=(12,4))
            for key,q in flow.groupby(["grammar","method","seed"]):
                loss=[d.get("final_loss",np.nan) for d in q.flow_diagnostics]; rep=[d.get("replay_count",np.nan) for d in q.flow_diagnostics]
                axs[0].plot(q.generation,loss,label=_label(key)); axs[1].plot(q.generation,rep)
            axs[0].set(xlabel="Generation",ylabel="Final trajectory-balance loss",yscale="symlog")
            axs[1].set(xlabel="Generation",ylabel="Exact replay count"); axs[0].legend(fontsize=7,ncol=2)
            out.append(_save_figure(fig,folder,"gflownet_diagnostics.png"))
    if "operator" in frame and "sourceStage" in frame:
        counts=frame[frame.sourceStage=="new"].groupby(["grammar","method","operator"],dropna=False).size().rename("count").reset_index()
        _write_csv(run_dir/"operator_counts.csv",counts.to_dict("records"))
        ga=counts[counts.method.isin(["GA","DKL-GA"])]
        if len(ga):
            tab=ga.pivot_table(index="operator",columns="method",values="count",aggfunc="sum",fill_value=0)
            fig,ax=plt.subplots(figsize=(12,max(5,len(tab)*.28)))
            tab.plot.barh(ax=ax); ax.set(xlabel="Selected physical evaluations",ylabel="Final operator label")
            out.append(_save_figure(fig,folder,"genetic_operator_counts.png"))
    # Prequential DKL predictions vs observed reward (not in-sample training).
    if "pred_mean" in frame and "reward" in frame:
        q=frame[np.isfinite(pd.to_numeric(frame.pred_mean,errors="coerce")) & (frame.sourceStage=="new")].copy()
        if len(q):
            q["error"]=q.pred_mean-q.reward; diag=[]
            fig,axs=plt.subplots(1,2,figsize=(11,4))
            for (method,grammar),r in q.groupby(["method","grammar"]):
                diag.append(dict(method=method,grammar=grammar,count=len(r),rmse=float(np.sqrt(np.mean(r.error**2))),completion_fraction=float(r.target_reached.mean())))
                axs[0].scatter(r.pred_mean,r.reward,s=14,alpha=.45,c=METHOD_COLORS.get(method),label=method)
            lo=min(q.pred_mean.min(),q.reward.min()); hi=max(q.pred_mean.max(),q.reward.max())
            axs[0].plot([lo,hi],[lo,hi],ls=":",color="black")
            axs[0].set(xlabel="Pre-evaluation predicted utility",ylabel="Measured utility")
            t=pd.DataFrame(diag); t.pivot(index="grammar",columns="method",values="rmse").plot.bar(ax=axs[1]); axs[1].set(ylabel="Prequential utility RMSE")
            _write_csv(run_dir/"dkl_prequential.csv",diag)
            out.append(_save_figure(fig,folder,"dkl_prequential.png"))
    return out

def plot_program_comparison(run_dir, record, cfg):
    from grammar import segment_value
    p=record.get("protocol"); q=record.get("executed_protocol")
    if not p or not q: return None
    fig,axs=plt.subplots(2,1,figsize=(9,5),sharex=True)
    for ax,mode in zip(axs,("I","V")):
        for program,ls,color,label in [(p,"--","#999999","Proposed"),(q,"-","#278675","Executed")]:
            t0=0.; first=True
            for s in program["segments"]:
                t1=t0+s["duration_s"]
                if s["mode"]==mode:
                    tau=np.linspace(0,1,129); v=segment_value(s,program["grammar"],tau)
                    if mode=="V": v=np.minimum(v,cfg["grammar"]["voltage_max_V"])
                    ax.plot((t0+tau*(t1-t0))/60,v,ls=ls,c=color,label=label if first else None,lw=2); first=False
                t0=t1
        ax.axvline(record["elapsed_s"]/60,c="#D99B36",ls=":",label="Termination")
        ax.set(ylabel="Current [A]" if mode=="I" else "Voltage [V]"); ax.grid(alpha=.2); ax.legend(fontsize=8)
    axs[1].set(xlabel="Time [min]")
    fig.suptitle("Proposed and exactly truncated control commands: "+record["candidate_id"])
    return _save_figure(fig,run_dir/"figures","program_"+record["grammar"]+"_"+record["candidate_id"]+".png")

def report_run(run_dir, records, proposals, protocols, cfg, campaign_history=None):
    """Export numerical tables, diagnostic figures and a readable run report.

    Accepts campaign records with shared initial examples as well as the journal's
    physical evaluation records. Report counts state which table they describe.
    """
    run_dir = Path(run_dir)
    folder = run_dir / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(protocols, dict):
        protocol_map = protocols
    else:
        protocol_map = {item["candidate_id"]: item.get("protocol", {}) for item in (protocols or [])}
    physical_frame = records_frame(records)
    enriched = []
    for row in (campaign_history if campaign_history is not None else records):
        row = dict(row)
        if "protocol" not in row and row.get("candidate_id") in protocol_map:
            row["protocol"] = protocol_map[row["candidate_id"]]
        enriched.append(row)
    frame = records_frame(enriched)
    _write_csv(run_dir / "evaluations.csv", physical_frame.to_dict("records"))
    if campaign_history is not None:
        _write_csv(run_dir / "campaign_history.csv", frame.to_dict("records"))
    _write_csv(run_dir / "proposals.csv", proposals)
    figures = [plot_pareto(frame, folder), plot_progress(frame, folder, cfg), plot_status(physical_frame, folder),
               plot_candidate_distributions(proposals, folder), plot_latent(proposals, folder), plot_grammar_usage(enriched, folder)]
    representatives = representative_records(frame)
    representative_images = []
    for row in representatives:
        image_name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"protocol_{row.get('grammar')}_{row.get('method')}_{row.get('seed')}_{row['candidate_id']}.png")
        image = plot_protocol_trace(run_dir, row, cfg, filename=image_name)
        if image:
            figures.append(image)
            representative_images.append((row, image))
    figures.append(plot_truncation_diagnostics(physical_frame, run_dir/"figures"))
    figures.extend(extra_diagnostics(run_dir,frame,cfg))
    from generation_analysis import generate_generation_analysis
    print("Generating per-generation outcome and waveform-complexity figures...", flush=True)
    generation_figures = generate_generation_analysis(run_dir, physical_frame, frame, cfg)
    figures.extend(generation_figures)
    from extended_analysis import run_extended_analysis
    print("Generating seed-blocked statistics and physical diagnostics...",flush=True)
    extended_figures, extended_tables = run_extended_analysis(run_dir, physical_frame, frame, cfg)
    figures.extend(extended_figures)
    for row in representatives:
        image=plot_program_comparison(run_dir,row,cfg)
        if image: figures.append(image)
    _write_csv(run_dir / "representative_protocols.csv", representatives)
    fronts = []
    for key, group in frame[frame.target_reached].groupby(["grammar", "method", "seed"], sort=False):
        for metric in ("gross_mAh", "peak_mAh", "dead_mAh", "exposure_mAh_min"):
            for _, row in group.iloc[pareto_indices(group[["time_min", metric]].to_numpy(float))].iterrows():
                data = row.to_dict()
                data["pareto_metric"] = metric
                fronts.append(data)
    _write_csv(run_dir / "pareto_protocols.csv", fronts)
    summaries = []
    for key, group in frame.groupby(["grammar", "method", "seed"], sort=False):
        success = group[group.target_reached]
        summaries.append({"grammar": key[0], "method": key[1], "seed": key[2], "evaluation_records": len(group),
                          "target_reached": int(group.target_reached.sum()),
                          "minimum_time_min": success.time_min.min() if len(success) else None,
                          "minimum_gross_mAh": success.gross_mAh.min() if len(success) else None,
                          "numerical_failures": int(group.status.astype(str).str.contains("numerical|solver|failure", case=False).sum())})
    selected = proposals.selected_count if isinstance(proposals,DiskProposalLedger) else sum(bool(row.get("selected", False)) for row in proposals)
    actual_mask = physical_frame.get("actual_simulation", pd.Series(True, index=physical_frame.index)).fillna(True).astype(bool)
    initial_mask = physical_frame.get("sourceStage", physical_frame.get("source_stage", pd.Series("", index=physical_frame.index))).astype(str).eq("initial")
    summary = {"campaigns": json_safe(summaries), "evaluation_records": len(physical_frame),
               "actual_simulator_attempts": int(actual_mask.sum()), "cache_hits": int((~actual_mask).sum()),
               "campaign_history_records": len(frame),
               "unique_candidate_ids": int(physical_frame.candidate_id.nunique()), "target_reaching_records": int(physical_frame.target_reached.sum()),
               "shared_initial_simulator_seconds": float(physical_frame.loc[initial_mask & actual_mask, "wall_s"].sum()),
               "additional_simulator_seconds": float(physical_frame.loc[~initial_mask & actual_mask, "wall_s"].sum()),
               "proposal_records": len(proposals), "selected_proposal_records": selected,
               "selection_fraction": selected / len(proposals) if proposals else None,
               "figures": [p.relative_to(run_dir).as_posix() for p in figures],
               "physical_scope": cfg.get("physics", {}), "status_counts": physical_frame.status.value_counts().to_dict(),
               "generation_analysis_figures": [p.relative_to(run_dir).as_posix() for p in generation_figures],
               "generation_analysis_tables": ["generation_metrics.csv", "waveform_complexity.csv", "initial_grammar_complexity.csv", "generation_analysis.json"] + ["generation_metrics_by_seed.csv"],
               "extended_analysis_figures": [p.relative_to(run_dir).as_posix() for p in extended_figures],
               "extended_analysis_tables": extended_tables}
    save_json(run_dir / "summary.json", summary)
    lines = ["# Fixed-grammar mixed-control battery charging: execution report", "",
             f"Run: `{run_dir.name}`. Profile: `{cfg.get('profile', cfg.get('run_profile', 'unspecified'))}`.", "",
             "## Experiment", "",
             "Each campaign uses one fixed segment representation: holds, ramps, Lagrange polynomials, or endpoint-aware Fourier series. "
             "Current and voltage control may alternate, and the entire battery state is carried between segments. "
             "No mandatory constant-voltage stage is appended. The target event terminates the proposed program; the executed genotype is exactly restricted to the elapsed time. Raw voltage-controlled commands are capped pointwise at Vmax; current-control response reaching Vmax triggers an explicit physical event. Time to target is reported only when the configured charge-state proxy reaches its target. "
             "The proxy is calibrated from negative-electrode mean concentration using fresh-cell endpoint states; it is not a universal full-cell SOC measurement.", "",
             "The exact physics options, charge-state definition, solver settings and enabled damage mechanisms are recorded in `config.json` and calibration metadata. "
             "The plating statistics describe this configured model. Numerical failure and early model termination are separate outcome labels, not damage measurements.", "",
             "## Initialization", "",
             f"Strategy: `{cfg['search'].get('initialization','legacy')}`. See [physical initial outcomes](initialization_metrics.csv) and [archetype summary](initialization_summary.csv).",
             "For diverse initialization, the continuous reference trajectories are encoded exactly in ramp, Lagrange and Fourier; hold staircases are independently evaluated and their normalized approximation error is recorded.",
             "", "## Accounting", "",
             f"- Evaluation-ledger records: {len(physical_frame)}; actual simulator attempts: {int(actual_mask.sum())}; cached evaluations: {int((~actual_mask).sum())}.",
             f"- Campaign-history records, including reused initial examples: {len(frame)}.",
             f"- Target-reaching evaluation-ledger records: {int(physical_frame.target_reached.sum())}.",
             f"- Proposed candidates logged: {len(proposals)}; selected proposal rows: {selected}.",
             "- Initial examples may appear in several campaign histories. Diverse initialization assigns independently evaluated hold staircases and linearly encoded continuous anchors. The physical simulator-attempt ledger and campaign histories must be distinguished when reporting budget.",
             "- Failure penalties are algorithmic rewards; the physical damage columns retain their measured values or null when unavailable.", "",
             "## Campaign summary", "",
             "| Grammar | Method | Seed | Records | Target reached | Best time (min) | Lowest gross deposition (mAh) |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        def fmt(value):
            return f"{value:.5g}" if value is not None and np.isfinite(value) else "unresolved"
        lines.append(f"| {row['grammar']} | {row['method']} | {row['seed']} | {row['evaluation_records']} | {row['target_reached']} | {fmt(row['minimum_time_min'])} | {fmt(row['minimum_gross_mAh'])} |")
    lines += ["", "Minimum time and minimum deposition can belong to different protocols. Their trade-off is shown on the Pareto plots.", "",
              "## Diagnostics", ""]
    for file in figures[:6]:
        title = file.stem.replace("_", " ").capitalize()
        lines += [f"### {title}", "", f"![{title}]({file.relative_to(run_dir).as_posix()})", ""]
    lines += ["## Generation-resolved outcomes and waveform complexity", "",
              "Violins show newly selected successful physical evaluations, not cumulative archives. Individual points and mean curves are shown, with a violin only for three or more non-identical finite measurements. Completion rates include every selected attempt. Generation-zero pooled comparisons count each physical anchor once per method; each grammar uses its assigned physical anchor group, with exact re-encoding where shared.",
              "Proposed and executed segment/shape-coefficient counts are compared on the same successful cohorts. Coefficient counts exclude duration and phase parameters. Effective Lagrange degree and active Fourier harmonic pairs are post-hoc shape diagnostics at a 1% tolerance, not evolvable order. Fourier phase span is tracked separately.",
              "", "Numerical tables: [generation metrics](generation_metrics.csv), [physical waveform complexity](waveform_complexity.csv), [initial encodings](initial_grammar_complexity.csv), [definitions](generation_analysis.json).", ""]
    for file in generation_figures:
        title = file.stem.replace("_"," ").capitalize()
        rel=file.relative_to(run_dir).as_posix()
        if file.stem in {"all_time_min_violins","all_gross_mAh_violins","all_segment_complexity","completion_rates","lagrange_coefficient_counts","fourier_coefficient_counts"}:
            lines += [f"### {title}", "", f"![{title}]({rel})", ""]
        else:
            lines += [f"- [{title}]({rel})"]
    lines += ["", "## Seed-blocked statistical and additional physical analysis", "",
              "Seed-level trajectories, seed means/ranges and SDs, paired seed differences, time-budget attainment and archive membership are descriptive. Adaptive candidate rows are not independent replicates. The pooled generation HV averages grammar HVs, while pooled final archive HV uses the union. Conditional successful-cohort statistics exclude failed cases; all attempts enter completion rates.",
              "Additional physical diagnostics measure the sampled response and integrated within-segment threshold excursions, charge/energy, control-mode time, variation and deposition by mode. Diagnostic thresholds are not new constraints. Diagnostic-only best-found fronts are a separate post-hoc subset; the original four fronts remain unchanged.",
              "", "Tables: " + ", ".join(f"[{name}]({name})" for name in extended_tables), ""]
    for file in extended_figures:
        lines += [f"- [{file.stem.replace('_',' ').capitalize()}]({file.relative_to(run_dir).as_posix()})"]
    lines += ["", "## Representative observed protocols", "",
              "Representatives are selected from the pooled observed time–gross-deposition front within each grammar. "
              "Fastest, lowest-deposition and balanced choices are deduplicated. Blue backgrounds indicate current control; green backgrounds indicate voltage control.", ""]
    for row, file in representative_images:
        lines += [f"### {row['grammar']}: {row['representative_role']} ({row['method']})", "", f"![{row['candidate_id']}]({file.relative_to(run_dir).as_posix()})", ""]
    lines += ["## Interpretation limits", "",
              "These are best-found protocols under the recorded model, representation, seed and evaluation budget. "
              "They do not establish a globally optimal charging waveform. LIGHT runs validate execution and output generation; "
              "method comparisons require larger budgets and independent seeds. The DKL selection and fallback counts in generation logs "
              "should be checked before interpreting a DKL-labeled campaign as surrogate-guided.", "",
              "## Replay", "", "Use `config.json`, `protocols.jsonl`, saved trajectories and the source notebook revision to reproduce the calculation. "
              "Every unselected proposal remains available for auditing the allocation decision. The checkpoint directory contains the latest recovery data per campaign; "
              "V4 also preserves immutable bundles after each completed campaign and anchor group, enabling exact campaign-boundary restart from the verified GitHub index; incomplete campaigns restart from their beginning.", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    refresh_manifest(run_dir, evaluation_records=len(physical_frame), actual_simulator_attempts=int(actual_mask.sum()),
                     campaign_history_records=len(frame), proposal_records=len(proposals))
    return summary


def make_results_zip(run_dir, destination=None):
    """Portable bundle; its ZIP is outside the run folder to avoid recursion."""
    run_dir = Path(run_dir)
    destination = Path(destination) if destination else run_dir.parent / f"{run_dir.name}.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file() and not path.is_symlink() and path.resolve() != destination.resolve() and path.suffix not in {".tmp", ".pyc", ".zip"}:
                archive.write(path, arcname=f"{run_dir.name}/{path.relative_to(run_dir).as_posix()}")
    return destination
