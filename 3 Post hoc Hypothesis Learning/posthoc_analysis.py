"""Run post hoc hypothesis learning on an existing evolutionary result archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from posthoc_archive import (ArchiveNotReady, DEFAULT_REPOSITORY, GitHubSnapshot, build_dataset,
                             materialize_github_run, open_local_archive, open_zip_archive,
                             operation_contrasts, select_run, write_json)
from posthoc_features import C_GRAMMAR, COMMAND_KEY_TOLERANCES, extract_features, executed_command_key
from posthoc_models import fit_posthoc

ANALYSIS_VERSION = "1.0.0"


def _markdown_table(frame, columns=None, max_rows=30):
    if frame is None or frame.empty:
        return "_No eligible results._"
    frame = frame.reindex(columns=columns) if columns else frame.copy()
    frame = frame.head(max_rows)
    def value(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.6g}" if np.isfinite(x) else ""
        return str(x).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines += ["| " + " | ".join(value(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def _environment():
    import platform
    packages = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "matplotlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def save_plots(dataset, models, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(outdir) / "figures"
    out.mkdir(exist_ok=True)
    frame, ledger = dataset["frame"], dataset["ledger"]
    tables = models["tables"]
    paths = []
    colors = {"hold": "#4477AA", "ramp": "#EE7733", "lagrange": "#228833",
              "fourier": "#AA3377", "shared": "#777777"}
    def save(fig, name):
        path = out / name
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if not ledger.empty:
        counts = ledger["status"].fillna("unknown").value_counts()
        axes[0].barh(counts.index, counts.values, color="#4477AA")
    axes[0].set(xlabel="Evaluation records (including cache aliases)", title="Source outcomes")
    if not frame.empty:
        for name, block in frame.groupby("grammar"):
            axes[1].scatter(block.time_min, block.gross_mAh, s=17, alpha=.65,
                            color=colors.get(name, "#777777"), label=name)
        axes[1].legend(fontsize=8)
    axes[1].set(xlabel="Time to target (min)", ylabel="Integrated local net deposition (mAh)",
                title="Independent target-reaching commands")
    fig.tight_layout()
    save(fig, "archive_coverage.png")
    metrics = tables["metrics"]
    primary = metrics[(metrics.target == "gross_mAh") & (metrics.cohort == "all_target_reached")]
    if not primary.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(primary.method, primary.MAE, color="#4477AA")
        ax.set(xlabel="Held-out MAE (mAh)", title="Outer-fold errors; compare sample counts in metrics.csv")
        ax.invert_yaxis()
        save(fig, "primary_heldout_errors.png")
    predictions = tables["heldout_predictions"]
    primary = predictions[(predictions.target == "gross_mAh") & (predictions.cohort == "all_target_reached")]
    if not primary.empty:
        wanted = [x for x in ("duration", "exposure_ridge", "A_declared", "B_algebraic", "C_temporal")
                  if x in set(primary.method)]
        if wanted:
            fig, axes = plt.subplots(1, len(wanted), figsize=(4*len(wanted), 4), squeeze=False)
            for ax, method in zip(axes.flat, wanted):
                block = primary[primary.method == method]
                for grammar, part in block.groupby("grammar"):
                    ax.scatter(part.actual, part.predicted, s=12, alpha=.6, color=colors.get(grammar, "#777777"))
                lo = min(block.actual.min(), block.predicted.min())
                hi = max(block.actual.max(), block.predicted.max())
                ax.plot([lo, hi], [lo, hi], "--", color="#555555", linewidth=1)
                ax.set(title=method, xlabel="Observed (mAh)", ylabel="Held-out prediction (mAh)")
            fig.tight_layout()
            save(fig, "primary_predictions.png")
    comparison = tables["paired_comparisons"]
    temporal = comparison[(comparison.method == "C_temporal") &
                          (comparison.baseline == "exposure_ridge") &
                          (comparison.cohort == "all_target_reached")]
    if not temporal.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(temporal.target, 100*temporal.relative_improvement,
                color=["#228833" if v > 0 else "#CC6677" for v in temporal.relative_improvement])
        ax.axvline(0, color="black", linewidth=.8)
        ax.set(xlabel="MAE improvement over exposure baseline (%)",
               title="Incremental prediction from temporal candidates")
        save(fig, "temporal_increment.png")
    return paths


def hypothesis_cards(models):
    fits = models["tables"]["fitted_models"]
    coeff = models["tables"]["coefficients"]
    rows = []
    for row in fits[fits.method.isin(["A_declared", "B_algebraic", "C_temporal", "command_equation"])].itertuples():
        part = coeff[(coeff.cohort == row.cohort) & (coeff.target == row.target) &
                     (coeff.fold == row.fold) & (coeff.method == row.method) &
                     (coeff.feature == row.primary_term)]
        slope = float(part.coefficient.iloc[0]) if len(part) else None
        rows.append({
            "cohort": row.cohort, "target": row.target, "method": row.method, "fold": row.fold,
            "family": row.family, "selected_term": row.primary_term, "equation": row.formula,
            "selected_term_coefficient": slope,
            "direction": "baseline_only" if slope is None else ("positive" if slope > 0 else "negative" if slope < 0 else "zero"),
            "training_protocols": row.n_train, "heldout_protocols": row.n_test,
            "scope": "conditional association within the archived simulator setting; selection used inner groups",
        })
    return pd.DataFrame(rows, columns=["cohort", "target", "method", "fold", "family", "selected_term",
                                      "equation", "selected_term_coefficient", "direction", "training_protocols",
                                      "heldout_protocols", "scope"])


def write_report(dataset, models, cards, operations, outdir, archive):
    source, tables = dataset["source"], models["tables"]
    metrics = tables["metrics"]
    primary = metrics[(metrics.target == "gross_mAh") & (metrics.cohort == "all_target_reached")]
    temporal = tables["paired_comparisons"]
    temporal = temporal[(temporal.method == "C_temporal") & (temporal.baseline == "exposure_ridge") &
                        (temporal.cohort == "all_target_reached")]
    if source.get("kind") == "github":
        from urllib.parse import quote
        source_text = (f"https://github.com/{source['repository']}/tree/{source['commit']}/"
                       + quote(source["run_path"], safe="/"))
    else:
        source_text = source.get("path", str(archive.root))
    synthetic = "synthetic" in json.dumps(archive.config).lower() or "synthetic" in source["run_id"].lower()
    lines = [
        "# Post hoc hypotheses from the evolutionary archive", "",
        "**SYNTHETIC INTEGRATION TEST — no PyBaMM or battery findings.**" if synthetic else
        "This report analyzes measurements already produced by the evolutionary notebook. It runs no simulations.",
        "", f"- Source: {source_text}", f"- Run: {source['run_id']}; producer status: {source['status']}.",
        f"- Analysis status: {models['status']}.",
        f"- Evaluation ledger rows: **{source['ledger_rows']}**; actual physical calls: **{source['actual_simulator_calls']}**.",
        f"- Target-reaching rows with valid features before deduplication: **{source['usable_before_dedup']}**.",
        f"- Independent executed-command representatives: **{source['independent_command_rows']}**.",
        f"- Excluded ledger rows: **{source['excluded_rows']}**; cache alias records: **{source['cache_hits']}**.",
        "", "## Primary endpoint: integrated local net deposition", "",
        _markdown_table(primary, ["method", "n", "n_folds", "MAE", "RMSE", "negative_prediction_fraction"]),
        "",
        "MAE and RMSE above are in mAh. Each candidate formula is chosen inside the training data's grouped "
        "validation folds. The outer groups are withheld from selection. A uses declared functional families; "
        "B searches a finite algebraic dictionary; C adds a temporal candidate to an ordinary exposure baseline. "
        "No Bayesian probability that a physical hypothesis is true is assigned.",
        "Methods can have different prediction counts when some inner folds are unsupported. "
        "Use paired_comparisons.csv for comparisons restricted to common held-out observations.",
        "", "## Does temporal information add predictive value?", "",
        _markdown_table(temporal, ["target", "n_common", "n_folds", "method_MAE", "baseline_MAE",
                                    "MAE_improvement", "relative_improvement", "folds_improved"]),
        "",
        "Positive improvement favors C on the same held-out cases. This is an incremental predictive comparison, "
        "not an isolated causal test of temporal ordering. Near-equivalent features are listed in "
        "feature_redundancy.csv; the temporal null permits the exposure baseline to remain selected.",
        "", "## Extracted equations", "",
        _markdown_table(cards[(cards.target == "gross_mAh") & (cards.cohort == "all_target_reached")]
                        if not cards.empty else cards,
                        ["method", "fold", "family", "selected_term", "direction", "equation"], max_rows=16),
        "",
        "All endpoints/folds are in hypothesis_cards.csv; exact coefficients and training imputations are in "
        "coefficients.csv and frozen_models.json. Positive/negative directions are conditional fitted slopes. "
        "Selection frequencies across overlapping folds are descriptive and are not confidence probabilities.",
        "", "## Cohorts, exclusions and generalization", "", _markdown_table(tables["endpoint_support"]), "",
        "The primary cohort contains all target-reaching protocols. Diagnostic current/voltage flags are not "
        "automatically treated as failures. A second, explicitly labelled diagnostic-window cohort is reported "
        "when supported. Incomplete trajectories retain their source status and are excluded from equal-service "
        "damage regressions. Training uses the physical ledger, not repeated logical campaign-history rows.",
        "",
        "Whole run/seed groups are held out when at least three independent seed labels are available; otherwise "
        "the four waveform grammars provide grouped evaluation. Shared initial controls are training-only in "
        "grammar splits. Exact physical-command aliases and conservative sampled executed-command equivalents "
        "are collapsed. Quantization is conservative and cannot identify all near-equivalent commands. "
        "Grammar holdout tests representation transfer inside the optimizer's sampled population; it is not an "
        "independent uniformly sampled test of all possible charging programs.",
        "", "## Charging time and operation responses", "",
        "Time-to-target models use only planned-command features. Realized duration, current/voltage integrals, "
        "damage channels and reward are excluded from these predictors. Planned tails after the target can still "
        "appear in command descriptors; they are not asserted to have been physically executed.",
        "",
        f"operation_contrasts.csv contains **{len(operations)}** parent-child links. These are local observed "
        "differences. Crossover and multi-edit children do not isolate the effect of a single operation. "
        "The optimizer selects which children are evaluated, so this table is not a population causal estimate.",
        "", "## Physical and numerical scope", "",
        "The producer uses isothermal DFN/OKane2022 with partially reversible plating. The four damage targets "
        "are deposition, peak plated inventory, dead-lithium increase and inventory-time exposure. SEI-growth, "
        "cracking, active-material-loss and thermal-control hypotheses are not inferred from this archive. "
        "Damage channels are not used as predictors that could directly reconstruct their own endpoints.",
        "",
        "Feature quadrature uses positive-width intervals inside native segments and preserves one-sided "
        "boundary values. Exponential memory is integrated exactly for the midpoint piecewise-constant signal, "
        "while lag values use declared midpoint approximations. This analysis does not establish solver or "
        "output-resolution convergence, cross-cell transfer, or cycle-life validity.",
        "", "## Reproducibility files", "",
        "source_snapshot.json, analysis_configuration.json, analysis_environment.json, feature_catalog.csv, "
        "feature_grammar.json, cohort_exclusions.csv, duplicate_map.csv, split_membership.csv, fold_coverage.csv, "
        "method_status.csv, heldout_predictions.csv, metrics.csv, and paired_comparisons.csv preserve the data "
        "and evaluation decisions.", "",
    ]
    path = Path(outdir) / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def run_analysis(*, source="github", repository=DEFAULT_REPOSITORY, ref="main", run_id=None,
                 local_path=None, cache_dir=".posthoc_cache", output_root="posthoc_results",
                 allow_partial=False, cohort="target_reached", model_config=None, make_figures=True):
    """Analyze one immutable archive snapshot; return awaiting_data without a traceback."""
    inventory = pd.DataFrame()
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        if source == "github":
            snapshot = GitHubSnapshot(repository, ref)
            inventory = snapshot.discover()
            selected = select_run(inventory, run_id, allow_partial)
            print(f"Reading {selected['path']} at commit {snapshot.commit[:12]}", flush=True)
            archive = materialize_github_run(snapshot, selected, cache_dir, allow_partial)
        elif source == "local":
            if not local_path:
                raise ValueError("Set LOCAL_PATH to one saved run directory.")
            archive = open_local_archive(local_path, allow_partial)
        elif source == "zip":
            if not local_path:
                raise ValueError("Set LOCAL_PATH to the producer's result ZIP.")
            archive = open_zip_archive(local_path, cache_dir, allow_partial)
        else:
            raise ValueError("source must be github, local or zip")
    except ArchiveNotReady as exc:
        folder = output / ("awaiting_data_" + uuid.uuid4().hex[:8])
        folder.mkdir()
        inventory.to_csv(folder / "available_runs.csv", index=False)
        status = {"status": "awaiting_data", "message": str(exc), "source": source, "repository": repository,
                  "requested_ref": ref, "requested_run_id": run_id,
                  "source_commit": snapshot.commit if source == "github" else None}
        write_json(folder / "source_status.json", status)
        (folder / "report.md").write_text("# Awaiting evolutionary results\n\n" + str(exc) +
            "\n\nNo hypotheses were fitted and no PyBaMM simulations were started. "
            "Rerun this notebook after the source notebook's final upload, or select its completed local folder/ZIP.\n")
        print(str(exc), flush=True)
        return {**status, "outdir": str(folder), "inventory": inventory, "archive": None,
                "dataset": None, "models": None, "cards": pd.DataFrame()}
    if output == archive.root or archive.root in output.parents:
        raise ValueError("Analysis outputs must be outside the source run directory.")
    folder = output / (archive.source["run_id"] + "_posthoc_" + uuid.uuid4().hex[:8])
    folder.mkdir()
    inventory.to_csv(folder / "available_runs.csv", index=False)
    dataset = build_dataset(archive, extract_features, executed_command_key, cohort)
    dataset["frame"].to_csv(folder / "analysis_dataset.csv", index=False)
    dataset["exclusions"].to_csv(folder / "cohort_exclusions.csv", index=False)
    dataset["aliases"].to_csv(folder / "duplicate_map.csv", index=False)
    write_json(folder / "source_snapshot.json", dataset["source"])
    write_json(folder / "feature_grammar.json", {"temporal_search": C_GRAMMAR,
                                                "command_equivalence_tolerances": COMMAND_KEY_TOLERANCES})
    write_json(folder / "trace_channels.json", dataset["trace_channels"])
    write_json(folder / "analysis_environment.json", _environment())
    settings = {"analysis_version": ANALYSIS_VERSION, "source": source, "repository": repository,
                "requested_ref": ref, "requested_run_id": run_id, "allow_partial": allow_partial,
                "cohort": cohort, "model_config": model_config or {}}
    write_json(folder / "analysis_configuration.json", settings)
    source_hashes = {}
    for name in ("posthoc_archive.py", "posthoc_features.py", "posthoc_models.py", "posthoc_analysis.py"):
        path = Path(__file__).parent / name
        if path.exists():
            (folder / "analysis_source").mkdir(exist_ok=True)
            shutil.copyfile(path, folder / "analysis_source" / name)
            source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(folder / "analysis_source_hashes.json", source_hashes)
    print(f"Loaded {dataset['source']['ledger_rows']} evaluation records; "
          f"{len(dataset['frame'])} independent common-target commands; "
          f"{dataset['source']['excluded_rows']} exclusions.", flush=True)
    models = fit_posthoc(dataset["frame"], dataset["catalog"], folder, model_config)
    cards = hypothesis_cards(models)
    cards.to_csv(folder / "hypothesis_cards.csv", index=False)
    operations = operation_contrasts(archive)
    operations.to_csv(folder / "operation_contrasts.csv", index=False)
    figures = save_plots(dataset, models, folder) if make_figures else []
    report = write_report(dataset, models, cards, operations, folder, archive)
    write_json(folder / "analysis_status.json", {"status": models["status"], "source_run": archive.source["run_id"],
                                                "independent_commands": len(dataset["frame"]),
                                                "heldout_prediction_records": models["summary"]["heldout_prediction_records"]})
    bundle = shutil.make_archive(str(folder), "zip", root_dir=folder)
    print(f"Analysis {models['status']}; results: {folder}; ZIP: {bundle}", flush=True)
    return {"status": models["status"], "outdir": str(folder), "inventory": inventory, "archive": archive,
            "dataset": dataset, "models": models, "cards": cards, "operations": operations,
            "figures": figures, "report": report, "zip": bundle}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("github", "local", "zip"), default="github")
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--ref", default="main")
    parser.add_argument("--run-id")
    parser.add_argument("--local-path")
    parser.add_argument("--output-root", default="posthoc_results")
    parser.add_argument("--cache-dir", default=".posthoc_cache")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = vars(parser.parse_args())
    args["make_figures"] = not args.pop("no_figures")
    result = run_analysis(**args)
    print(json.dumps({"status": result["status"], "outdir": result["outdir"]}, indent=2))


if __name__ == "__main__":
    main()
