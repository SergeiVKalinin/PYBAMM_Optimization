"""Grouped, retrospective model comparison for saved evolutionary archives.

This module performs no simulations. A/B/C are finite, declared searches:
A chooses a registered family/parameter member; B chooses a scalar expression;
C adds one temporal expression to the same instantaneous-exposure baseline.
All choices use inner grouped validation. No reported weight is a probability
that a physical mechanism is true. Predictors are fitted in physical target
units with an unpenalized intercept and a fixed ridge penalty on standardized
slopes. Negative endpoint predictions are retained and flagged, not clipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_VERSION = "1.0.0"
DAMAGE_TARGETS = ("gross_mAh", "peak_mAh", "dead_mAh", "exposure_mAh_min")
TARGET_UNITS = {"gross_mAh": "mAh", "peak_mAh": "mAh", "dead_mAh": "mAh",
                "exposure_mAh_min": "mAh min", "time_min": "min"}
DEFAULTS = {
    "targets": list(DAMAGE_TARGETS) + ["time_min"],
    "cohorts": ["all_target_reached", "within_diagnostic_window"],
    "ridge_alpha": 1.0,
    "min_train": 12, "min_test": 4,
    "min_inner_train": 8, "min_inner_test": 3, "min_inner_folds": 2,
    "constant_rtol": 1e-12, "span_rtol": 1e-8,
    "redundancy_threshold": 0.995, "max_redundancy_pairs": 2000,
}

_COLUMNS = {
    "endpoint_support": ["cohort", "target", "n_rows", "n_groups", "minimum", "maximum", "status"],
    "fold_coverage": ["cohort", "target", "fold", "split_type", "n_train", "n_test", "inner_folds", "status"],
    "split_membership": ["cohort", "target", "fold", "split_type", "sample_id", "group_id", "role"],
    "method_status": ["cohort", "target", "fold", "method", "status", "reason"],
    "fitted_models": ["cohort", "target", "fold", "method", "primary_term", "family", "formula", "n_train", "n_test", "inner_folds", "n_candidates", "n_supported", "inner_mae", "ridge_alpha"],
    "coefficients": ["cohort", "target", "fold", "method", "feature", "coefficient", "units", "training_imputation"],
    "candidate_scores": ["cohort", "target", "fold", "method", "feature", "family", "inner_mae", "inner_mae_std", "inner_folds", "supported", "selected"],
    "family_selection": ["cohort", "target", "fold", "family", "best_feature", "inner_mae", "n_supported", "selected_family"],
    "heldout_predictions": ["cohort", "target", "fold", "split_type", "method", "sample_id", "group_id", "grammar", "run_id", "seed", "actual", "predicted", "absolute_error", "squared_error", "negative_prediction"],
    "metrics_by_fold": ["cohort", "target", "fold", "method", "n", "MAE", "RMSE", "R2", "negative_prediction_fraction"],
    "metrics": ["cohort", "target", "method", "n", "n_folds", "MAE", "RMSE", "mean_fold_MAE", "sd_fold_MAE", "negative_prediction_fraction"],
    "paired_comparisons": ["cohort", "target", "method", "baseline", "n_common", "n_folds", "method_MAE", "baseline_MAE", "MAE_improvement", "relative_improvement", "sd_fold_improvement", "folds_improved"],
    "selection_stability": ["cohort", "target", "method", "family", "primary_term", "selected_folds", "evaluated_folds", "selection_fraction"],
    "feature_support": ["name", "group", "family", "n_finite", "std", "constant"],
    "feature_redundancy": ["feature_1", "feature_2", "pearson_r", "abs_r", "scope"],
}


def _true(values):
    return pd.Series(values).map(lambda x: x is True or isinstance(x, (np.bool_, bool)) and bool(x)
                                 or isinstance(x, (int, float, np.number)) and x == 1
                                 or isinstance(x, str) and x.lower().strip() in ("true", "1", "yes")).to_numpy(bool)


def _campaign_labels(data):
    """Shared seed=-1 observations have no independent campaign test label."""
    seed = pd.to_numeric(data.get("seed", pd.Series(-1, index=data.index)), errors="coerce")
    run = data.get("run_id", pd.Series("run", index=data.index)).fillna("run").astype(str)
    labels = np.full(len(data), "", dtype=object)
    good = np.isfinite(seed) & (seed >= 0)
    labels[good] = (run[good] + ":seed=" + seed[good].astype(int).astype(str)).to_numpy()
    return labels


def _grammar_labels(data):
    label = data.get("grammar", pd.Series("shared", index=data.index)).fillna("shared").astype(str).to_numpy()
    return np.where(np.isin(label, ["hold", "ramp", "lagrange", "fourier"]), label, "")


def _purged_split(data, indices, labels, held):
    test = indices[labels[indices] == held]
    train = indices[labels[indices] != held]
    group = data["group_id"].astype(str).to_numpy()
    train = train[~np.isin(group[train], np.unique(group[test]))]
    return train, test


def grouped_folds(data, indices=None, *, inner=False, config=None):
    """Leave campaigns (preferred) or grammars out; never randomly split rows.

    Campaign holdout needs three labels for outer and two for inner validation.
    Shared rows are training-only. Exact/near-equivalent command groups are
    purged from training whenever they occur in the held-out partition.
    """
    cfg = {**DEFAULTS, **(config or {})}
    indices = np.arange(len(data)) if indices is None else np.asarray(indices, int)
    campaigns = _campaign_labels(data)
    campaign_names = sorted(set(campaigns[indices]) - {""})
    if len(campaign_names) >= (2 if inner else 3):
        labels, names, kind = campaigns, campaign_names, "campaign"
    else:
        labels = _grammar_labels(data)
        names, kind = sorted(set(labels[indices]) - {""}), "grammar"
    if len(names) < 2:
        return []
    result = []
    for name in names:
        train, test = _purged_split(data, indices, labels, name)
        result.append({"name": f"{kind}:{name}", "kind": kind, "train": train, "test": test})
    return result


def _matrix(data, columns):
    if not columns:
        return np.empty((len(data), 0), float)
    return data[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def _standardize(matrix, train, rtol=1e-12):
    """Training-only median imputation, mean centering and standardization."""
    matrix = np.asarray(matrix, float)
    if not matrix.shape[1]:
        return matrix.copy(), np.empty(0), np.empty(0), np.empty(0), np.empty(0, bool)
    clean = np.where(np.isfinite(matrix), matrix, np.nan)
    median = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                       for col in clean[train].T])
    filled = np.where(np.isfinite(clean), clean, median)
    center = filled[train].mean(axis=0)
    scale = filled[train].std(axis=0)
    magnitude = np.max(np.abs(filled[train]), axis=0)
    usable = (np.isfinite(clean[train]).any(axis=0) &
              (scale > rtol * np.maximum(magnitude, 1e-30)))
    scale = np.where(usable, scale, 1.)
    z = (filled - center) / scale
    z[:, ~usable] = 0.
    return z, center, scale, median, usable


def _fit_grid(data, y, train, base_columns, extra_columns, cfg):
    """Vectorized ridge fits: shared base plus at most one additional term.

    Column 0 of predictions is always the base-only null. An extra term already
    in the unpenalized linear span of the training base is ineligible; otherwise
    duplicated doses could appear to help only by reducing effective shrinkage.
    """
    x, xm, xs, xi, _ = _standardize(_matrix(data, base_columns), train, cfg["constant_rtol"])
    z, zm, zs, zi, eligible = _standardize(_matrix(data, extra_columns), train, cfg["constant_rtol"])
    n, p, k = len(data), x.shape[1], z.shape[1]
    ym = float(np.mean(y[train])); yc = y[train] - ym
    alpha = float(cfg["ridge_alpha"])
    if alpha <= 0:
        raise ValueError("ridge_alpha must be positive")
    if p:
        precision = x[train].T @ x[train] + alpha * np.eye(p)
        w0 = np.linalg.solve(precision, x[train].T @ yc)
        cross = x[train].T @ z[train]
        adjusted = np.linalg.solve(precision, cross)
        if k:
            span = np.linalg.lstsq(x[train], z[train], rcond=1e-10)[0]
            residual = z[train] - x[train] @ span
            eligible &= np.linalg.norm(residual, axis=0) > cfg["span_rtol"] * np.maximum(np.linalg.norm(z[train], axis=0), 1.)
    else:
        w0, cross, adjusted = np.empty(0), np.empty((0, k)), np.empty((0, k))
    base_pred = ym + x @ w0
    denom = np.sum(z[train] ** 2, axis=0) + alpha - np.sum(cross * adjusted, axis=0)
    gamma = (z[train].T @ yc - cross.T @ w0) / np.maximum(denom, np.finfo(float).eps)
    pred = np.column_stack([base_pred, base_pred[:, None] + (z - x @ adjusted) * gamma])
    wb = np.column_stack([w0, w0[:, None] - adjusted * gamma])
    base_physical = wb / xs[:, None] if p else np.empty((0, k + 1))
    extra_physical = np.r_[0., gamma / zs]
    intercept = ym - xm @ base_physical
    if k:
        intercept[1:] -= zm * extra_physical[1:]
    return {"pred": pred, "eligible": np.r_[True, eligible],
            "intercept": intercept, "base_coef": base_physical,
            "extra_coef": extra_physical, "base_impute": xi, "extra_impute": zi}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.ndarray, pd.Index)):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _feature_diagnostics(data, catalog, cfg, tables):
    entries = [item for item in catalog if item["name"] in data]
    valid, vectors = [], []
    for item in entries:
        v = pd.to_numeric(data[item["name"]], errors="coerce").to_numpy(float)
        ok = np.isfinite(v)
        std = float(np.std(v[ok])) if ok.any() else np.nan
        scale = float(np.max(np.abs(v[ok]))) if ok.any() else 0.
        constant = not ok.any() or std <= cfg["constant_rtol"] * max(scale, 1e-30)
        tables["feature_support"].append({"name": item["name"], "group": item.get("group", ""),
            "family": item.get("family", ""), "n_finite": int(ok.sum()), "std": std, "constant": constant})
        if ok.all() and not constant and len(v) >= 3:
            valid.append(item["name"]); vectors.append((v - v.mean()) / std)
    if len(vectors) < 2:
        return
    z = np.stack(vectors, axis=1)
    corr = np.clip(z.T @ z / len(data), -1, 1)
    pairs = [(i, j, float(corr[i, j])) for i in range(len(valid)) for j in range(i + 1, len(valid))
             if abs(corr[i, j]) >= cfg["redundancy_threshold"]]
    pairs.sort(key=lambda q: -abs(q[2]))
    for i, j, r in pairs[:cfg["max_redundancy_pairs"]]:
        tables["feature_redundancy"].append({"feature_1": valid[i], "feature_2": valid[j],
            "pearson_r": r, "abs_r": abs(r), "scope": "descriptive complete-cohort correlation; not used for selection"})


def _formula(intercept, coef, catalog_map):
    terms = [f"{intercept:.8g}"]
    for name, value in coef.items():
        if abs(value) > 0:
            expression = catalog_map.get(name, {}).get("expression", name)
            terms.append(f"({value:.8g}) * [{expression}]")
    return " + ".join(terms)


def _summarize(tables):
    pred = pd.DataFrame(tables["heldout_predictions"], columns=_COLUMNS["heldout_predictions"])
    if pred.empty:
        return
    for key, group in pred.groupby(["cohort", "target", "fold", "method"], sort=False):
        actual, estimate = group.actual.to_numpy(), group.predicted.to_numpy()
        total = np.sum((actual - actual.mean()) ** 2)
        tables["metrics_by_fold"].append(dict(zip(["cohort", "target", "fold", "method"], key),
            n=len(group), MAE=group.absolute_error.mean(), RMSE=np.sqrt(group.squared_error.mean()),
            R2=1 - np.sum((actual - estimate) ** 2) / total if total > 0 else np.nan,
            negative_prediction_fraction=group.negative_prediction.mean()))
    byfold = pd.DataFrame(tables["metrics_by_fold"])
    for key, group in pred.groupby(["cohort", "target", "method"], sort=False):
        scores = byfold[(byfold.cohort == key[0]) & (byfold.target == key[1]) & (byfold.method == key[2])]
        tables["metrics"].append(dict(zip(["cohort", "target", "method"], key),
            n=len(group), n_folds=len(scores), MAE=group.absolute_error.mean(),
            RMSE=np.sqrt(group.squared_error.mean()), mean_fold_MAE=scores.MAE.mean(),
            sd_fold_MAE=scores.MAE.std(ddof=1), negative_prediction_fraction=group.negative_prediction.mean()))
    for (cohort, target), block in pred.groupby(["cohort", "target"], sort=False):
        methods = list(block.method.unique())
        for method in methods:
            for baseline in (["mean"] if target == "time_min" else ["duration", "exposure_ridge", "descriptor_ridge"]):
                if method == baseline or baseline not in methods:
                    continue
                cols = ["sample_id", "group_id", "fold", "absolute_error"]
                joined = block[block.method == method][cols].merge(block[block.method == baseline][cols],
                    on=["sample_id", "group_id", "fold"], suffixes=("_model", "_base"), validate="one_to_one")
                if joined.empty:
                    continue
                difference = joined.absolute_error_base - joined.absolute_error_model
                per_fold = joined.assign(improvement=difference).groupby("fold").improvement.mean()
                bmae = joined.absolute_error_base.mean()
                tables["paired_comparisons"].append(dict(cohort=cohort, target=target, method=method,
                    baseline=baseline, n_common=len(joined), n_folds=len(per_fold),
                    method_MAE=joined.absolute_error_model.mean(), baseline_MAE=bmae,
                    MAE_improvement=difference.mean(), relative_improvement=difference.mean() / bmae if bmae > 0 else np.nan,
                    sd_fold_improvement=per_fold.std(ddof=1), folds_improved=int((per_fold > 0).sum())))
    fits = pd.DataFrame(tables["fitted_models"])
    selectors = fits[fits.method.isin(["A_declared", "B_algebraic", "C_temporal", "command_equation"])]
    if not selectors.empty:
        for key, group in selectors.groupby(["cohort", "target", "method", "family", "primary_term"], dropna=False):
            total = len(selectors[(selectors.cohort == key[0]) & (selectors.target == key[1]) & (selectors.method == key[2])])
            tables["selection_stability"].append(dict(zip(["cohort", "target", "method", "family", "primary_term"], key),
                selected_folds=len(group), evaluated_folds=total, selection_fraction=len(group) / total))


def fit_posthoc(frame, catalog, outdir, config=None):
    """Fit/export grouped retrospective comparisons; return status and tables.

    ``frame`` contains one independent executed-command observation per row.
    ``catalog`` declares predictor columns and their groups; time models use
    only group='command'. Missing predictor values are imputed from training
    medians. An insufficient archive produces readable CSV/JSON status outputs.
    No unseen simulator calls, outcome-driven experiment choice, final-test
    model selection, or random-row validation occurs here.
    """
    cfg = {**DEFAULTS, **(config or {})}
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    data = frame.copy().reset_index(drop=True)
    tables = {key: [] for key in _COLUMNS}
    frozen = []
    catalog = list({item["name"]: dict(item) for item in catalog}.values())
    cmap = {item["name"]: item for item in catalog}
    groups = {g: [x["name"] for x in catalog if x.get("group") == g and x["name"] in data]
              for g in ("baseline", "descriptor", "A", "B", "C", "command")}
    duration = ["base__duration_min"] if "base__duration_min" in data else []
    flagged = [x["name"] for x in catalog if x.get("exposure_baseline") and x["name"] in groups["descriptor"]]
    exposure = cfg.get("exposure_columns", flagged or groups["descriptor"])
    if any(col not in groups["descriptor"] for col in exposure):
        raise ValueError("Exposure baseline columns must belong to catalog group='descriptor'")
    if any(not name.startswith("cmd__") for name in groups["command"]):
        raise ValueError("Command-only time predictors must have a cmd__ prefix")
    cfg["resolved_exposure_columns"] = exposure
    cfg["resolved_command_columns"] = groups["command"]
    if len(data):
        for name in ("sample_id", "group_id", "grammar"):
            if name not in data:
                raise ValueError(f"Missing metadata column: {name}")
        if data.sample_id.astype(str).duplicated().any():
            raise ValueError("sample_id must be unique; do not fit repeated logical campaign rows")
        data["group_id"] = data.group_id.astype(str)
    reached = _true(data.get("target_reached", pd.Series(False, index=data.index)))
    window = _true(data.get("within_diagnostic_window", pd.Series(False, index=data.index)))
    _feature_diagnostics(data.loc[reached].reset_index(drop=True), catalog, cfg, tables)

    for cohort in cfg["cohorts"]:
        if cohort not in ("all_target_reached", "within_diagnostic_window"):
            raise ValueError(f"Unknown cohort: {cohort}")
        cohort_mask = reached & (window if cohort == "within_diagnostic_window" else True)
        for target in cfg["targets"]:
            yall = pd.to_numeric(data.get(target, pd.Series(np.nan, index=data.index)), errors="coerce").to_numpy(float)
            eligible_rows = cohort_mask & np.isfinite(yall)
            subset = data.loc[eligible_rows].reset_index(drop=True)
            y = yall[eligible_rows]
            lo, hi = (float(y.min()), float(y.max())) if len(y) else (np.nan, np.nan)
            status = "supported"
            if len(y) < cfg["min_train"] + cfg["min_test"]:
                status = "insufficient_complete_endpoints"
            elif hi - lo <= cfg["constant_rtol"] * max(abs(lo), abs(hi), 1e-30):
                status = "constant_endpoint"
            tables["endpoint_support"].append(dict(cohort=cohort, target=target, n_rows=len(y),
                n_groups=subset.group_id.nunique() if len(subset) else 0, minimum=lo, maximum=hi, status=status))
            if status != "supported":
                continue
            outer = grouped_folds(subset, config=cfg)
            if not outer:
                tables["fold_coverage"].append(dict(cohort=cohort, target=target, fold="none", split_type="none",
                    n_train=0, n_test=0, inner_folds=0, status="no_independent_campaign_or_grammar_split"))
                continue
            if target == "time_min":
                methods = [("mean", [], [], False), ("command_ridge", groups["command"], [], False),
                           ("command_equation", [], groups["command"], True)]
            else:
                methods = [("mean", [], [], False), ("duration", duration, [], False),
                    ("exposure_ridge", duration + exposure, [], False),
                    ("descriptor_ridge", duration + groups["descriptor"], [], False),
                    ("A_declared", duration, groups["A"], True),
                    ("B_algebraic", duration, groups["B"], True),
                    ("C_temporal", duration + exposure, groups["C"], True)]
            for fold in outer:
                train, test = fold["train"], fold["test"]
                inner = [f for f in grouped_folds(subset, train, inner=True, config=cfg)
                         if len(f["train"]) >= cfg["min_inner_train"] and len(f["test"]) >= cfg["min_inner_test"]]
                ready = len(train) >= cfg["min_train"] and len(test) >= cfg["min_test"]
                context = dict(cohort=cohort, target=target, fold=fold["name"])
                tables["fold_coverage"].append(dict(**context, split_type=fold["kind"], n_train=len(train),
                    n_test=len(test), inner_folds=len(inner), status="ready" if ready else "insufficient_independent_commands"))
                if not ready:
                    continue
                for role, indices in (("train", train), ("test", test)):
                    for j in indices:
                        tables["split_membership"].append(dict(**context, split_type=fold["kind"],
                            sample_id=str(subset.iloc[j].sample_id), group_id=str(subset.iloc[j].group_id), role=role))
                for method, base, extras, select in methods:
                    base = list(dict.fromkeys(base))
                    missing = ((method != "mean" and method != "command_equation" and not base) or
                               (select and not extras) or (target != "time_min" and method != "mean" and not duration))
                    if missing or (select and len(inner) < cfg["min_inner_folds"]):
                        tables["method_status"].append(dict(**context, method=method, status="skipped",
                            reason="missing_predictor_group" if missing else "insufficient_inner_group_folds"))
                        continue
                    fitted = _fit_grid(subset, y, train, base, extras, cfg)
                    choice, mean_loss = 0, np.full(1 + len(extras), np.nan)
                    all_supported = fitted["eligible"].copy()
                    sd_loss = np.full_like(mean_loss, np.nan)
                    names = [None] + extras
                    if select:
                        losses = []
                        for f in inner:
                            fit = _fit_grid(subset, y, f["train"], base, extras, cfg)
                            all_supported &= fit["eligible"]
                            losses.append(np.mean(np.abs(fit["pred"][f["test"]] - y[f["test"], None]), axis=0))
                        losses = np.asarray(losses)
                        mean_loss, sd_loss = losses.mean(axis=0), losses.std(axis=0, ddof=1)
                        scores = np.where(all_supported, mean_loss, np.inf)
                        # Null precedes candidates in exact ties. Candidate ordering is
                        # the predeclared catalog order, not a function of test outcomes.
                        choice = int(np.argmin(scores))
                        for j, name in enumerate(names):
                            tables["candidate_scores"].append(dict(**context, method=method,
                                feature=name or "base_only", family=cmap.get(name, {}).get("family", "baseline"),
                                inner_mae=mean_loss[j], inner_mae_std=sd_loss[j], inner_folds=len(inner),
                                supported=bool(all_supported[j]), selected=j == choice))
                        if method == "A_declared":
                            family_names = sorted({cmap.get(name, {}).get("family", "baseline") for name in names})
                            for family in family_names:
                                ix = [j for j, name in enumerate(names) if cmap.get(name, {}).get("family", "baseline") == family and all_supported[j]]
                                best = min(ix, key=lambda j: mean_loss[j]) if ix else None
                                tables["family_selection"].append(dict(**context, family=family,
                                    best_feature=names[best] or "base_only" if best is not None else "",
                                    inner_mae=mean_loss[best] if best is not None else np.nan,
                                    n_supported=len(ix), selected_family=family == cmap.get(names[choice], {}).get("family", "baseline")))
                    chosen = names[choice]
                    slopes = {name: float(fitted["base_coef"][j, choice]) for j, name in enumerate(base)}
                    imputation = {name: float(fitted["base_impute"][j]) for j, name in enumerate(base)}
                    if chosen is not None:
                        slopes[chosen] = float(fitted["extra_coef"][choice])
                        imputation[chosen] = float(fitted["extra_impute"][choice - 1])
                    bias = float(fitted["intercept"][choice])
                    model = dict(**context, method=method, primary_term=chosen or "base_only",
                        family=cmap.get(chosen, {}).get("family", "baseline"), formula=_formula(bias, slopes, cmap),
                        n_train=len(train), n_test=len(test), inner_folds=len(inner) if select else 0,
                        n_candidates=1 + len(extras), n_supported=int(all_supported.sum()),
                        inner_mae=float(mean_loss[choice]), ridge_alpha=cfg["ridge_alpha"])
                    tables["fitted_models"].append(model)
                    tables["method_status"].append(dict(**context, method=method, status="completed", reason=""))
                    tables["coefficients"].append(dict(**context, method=method, feature="intercept",
                        coefficient=bias, units=TARGET_UNITS.get(target, "target units"), training_imputation=np.nan))
                    for name, coefficient in slopes.items():
                        unit = cmap.get(name, {}).get("units", "feature units")
                        tables["coefficients"].append(dict(**context, method=method, feature=name,
                            coefficient=coefficient, units=f"{TARGET_UNITS.get(target, target)} / ({unit})", training_imputation=imputation[name]))
                    frozen.append(dict(**model, intercept=bias, coefficients=slopes, imputation=imputation,
                        prediction_scope="outer-fold model; never refitted on its test outcomes",
                        training_sample_ids=subset.iloc[train].sample_id.astype(str).tolist(),
                        test_sample_ids=subset.iloc[test].sample_id.astype(str).tolist()))
                    for j in test:
                        row = subset.iloc[j]; estimate = float(fitted["pred"][j, choice])
                        error = estimate - y[j]
                        tables["heldout_predictions"].append(dict(**context, split_type=fold["kind"], method=method,
                            sample_id=str(row.sample_id), group_id=str(row.group_id), grammar=str(row.grammar),
                            run_id=str(row.get("run_id", "")), seed=row.get("seed", -1), actual=float(y[j]),
                            predicted=estimate, absolute_error=abs(error), squared_error=error ** 2, negative_prediction=estimate < 0))

    _summarize(tables)
    frames = {name: pd.DataFrame(rows, columns=_COLUMNS[name]) for name, rows in tables.items()}
    for name, table in frames.items():
        table.to_csv(out / f"{name}.csv", index=False)
    catalog_frame = pd.DataFrame(catalog) if catalog else pd.DataFrame(columns=["name", "group", "family", "expression", "units"])
    catalog_frame.to_csv(out / "feature_catalog.csv", index=False)
    (out / "frozen_models.json").write_text(json.dumps(_json_safe(frozen), indent=2, allow_nan=False))
    n_pred = len(frames["heldout_predictions"])
    selected_fits = frames["fitted_models"].method.isin(["A_declared", "B_algebraic", "C_temporal"])
    speed_fits = frames["fitted_models"].method.eq("command_equation")
    run_status = ("completed" if (selected_fits | speed_fits).any() else
                  "baselines_only" if n_pred else "insufficient_data")
    summary = {
        "status": run_status,
        "model_version": MODEL_VERSION, "input_rows": len(data), "target_reaching_rows": int(reached.sum()),
        "input_command_groups": int(data.group_id.nunique()) if len(data) else 0,
        "fitted_models": len(frozen), "heldout_prediction_records": n_pred,
        "selected_hypothesis_fits": int(selected_fits.sum()),
        "non_null_hypothesis_fits": int((selected_fits & frames["fitted_models"].primary_term.ne("base_only")).sum()),
        "config": cfg,
        "interpretation": [
            "A/B/C select finite declared candidates by inner grouped validation; no Bayesian truth probabilities are reported.",
            "C is evaluated incrementally over the declared instantaneous-exposure ridge baseline, including the null baseline choice.",
            "Whole-run/seed holdout is preferred; otherwise waveform-grammar holdout is used. Shared controls are training-only for grammar splits.",
            "Fold-selection frequencies and fold standard deviations are descriptive, not independent-replication confidence intervals.",
            "Damage models condition on realized trajectories; time models use only command-derived columns.",
            "Negative linear predictions are retained and flagged. Failed/incomplete protocols are not imputed as zero damage.",
            "Scoring uses finite common endpoints. Diagnostic-window cohorts are reported separately from all target-reaching protocols.",
        ],
    }
    (out / "models_manifest.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False))
    return {"status": summary["status"], "summary": summary, "tables": frames,
            "files": [str(out / f"{name}.csv") for name in frames] +
                     [str(out / "feature_catalog.csv"), str(out / "frozen_models.json"), str(out / "models_manifest.json")],
            "outdir": str(out)}
