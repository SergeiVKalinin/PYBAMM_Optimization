"""Stage 3. Freeze the learned bank, remove the MLP and fit explicit expressions.

Training targets are gross deposition (D) and its prediction (teacher), in mAh.
Each PySR tree sees u_j = x_j / RMS_fit(x_j) and a scaled, dimensionless target.
The exported equation maps the *original frozen* x0, x1, ... directly to mAh.
No threshold, bank coefficient or neural weight is changed here.
"""
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

SEEDS = (67890, 42, 12345)
SEARCH = {
    "light": (8, 3, 40, 13, [711]),
    "study": (50, 6, 100, 19, [711, 991, 1361]),
    "full": (100, 8, 120, 25, [711, 991, 1361]),
}


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p))**2)))


def _search(x, y, seed, target, fit, val, test, mode):
    """The selection loop only sees fit and validation rows. Test is scored once."""
    import sympy as sp
    from pysr import PySRRegressor

    scale = np.sqrt(np.mean(x[fit]**2, axis=0))
    scale[scale < 1e-12] = 1.0
    x0, x1 = x[fit] / scale, x[val] / scale
    y0, y1 = y[fit], y[val]
    y_scale = max(1.0, float(np.sqrt(np.mean(y0**2))))
    niter, populations, ncycles, limit, starts = SEARCH[mode]
    var = [f"u{i}" for i in range(x.shape[1])]
    rows, best = [], None
    for start in starts:
        # Explicit multiplication, square and absolute value support interactions
        # and piecewise regimes. No singular division or invalid log arguments.
        model = PySRRegressor(
            binary_operators=["+", "-", "*"], unary_operators=["abs", "square"],
            niterations=niter, populations=populations, population_size=36,
            ncycles_per_iteration=ncycles, maxsize=limit, maxdepth=8,
            random_state=start, deterministic=True, parallelism="serial",
            precision=64, temp_equation_file=True, progress=False, verbosity=0,
            batching=True, batch_size=256,
            elementwise_loss="loss(p,y)=(max(0.0,p)-y)^2",
        )
        model.fit(x0, y0 / y_scale, variable_names=var)
        for ix, row in model.equations_.iterrows():
            expr = row.sympy_format
            with np.errstate(all="ignore"):
                a = model.predict(x0, index=int(ix))
                b = model.predict(x1, index=int(ix))
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    continue
                # Both the raw PySR prediction and an affine fit-only correction
                # compete. The outer clip and the RMS scales are common to both.
                params = [(y_scale, 0.0, "raw")]
                if a.std() > 1e-10:
                    slope, offset = np.linalg.lstsq(
                        np.column_stack([a, np.ones(len(a))]), y0, rcond=None
                    )[0]
                    params.append((float(slope), float(offset), "affine"))
                for slope, offset, cal in params:
                    pred0 = np.maximum(slope * a + offset, 0)
                    pred1 = np.maximum(slope * b + offset, 0)
                    train_err, val_err = _rmse(y0, pred0), _rmse(y1, pred1)
                    if not np.isfinite(train_err + val_err):
                        continue
                    rec = dict(test_seed=seed, target=target, start=start,
                               complexity=int(row.complexity), calibration=cal,
                               n_used=len(expr.free_symbols), fit_rmse=train_err,
                               val_rmse=val_err, equation=str(row.equation),
                               scales=json.dumps(scale.tolist()), y_scale=y_scale,
                               slope=slope, offset=offset, selected=False)
                    rows.append(rec)
                    key = (val_err, rec["complexity"], cal != "raw")
                    if best is None or key < best[0]:
                        best = (key, rec, expr)
    if best is None:
        raise RuntimeError(f"No finite PySR candidate for {seed}, {target}")
    _, win, expr = best
    win["selected"] = True
    # High precision substitution avoids round-off in the portable formula.
    raw = [sp.Symbol(f"x{i}") for i in range(x.shape[1])]
    trans = {v: raw[int(str(v)[1:])] / sp.Float(float(scale[int(str(v)[1:])]), 17)
             for v in expr.free_symbols}
    formula = sp.Max(0, sp.Float(win["offset"], 17) +
                     sp.Float(win["slope"], 17) * expr.xreplace(trans))
    # Recheck that evaluating after substitution preserves the scaled prediction.
    direct = sp.lambdify(raw, formula, modules="numpy")
    predicted = np.broadcast_to(np.asarray(direct(*x[test].T)), y[test].shape)
    expected = sp.lambdify(var, expr, modules="numpy")(*(x[test] / scale).T)
    np.testing.assert_allclose(predicted, np.broadcast_to(
        np.maximum(win["slope"] * expected + win["offset"], 0), predicted.shape),
        rtol=1e-7, atol=1e-6)
    if not np.isfinite(predicted).all():
        raise ValueError("Selected equation failed on test. No fallback was selected.")
    record = dict(win, formula_mAh=str(formula), test_target_rmse=_rmse(y[test], predicted))
    print(f"{seed} {target}: val {win['val_rmse']:.3f}, "
          f"test vs {target} {record['test_target_rmse']:.3f} mAh", flush=True)
    return pd.DataFrame(rows), record, predicted


def _metrics(df):
    rows = []
    for fold, data in [("pool", df), *df.groupby("seed")]:
        for region, sub in [("all", data), ("window", data.loc[data.window])]:
            if sub.empty:
                continue
            d = sub.D.to_numpy()
            for tag in ["teacher", "pysr_D", "pysr_teacher"]:
                y = sub[tag].to_numpy()
                rows.append(dict(fold=fold, domain=region, model=tag, n=len(d),
                                 rmse=_rmse(d, y), mae=np.abs(d-y).mean(),
                                 log_rmse=_rmse(np.log1p(d), np.log1p(y)),
                                 teacher_rmse=_rmse(sub.teacher, y)))
    return pd.DataFrame(rows)


def run_symbols(folder="results", mode="study"):
    """Write candidate, selected, prediction and metric CSVs. Return metric table."""
    import pysr
    from pysr import jl
    root = Path(folder)
    seeds = SEEDS if mode != "light" else [s for s in SEEDS if (root / f"bank_{s}.csv").exists()]
    if not seeds:
        raise FileNotFoundError("Generate frozen descriptor banks before running PySR")
    metadata = {"pysr": pysr.__version__, "julia": str(jl.seval("VERSION")),
                "symbolic_regression": str(jl.seval("pkgversion(SymbolicRegression)")),
                "mode": mode, "settings": SEARCH[mode], "test_seeds": seeds}
    records, candidates, predictions = [], [], []
    for seed in seeds:
        data = pd.read_csv(root / f"bank_{seed}.csv", float_precision="round_trip")
        cols = [k for k in data if re.fullmatch("x[0-9]+", k)]
        assert cols and cols == [f"x{i}" for i in range(len(cols))]
        x = data[cols].to_numpy(dtype=np.float64)
        assert np.isfinite(x).all()
        fit, val, test = [data.split.eq(s).to_numpy() for s in ("fit", "val", "test")]
        assert all(m.any() for m in (fit, val, test)) and (fit | val | test).all()
        assert np.array_equal(test, data.seed.eq(seed).to_numpy())
        assert data.groupby("seed").split.nunique().max() == 1
        pred = data.loc[test, ["id", "seed", "D", "window", "teacher"]].copy()
        if not set(pred.window.unique()) <= {0, 1}:
            raise ValueError("Provide a boolean or 0/1 window column")
        pred["window"] = pred.window.astype(bool)
        for target in ("D", "teacher"):
            y = data[target].to_numpy(dtype=np.float64)
            assert np.isfinite(y).all()
            table, win, yp = _search(x, y, seed, target, fit, val, test, mode)
            pred["pysr_" + target] = yp
            win["test_D_rmse"] = _rmse(pred.D, yp)
            candidates.append(table)
            records.append(win)
        predictions.append(pred)
    oof = pd.concat(predictions, ignore_index=True)
    assert not oof.duplicated(["seed", "id"]).any()
    metrics = _metrics(oof)
    for name, frame in [("candidates", pd.concat(candidates, ignore_index=True)),
                        ("selected", pd.DataFrame(records)),
                        ("predictions", oof), ("metrics", metrics)]:
        frame.to_csv(root / f"symbol_{name}.csv", index=False)
    (root / "symbol_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default="results")
    parser.add_argument("--mode", default="study", choices=tuple(SEARCH))
    args = parser.parse_args()
    print(run_symbols(args.folder, args.mode).to_string(index=False))
