"""Join final frozen-bank predictions and report performance against simulated D."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


LABELS = {
    'ga': 'Selected bank · MLP',
    'pysr_D': 'Selected bank · direct PySR',
    'pysr_teacher': 'Selected bank · distilled PySR',
    'one_nn': 'One descriptor · MLP',
    'one_pysr': 'One descriptor · direct PySR',
    'one_distil': 'One descriptor · distilled PySR',
}


def _predictions(folder, symbolic, single):
    paths = sorted(path for path in folder.glob("bank_*.csv") if path.stem[5:].isdigit())
    if not paths:
        raise FileNotFoundError(f"No frozen bank in {folder}")
    if symbolic:
        info = json.loads((folder / "symbol_run.json").read_text())
        pred = pd.read_csv(folder / "symbol_predictions.csv", float_precision="round_trip")
        pred = pred.set_index("id", verify_integrity=True)
    parts = []
    for path in paths:
        seed = int(path.stem[5:])
        bank = pd.read_csv(path, float_precision="round_trip")
        test = bank.split.eq("test")
        if not test.any() or not np.array_equal(test, bank.seed.eq(seed)):
            raise ValueError(f"Wrong test split in {path}")
        if not bank.id.is_unique or set(bank.split) != {"fit","val","test"}:
            raise ValueError(f"Missing split or duplicate IDs in {path}")
        out = bank.loc[test, ["id","seed","window","D","teacher"]].copy().set_index("id")
        if not set(out.window.unique()) <= {0,1}:
            raise ValueError("The window field must be boolean")
        out.window = out.window.astype(bool)
        if symbolic:
            if info["banks"].get(str(seed)) != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"{path.name} changed. Run symbol.py again.")
            p = pred.loc[out.index]
            np.testing.assert_array_equal(p.seed, out.seed)
            np.testing.assert_array_equal(p.window, out.window)
            np.testing.assert_allclose(p.D, out.D)
            np.testing.assert_allclose(p.teacher, out.teacher)
            out[["pysr_D","pysr_teacher"]] = p[["pysr_D","pysr_teacher"]]
        parts.append(out)
    all_rows = pd.concat(parts, verify_integrity=True)
    if symbolic and len(pred) != len(all_rows):
        raise ValueError("Different symbolic and neural cohorts. Run symbol.py again.")
    if single:
        return all_rows.rename(columns={"teacher":"one_nn", "pysr_D":"one_pysr",
                                        "pysr_teacher":"one_distil"})
    return all_rows.rename(columns={"teacher":"ga"})


def _scores(held, keys):
    rows = []
    for seed, frame in [("pool", held), *held.groupby("seed")]:
        for domain, subset in [("all", frame), ("window", frame[frame.window])]:
            if subset.empty:
                continue
            y = subset.D.to_numpy()
            denom = ((y-y.mean())**2).sum()
            for model in keys:
                pred = subset[model].to_numpy()
                residual = pred-y
                ae = np.abs(residual)
                delta = np.log1p(pred)-np.log1p(y)
                rows.append(dict(fold=str(seed), domain=domain, model=model, n=len(y),
                                 RMSE=np.mean(residual**2)**.5, MAE=ae.mean(),
                                 bias=residual.mean(), median_AE=np.median(ae),
                                 P90_AE=np.quantile(ae, .9), log_RMSE=np.mean(delta**2)**.5,
                                 R2=1-(residual**2).sum()/denom if denom else np.nan))
    return pd.DataFrame(rows)


def _plot(held, metrics, root):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    pooled = metrics[metrics.fold.eq("pool")]
    keys = list(pooled[pooled.domain.eq("all")].model)
    colors = ["#116f69" if k in ("ga","one_nn") else
              "#bf5728" if k in ("pysr_D","one_pysr") else "#496985" for k in keys]
    fig = plt.figure(figsize=(11.5,7.3), facecolor="white")
    grid = fig.add_gridspec(2, 6, height_ratios=[1.,1.2], top=.86, bottom=.1, left=.24,
                            right=.965, hspace=.6, wspace=.65)
    navy = "#153954"
    fig.text(.035, .956, "How much predictive accuracy survives compression?", color=navy,
             weight="bold", fontsize=16)
    fig.text(.035, .915, "All comparisons use held-out simulated gross deposition in mAh. Smaller errors are better.",
             color="#546b7b", fontsize=10.5)
    for col,(region,title) in enumerate([("all","All charges"),("window","Electrical window")]):
        ax = fig.add_subplot(grid[0,3*col:3*col+3])
        sub = pooled[pooled.domain.eq(region)]
        count = int(sub.n.iloc[0]) if len(sub) else 0
        ax.set_title(f"{title}   ·   {count:,}", loc="left", color=navy, weight="bold", fontsize=11)
        if not count:
            ax.axis("off")
            continue
        vals = sub.set_index("model").loc[keys,"RMSE"].to_numpy()
        ticks = np.arange(len(vals))
        ax.barh(ticks, vals, color=colors, height=.57)
        ax.invert_yaxis()
        ax.set_yticks(ticks, [LABELS[k] for k in keys] if col==0 else [""]*len(keys))
        ax.set_xlim(0, max(.01,vals.max()*1.24))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for i,value in enumerate(vals):
            ax.annotate(f"{value:.2f}", (value,i), xytext=(4,0), textcoords="offset points",
                        color=colors[i], va="center", fontsize=9, weight="bold")
        ax.set_xlabel("RMSE (mAh)", fontsize=9.5)
    panels = ["ga","pysr_D","one_pysr"] if "pysr_D" in keys else keys
    width = 6//len(panels)
    cmap = LinearSegmentedColormap.from_list("density", ["#9dd5ce","#08766d",navy])
    top = max(1., np.log10(1+held[["D",*panels]].max().max())*1.04)
    ticks = np.array([0, 10, 100, 1000, 3000])
    ticks = ticks[np.log10(ticks+1)<=top]
    ticklabels = [f"{v//1000}k" if v>=1000 else str(v) for v in ticks]
    for col,key in enumerate(panels):
        ax = fig.add_subplot(grid[1,col*width:(col+1)*width])
        ax.hexbin(np.log10(1+held.D), np.log10(1+held[key]), gridsize=50,
                  cmap=cmap, mincnt=1, bins="log", linewidths=.05)
        ax.plot([0,top],[0,top], lw=1., ls="--",color="#bf5728")
        ax.set_title(LABELS[key],loc="left",color=navy,fontsize=10,weight="bold")
        ax.set_xticks(np.log10(1+ticks),ticklabels)
        ax.set_yticks(np.log10(1+ticks),ticklabels if not col else [""]*len(ticks))
        ax.set_xlim(-.04,top)
        ax.set_ylim(-.04,top)
        if not col:
            ax.set_ylabel("Predicted (mAh)", fontsize=9.5)
        ax.set_xlabel("Simulated (mAh)", fontsize=9.5)
    fig.text(.038,.315,"Prediction\nversus\nsimulation",color=navy,fontsize=14,weight="bold")
    fig.text(.038,.15,"Both axes use\nlog₁₀(1 + mAh) spacing.\nDarker bins hold more\nwaveform histories.",
             color="#546b7b",fontsize=9.5,linespacing=1.5)
    for ax in fig.axes:
        ax.tick_params(length=0, labelsize=9, colors=navy)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(True, color="#e0e8ed", lw=.6)
    fig.savefig(root/"parity.png",dpi=145,bbox_inches="tight",facecolor="white",pad_inches=.18)
    plt.close(fig)


def evaluate(root, run_pysr=True):
    """Score completed held-out rotations. False omits any prior symbolic outputs."""
    root = Path(root)
    a = _predictions(root, run_pysr, False)
    b = _predictions(root / "single_bank", run_pysr, True)
    if set(a.index) != set(b.index):
        raise ValueError("The two bank sizes cover different histories")
    b = b.loc[a.index]
    for key in ("seed","D","window"):
        np.testing.assert_allclose(a[key], b[key])
    held = a.join(b.drop(columns=["seed","D","window"])).reset_index()
    keys = [k for k in LABELS if k in held]
    values = held[["D", *keys]].to_numpy()
    if not np.isfinite(values).all() or values.min()<0:
        raise ValueError("Nonfinite or negative deposition values")
    metrics = _scores(held, keys)
    held.to_csv(root/"heldout.csv",index=False)
    metrics.to_csv(root/"metrics.csv",index=False)
    _plot(held,metrics,root)
    return metrics
