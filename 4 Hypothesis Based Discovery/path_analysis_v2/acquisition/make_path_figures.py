"""Presentation figures from saved LIGHT observations and verified score replay."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, LogLocator

HERE = Path(__file__).resolve().parent
PATH = HERE.parent
FIGURES = PATH / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
posterior = pd.read_csv(PATH / "posterior" / "eligible_update_history.csv")
active = pd.read_csv(PATH / "posterior" / "adaptive_step_details.csv")
audit = json.loads((HERE / "acquisition_audit.json").read_text())
COLORS = {"c008": "#007F78", "c042": "#D17427", "charge_gated": "#7860AA", "memory": "#3785B5"}
LABELS = {"c008": "C008", "c042": "C042", "charge_gated": "Charge gated", "memory": "Memory"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
    "axes.labelsize": 11, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#8C949C", "axes.labelcolor": "#29333D", "text.color": "#263440",
    "xtick.color": "#475561", "ytick.color": "#475561", "grid.color": "#E7EBEE",
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white", "svg.fonttype": "none",
})


def save(fig, name):
    fig.savefig(FIGURES / (name+".png"), dpi=210, bbox_inches="tight")
    fig.savefig(FIGURES / (name+".svg"), bbox_inches="tight")
    fig.savefig(FIGURES / (name+".pdf"), bbox_inches="tight")
    plt.close(fig)


def posterior_figure():
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.7), sharex=True,
                              gridspec_kw={"height_ratios": [2.4, 1.25]})
    x = posterior.n_learning.to_numpy()
    for ax in axes:
        ax.axvspan(-.2, 7, color="#F1F3F5", zorder=0)
        ax.axvspan(7, 11.3, color="#EAF5F2", zorder=0)
        ax.axvline(7, color="#76838A", linewidth=1.2, linestyle=(0,(4,3)))
        ax.grid(axis="y", alpha=.8)
        ax.set_xlim(-.2, 11.35)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for name in ["c008", "c042", "charge_gated", "memory"]:
        axes[0].plot(x, posterior["weight_"+name], "o-", color=COLORS[name],
                     lw=2.4 if name == "c008" else 1.8, ms=4.5, label=LABELS[name])
    axes[0].set_yscale("log")
    axes[0].set_ylim(2e-9, 2)
    axes[0].yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    axes[0].set_ylabel("Posterior model weight (log scale)")
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.18), frameon=False)
    axes[0].text(.015, .055, "Initial batch already favors C008:\n99.9961% before adaptive round 1",
                 transform=axes[0].transAxes, color=COLORS["c008"], fontsize=10.5,
                 bbox={"facecolor":"white", "edgecolor":"none", "alpha":.9, "pad":7})
    axes[0].text(.995, .95, "C008", transform=axes[0].transAxes, ha="right", color=COLORS["c008"], weight="bold")
    residual = 1-posterior.weight_c008.to_numpy()
    axes[1].plot(x, residual, "o-", color="#344C5B", lw=2, ms=4)
    axes[1].set_yscale("log")
    axes[1].set_ylim(2e-8, 1.2)
    axes[1].set_ylabel("Combined weight\nof the other three")
    axes[1].set_xlabel("Eligible learning observations incorporated")
    axes[1].annotate("3.93 × 10⁻⁵", (7, residual[7]), xytext=(-15, 22), textcoords="offset points", ha="right", fontsize=10)
    axes[1].annotate("6.52 × 10⁻⁸", (11, residual[-1]), xytext=(-5, 19), textcoords="offset points", ha="right", fontsize=10)
    axes[1].set_xticks(range(12))
    fig.suptitle("LIGHT | C008 led before adaptive exploration began", x=.09, ha="left", y=.985, fontsize=16, weight="bold")
    fig.text(.09, .938, "7 eligible results from 12 predeclared initial programs → 4 prospectively selected adaptive programs", fontsize=10.5)
    axes[0].text(.12, 1.015, "Predeclared initialization", transform=axes[0].transAxes, fontsize=10, color="#67737B")
    axes[0].text(.71, 1.015, "Adaptive rounds 1–4", transform=axes[0].transAxes, fontsize=10, color="#267565")
    fig.text(.09, .025, "Initial intermediate weights are a retrospective decomposition in journal order; they did not select the initial batch.\nWeights describe relative support within this four-model bank. Four held-out observations are excluded.", fontsize=9, color="#66757F")
    fig.subplots_adjust(top=.82, bottom=.14, hspace=.19, left=.105, right=.97)
    save(fig, "LIGHT_posterior_path")


def physical_path_figure():
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 5.8), gridspec_kw={"width_ratios":[1.1, 1]})
    initial = posterior[posterior.stage == "initial"]
    xx, yy = active.net_charge_Ah.to_numpy(), active.max_realized_voltage_V.to_numpy()
    ax = axes[0]
    ax.scatter(initial.net_charge_Ah, initial.max_realized_voltage_V, marker="s", s=58,
               facecolor="#B2BCC5", edgecolor="white", linewidth=.8, label="Predeclared initial batch (7 eligible)", zorder=3)
    onset = 17.922326/4.497970
    ax.axhline(onset, color=COLORS["c042"], ls="--", lw=1.3)
    ax.axhline(4., color=COLORS["memory"], ls=":", lw=1.5)
    ax.axvline(1.5, color=COLORS["charge_gated"], ls=(0,(4,3)), lw=1.3)
    ax.scatter(xx, yy, marker="o", s=62, color=COLORS["c008"], edgecolor="white", linewidth=.8,
               label="Adaptive rounds (4 observations)", zorder=5)
    ax.set_xlim(.15, 1.99); ax.set_ylim(3.70, 4.215)
    ax.set_title("A   Where the observed prefixes lie", loc="left", pad=12)
    ax.set_ylabel("Maximum realized voltage to readout (V)")
    ax.annotate("Adaptive cluster", (.67, 3.86), (.82, 3.75),
                arrowprops={"arrowstyle":"->", "color":"#5F727C"}, fontsize=10, color="#47616C")
    handles = [
        Line2D([],[],marker="s",linestyle="",color="#B2BCC5",label="Initial batch: 7 eligible"),
        Line2D([],[],marker="o",linestyle="",color=COLORS["c008"],label="Adaptive: 4 observations"),
        Line2D([],[],color=COLORS["c042"],ls="--",label=f"C042 onset: {onset:.4f} V"),
        Line2D([],[],color=COLORS["memory"],ls=":",label="Memory voltage onset: 4.0 V"),
        Line2D([],[],color=COLORS["charge_gated"],ls="--",label="Charge gate: 1.5 Ah"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white", framealpha=.95, edgecolor="#E6EBEE", fontsize=8.9)
    ax = axes[1]
    for j in range(3):
        ax.annotate("", (xx[j+1], yy[j+1]), (xx[j], yy[j]),
                    arrowprops={"arrowstyle":"-|>", "color":"#729D98", "lw":1.7,
                                "shrinkA":6, "shrinkB":8}, zorder=2)
    ax.scatter(xx, yy, s=95, color=COLORS["c008"], edgecolor="white", linewidth=1.2, zorder=4)
    shifts=[(-41,28),(20,15),(28,-30),(22,12)]
    for j, (x,y) in enumerate(zip(xx,yy)):
        ax.annotate(f"R{j+1} · {int(active.iloc[j].readout_s)} s", (x,y), shifts[j], textcoords="offset points",
                    fontsize=10, weight="bold", color=COLORS["c008"],
                    arrowprops={"arrowstyle":"-", "color":"#94A4AB", "lw":.8},
                    bbox={"facecolor":"white", "edgecolor":"none", "alpha":.92, "pad":2.5})
    ax.set_xlim(.49,.825); ax.set_ylim(3.76,3.915)
    ax.set_title("B   Adaptive path, enlarged", loc="left", pad=12)
    for ax in axes:
        ax.set_xlabel("Net charge delivered to readout (Ah)")
        ax.grid(alpha=.7)
    fig.suptitle("LIGHT | Adaptive probes stayed below the competing activation gates", x=.075, ha="left", y=.99, fontsize=15.5, weight="bold")
    fig.text(.075, .921, "Realized physical responses at the planned readout; arrows show the order of adaptive selection.", fontsize=10.5)
    fig.text(.075, .025, "All four adaptive prefixes have positive C008 features and zero C042, charge-gated, and memory features.\nThe route reflects the realized run; it is not a counterfactual campaign and does not establish C008 as a physical mechanism.", fontsize=9, color="#66757F")
    fig.subplots_adjust(top=.82, bottom=.19, left=.075, right=.98, wspace=.22)
    save(fig, "LIGHT_realized_voltage_charge_path")


def counterfactual_figure():
    scores = pd.read_csv(HERE / "candidate_score_comparisons.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.1, 8.1))
    for ax, step in zip(axes.flat, audit["rounds"]):
        r = step["round"]
        data = scores[(scores["round"] == r) & scores.eligible_new_evaluation]
        ax.scatter(data.actual_global_rank, data.equal_weight_global_rank, s=15,
                   color="#B9C8CE", alpha=.75, edgecolor="none")
        actual = data[data.selected].iloc[0]
        equal = data[data.equal_weight_global_rank == 1].iloc[0]
        ax.scatter([actual.actual_global_rank], [actual.equal_weight_global_rank], marker="o",
                   s=105, color=COLORS["c008"], edgecolor="white", zorder=5)
        ax.scatter([equal.actual_global_rank], [equal.equal_weight_global_rank], marker="D",
                   s=85, facecolor="none", edgecolor=COLORS["c042"], linewidth=1.8, zorder=6)
        maxrank = len(data)+3
        ax.plot([1,maxrank], [1,maxrank], "--", color="#A6B0B7", lw=1, zorder=0)
        ax.set(xscale="log", yscale="log", xlim=(.8,maxrank), ylim=(.8,maxrank))
        ax.set_title(f"Round {r} · {len(data)} eligible candidates", loc="left", pad=10)
        same = step["scenarios"]["equal_weight_global"]["winner_is_logged_selection"]
        text = "Same winner" if same else f"Winner changes: {int(step['selected']['observation_time_s'])} s → {int(step['scenarios']['equal_weight_global']['winner_readout_s'])} s"
        ax.text(.035,.955,text, transform=ax.transAxes, ha="left", va="top", fontsize=10,
                color="#455A65", bbox={"facecolor":"white", "edgecolor":"none", "alpha":.9, "pad":3})
        ax.grid(which="major", alpha=.7)
        ax.set_xlabel("Rank under actual beliefs (1 = best)")
        ax.set_ylabel("Rank under equal beliefs (1 = best)")
    handles = [Line2D([],[],marker="o",color=COLORS["c008"],linestyle="",label="Logged selection"),
               Line2D([],[],marker="D",markerfacecolor="none",markeredgecolor=COLORS["c042"],color=COLORS["c042"],linestyle="",label="Equal-weight winner from same pool")]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(.51,.921), frameon=False)
    fig.suptitle("LIGHT | Hypothesis weights change candidate rankings", x=.085, ha="left", y=.985, fontsize=16, weight="bold")
    fig.text(.085,.026,"Conditional replay: same recorded candidates, model-conditional fits, DKL forecasts, validity, and round-specific data.\nOnly acquisition belief weights change to ¼ each. Original Monte Carlo settings are retained; the GA itself is not rerun.", fontsize=9, color="#66757F")
    fig.subplots_adjust(top=.835,bottom=.145,left=.085,right=.98,hspace=.43,wspace=.28)
    save(fig, "LIGHT_same_pool_belief_counterfactual")


if __name__ == "__main__":
    posterior_figure()
    physical_path_figure()
    counterfactual_figure()
    print("Saved three LIGHT figures as PNG, SVG, and PDF.")
