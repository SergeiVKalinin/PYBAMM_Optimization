"""Reproduce generation and complexity plots from a V3 evaluations.csv.
Usage: python analyze_generations.py evaluations.csv output_directory
No simulator calls; analysis of physical ledger only.
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ["Random", "DKL-Random", "GA", "DKL-GA", "GFlowNet", "DKL-GFlowNet"]
GRAMMARS = ["hold", "ramp", "lagrange", "fourier"]
COLORS = {"hold":"#2563eb","ramp":"#059669","lagrange":"#9333ea","fourier":"#d97706"}
IC, VC = "#2563eb", "#16a34a"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","figure.facecolor":"white","axes.facecolor":"white"})

def segment_complexity(seg, family):
    """Numerically active order at 1% of configured I/V proposal span.
    Lagrange: smallest polynomial degree approximating the original command
    to max error <=1% across 129 points over its local interval.
    Fourier: count of non-negligible sinusoid/cosine pairs by amplitude (not
    frequency observability); each pair magnitude exceeds 1% of span.
    Fourier realized oscillatory phase extent is stored separately.
    """
    c=np.asarray(seg["coeff"],float); span=15 if seg["mode"]=="I" else 1.6
    if family=="lagrange":
        nodes=(1-np.cos(np.pi*np.arange(len(c))/(len(c)-1)))/2
        x=np.linspace(0,1,129); y=np.polynomial.polynomial.polyval(x,np.polynomial.polynomial.polyfit(nodes,c,len(c)-1))
        effective=next(k for k in range(len(c)) if np.max(np.abs(y-np.polynomial.polynomial.polyval(x,np.polynomial.polynomial.polyfit(x,y,k))))<=.01*span+1e-12)
        return effective, np.nan, np.nan
    if family=="fourier":
        a,b=seg.get("phase",[0,1]); terms=np.hypot(c[2::2],c[3::2]); return np.nan,int(np.sum(terms>.01*span)),b-a
    return np.nan,np.nan,np.nan

def metrics(protocol):
    p=json.loads(protocol); s=p["segments"]; f=p["grammar"]
    active=[segment_complexity(x,f) for x in s]
    def mean(j):
        v=np.asarray([x[j] for x in active],float); return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    return {"n_I":sum(x["mode"]=="I" for x in s),"n_V":sum(x["mode"]=="V" for x in s),"n_segments":len(s),
            "n_coefficients":sum(len(x["coeff"]) for x in s),"mode_switches":sum(x["mode"]!=y["mode"] for x,y in zip(s,s[1:])),
            "mean_lagrange_effective_degree":mean(0),"mean_fourier_active_harmonic_pairs":mean(1),"mean_fourier_phase_span":mean(2)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("evaluations");parser.add_argument("outdir");args=parser.parse_args()
    out=Path(args.outdir);out.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(args.evaluations); assert df.candidate_id.is_unique
    for col,prefix in [("protocol","proposed"),("executed_protocol","executed")]:
        x=pd.DataFrame([metrics(v) for v in df[col]],index=df.index).add_prefix(prefix+"_")
        df=pd.concat([df,x],axis=1)
    gens=sorted(df[df.method!="initial"].generation.unique()); initial=df[df.method=="initial"]
    # Do not multiply shared anchors in pooled counts. Display same physical initial cohort in each method panel.
    cohorts=[]
    for method in METHODS:
        for g in [0]+gens:
            d=initial if g==0 else df[(df.method==method)&(df.generation==g)]
            s=d[d.target_reached]
            cohorts.append({"method":method,"generation":g,"attempts":len(d),"successes":len(s),
                "mean_time_min":s.time_min.mean(),"median_time_min":s.time_min.median(),"mean_gross_mAh":s.gross_mAh.mean(),
                **{col: s[col].mean() for col in df.columns if col.startswith(("proposed_","executed_")) and col!="executed_protocol"}})
    summary=pd.DataFrame(cohorts);summary.to_csv(out/"generation_metrics.csv",index=False)
    details=df[["candidate_id","method","grammar","generation","target_reached","status","time_min","gross_mAh"]+[c for c in df if c.startswith(("proposed_","executed_")) and c!="executed_protocol"]]
    details.to_csv(out/"waveform_complexity.csv",index=False)
    # Figure 1: newly selected successful waveforms, not cumulative archives.
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharey=True,layout="constrained")
    rng=np.random.default_rng(42); y_max=max(df.time_min.max()*1.08,110)
    for ax,method in zip(axes.flat,METHODS):
        vals=[]; ss=summary[summary.method==method]
        for g in [0]+gens:
            d=initial if g==0 else df[(df.method==method)&(df.generation==g)]; s=d[d.target_reached]; y=s.time_min.to_numpy(); vals.append(y)
            if len(y)>=3 and np.ptp(y)>1e-9:
                v=ax.violinplot(y,positions=[g],widths=.67,showextrema=False,showmeans=False)
                for b in v["bodies"]:b.set_facecolor("#a3b9d5");b.set_edgecolor("#54769d");b.set_alpha(.55)
            for _,r in s.iterrows():
                ax.scatter(g+rng.uniform(-.105,.105),r.time_min,color=COLORS.get(r.grammar,"#475569") if g else "#64748b",s=26,zorder=4,alpha=.85)
            ax.text(g,.025*y_max,f"{len(s)}/{len(d)}",ha="center",fontsize=9,color="#475569")
        ax.plot(ss.generation,ss.mean_time_min,"o-",color="#1e293b",lw=2,ms=6,zorder=5,label="Mean")
        ax.set_title(method);ax.set_xticks([0]+gens,["Init"]+[str(g) for g in gens]);ax.set_ylim(0,y_max);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Charging-time distributions by optimization generation",fontsize=19,fontweight="bold")
    axes[1,1].set_xlabel("Generation • successful / attempted")
    fig.supylabel("Time to 80% stored SOC (min)")
    handles=[plt.Line2D([0],[0],marker="o",color="none",markerfacecolor=COLORS[g],markeredgecolor="none",label=g) for g in GRAMMARS]
    handles+=[plt.Line2D([0],[0],marker="o",color="#1e293b",label="Mean")]
    fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False)
    fig.savefig(out/"charging_time_violins.png",dpi=145);plt.close(fig)

    # Figure 2: composition of successful executed waveforms, same successful proposed cohort for dashed comparison.
    fig,axes=plt.subplots(2,3,figsize=(14,7.8),sharey=True,layout="constrained")
    for ax,method in zip(axes.flat,METHODS):
        s=summary[summary.method==method];x=s.generation
        ax.bar(x,s.executed_n_I,.62,color=IC,label="Current segments")
        ax.bar(x,s.executed_n_V,.62,bottom=s.executed_n_I,color=VC,label="Voltage segments")
        ax.plot(x,s.proposed_n_segments,"o--",lw=1.75,color="#334155",label="Proposed total")
        for _,r in s.iterrows():ax.text(r.generation,r.executed_n_segments-.12,f"{r.executed_n_segments:.1f}",ha="center",va="top",fontsize=9,color="white")
        ax.set_title(method);ax.set_xticks([0]+gens,["Init"]+[str(g) for g in gens]);ax.set_ylim(0,max(8,summary.proposed_n_segments.max()+.5));ax.grid(axis="y",alpha=.18)
    fig.suptitle("Evolution of waveform segment complexity",fontsize=19,fontweight="bold")
    axes[1,1].set_xlabel("Generation • successful evaluations only")
    fig.supylabel("Mean segments per waveform")
    handles=[plt.Rectangle((0,0),1,1,color=IC,label="Executed current"),plt.Rectangle((0,0),1,1,color=VC,label="Executed voltage"),plt.Line2D([0],[0],marker="o",ls="--",color="#334155",label="Proposed total")]
    fig.legend(handles=handles,loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(out/"segment_complexity_generations.png",dpi=145);plt.close(fig)

    # Figure 3: order per segment versus total encoded coefficients (exclude shared hold-native anchors).
    suc=df[df.target_reached & (df.method!="initial")]
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    for j,family in enumerate(["lagrange","fourier"]):
        d=suc[suc.grammar==family]; ax=axes[0,j]; allowed=4 if family=="lagrange" else 6
        for i,g in enumerate(gens):
            s=d[d.generation==g]
            if s.empty: continue
            ax.bar(g-.17,s.proposed_n_coefficients.mean(),width=.32,color="#94a3b8",label="Proposed" if i==0 else None)
            ax.bar(g+.17,s.executed_n_coefficients.mean(),width=.32,color=COLORS[family],label="Executed" if i==0 else None)
            ax.text(g,max(s.proposed_n_coefficients.mean(),s.executed_n_coefficients.mean())+.4,f"n={len(s)}",ha="center",fontsize=9)
        ax.set_title(f"{family.title()}: total coefficient count (all methods)");ax.set_ylabel("Mean encoded coefficients / waveform");ax.set_xticks(gens);ax.set_ylim(0,max(ax.get_ylim()[1],allowed+3));ax.legend(frameon=False);ax.grid(axis="y",alpha=.18)
        ax=axes[1,j]; col="mean_lagrange_effective_degree" if family=="lagrange" else "mean_fourier_active_harmonic_pairs"
        for prefix,style,color,label in [("proposed","o--","#64748b","Proposed"),("executed","o-",COLORS[family],"Executed")]:
            means=d.groupby("generation")[prefix+"_"+col].mean().reindex(gens)
            ax.plot(gens,means,style,color=color,lw=2,label=label)
        cap=3 if family=="lagrange" else 2
        ax.axhline(cap,ls=":",color="#334155",label="Fixed family maximum")
        ax.set_xticks(gens);ax.set_ylim(-.12,cap+.28);ax.set_ylabel("Effective degree / segment" if family=="lagrange" else "Active harmonic pairs / segment");ax.set_title("Shape complexity (1% amplitude tolerance)");ax.grid(axis="y",alpha=.18);ax.legend(frameon=False,loc="lower right")
    fig.suptitle("Lagrange and Fourier coefficient complexity",fontsize=19,fontweight="bold")
    fig.supxlabel("Generation  •  successful newly selected waveforms only")
    fig.savefig(out/"coefficient_complexity_generations.png",dpi=145);plt.close(fig)

    # Family/method-resolved nominal encoded coefficients. Gaps mean no success.
    fig,axes=plt.subplots(2,3,figsize=(14,7.5),sharey=True,layout="constrained")
    ymax=max(24,suc[suc.grammar.isin(["lagrange","fourier"])].groupby(["method","grammar","generation"]).proposed_n_coefficients.mean().max()+3)
    for ax,method in zip(axes.flat,METHODS):
        for family in ["lagrange","fourier"]:
            d=suc[(suc.method==method)&(suc.grammar==family)]
            for prefix,style in [("proposed","o--"),("executed","o-")]:
                means=d.groupby("generation")[prefix+"_n_coefficients"].mean().reindex(gens)
                ax.plot(gens,means,style,color=COLORS[family],lw=2,ms=5,label=f"{family.title()} {prefix}")
        ax.set_xticks(gens);ax.set_ylim(0,ymax);ax.set_title(method);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Lagrange and Fourier coefficient counts by algorithm",fontsize=19,fontweight="bold")
    fig.supylabel("Mean encoded coefficients per waveform")
    axes[1,1].set_xlabel("Generation • gaps = no successful waveforms")
    handles=[plt.Line2D([0],[0],color=COLORS[f],marker="o",linestyle=ls,label=f"{f.title()} {label}") for f in ["lagrange","fourier"] for ls,label in [("--","proposed"),("-","executed")]]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(out/"coefficient_counts_by_algorithm.png",dpi=145);plt.close(fig)

    # Figure 4: physical charging time vs executed complexity, failed targets excluded.
    fig,axes=plt.subplots(1,2,figsize=(13,5.2),layout="constrained")
    for family in GRAMMARS:
        s=suc[suc.grammar==family]
        axes[0].scatter(s.time_min,s.executed_n_segments+rng.uniform(-.075,.075,len(s)),s=29,alpha=.7,color=COLORS[family],label=family)
        axes[1].scatter(s.time_min,s.executed_n_coefficients+rng.uniform(-.13,.13,len(s)),s=29,alpha=.7,color=COLORS[family],label=family)
    for ax,y in zip(axes,["Executed segments","Executed coefficients"]):
        ax.set_xlabel("Time to 80% SOC (min)");ax.set_ylabel(y);ax.grid(alpha=.17);ax.legend(frameon=False)
    axes[0].set_yticks(sorted(suc.executed_n_segments.unique()))
    fig.suptitle("Waveform complexity versus physical charging time",fontsize=19,fontweight="bold")
    fig.savefig(out/"complexity_vs_charging_time.png",dpi=145);plt.close(fig)
    print(summary[["method","generation","successes","mean_time_min","mean_gross_mAh","proposed_n_segments","executed_n_I","executed_n_V"]].round(3).to_string(index=False))
    print(suc[suc.grammar.isin(["lagrange","fourier"])].groupby(["grammar","generation"])[["proposed_n_coefficients","executed_n_coefficients","executed_mean_lagrange_effective_degree","executed_mean_fourier_active_harmonic_pairs","executed_mean_fourier_phase_span"]].mean().round(3).to_string())

if __name__=="__main__":main()
