"""Generation-specific physical outcomes and proposed/executed grammar complexity.

Uses the physical evaluation ledger, not unselected proposals or cumulative
campaign histories. Only generation-zero family encodings come from logical
histories. No additional evaluations. All figures and tables are saved before
the run's final manifest and GitHub publication.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grammar import mode_bounds, segment_value

COLORS = {"hold":"#2563eb", "ramp":"#059669", "lagrange":"#9333ea", "fourier":"#d97706"}
IC, VC = "#2563eb", "#16a34a"
METRICS = {
    "time_min":"Charging time to target (min)",
    "gross_mAh":"Gross lithium deposition (mAh)",
    "peak_mAh":"Peak metallic lithium (mAh)",
    "dead_mAh":"New dead lithium (mAh)",
    "exposure_mAh_min":"Plating exposure (mAh min)",
}

def _decode(p):
    if isinstance(p, str):
        p = json.loads(p)
    return p if isinstance(p, dict) else {"grammar":"unknown","segments":[]}

def _program_metrics(p, cfg):
    p=_decode(p); family=p.get("grammar"); segs=p.get("segments",[])
    degrees, harmonics, phases = [], [], []
    for s in segs:
        c=np.asarray(s["coeff"],float)
        span=float(np.ptp(mode_bounds(s["mode"],cfg)))
        tol=.01*span
        if family=="lagrange":
            # Lowest least-squares polynomial degree with max sampled local
            # command error <=1% of this mode's configured proposal span.
            x=np.linspace(0,1,129); y=segment_value(s,family,x)
            effective=next((k for k in range(len(c)) if
                np.max(np.abs(y-np.polynomial.polynomial.polyval(x,np.polynomial.polynomial.polyfit(x,y,k))))<=tol+1e-12),len(c)-1)
            degrees.append(effective)
        elif family=="fourier":
            # Amplitudes of native Fourier pairs, not number of oscillations
            # actually traversed. Phase span is recorded independently.
            harmonics.append(int(np.sum(np.hypot(c[2::2],c[3::2])>tol)))
            a,b=s.get("phase",[0.,1.]); phases.append(float(b-a))
    def avg(x): return float(np.mean(x)) if x else np.nan
    return {"n_I":sum(s["mode"]=="I" for s in segs),
            "n_V":sum(s["mode"]=="V" for s in segs),"n_segments":len(segs),
            "n_coefficients":sum(len(s["coeff"]) for s in segs),
            "mode_switches":sum(u["mode"]!=v["mode"] for u,v in zip(segs,segs[1:])),
            "mean_lagrange_effective_degree":avg(degrees),
            "mean_fourier_active_harmonic_pairs":avg(harmonics),
            "mean_fourier_phase_span":avg(phases)}

def _enrich(frame,cfg):
    out=frame.copy()
    for prefix,key in [("proposed","protocol"),("executed","executed_protocol")]:
        values=out[key] if key in out else [{} for _ in range(len(out))]
        m=pd.DataFrame([_program_metrics(p,cfg) for p in values],index=out.index).add_prefix(prefix+"_")
        out=pd.concat([out,m],axis=1)
    return out

def _mean(s):
    s=pd.to_numeric(s,errors="coerce"); s=s[np.isfinite(s)]
    return float(s.mean()) if len(s) else np.nan

def _metrics_columns(frame):
    return [c for c in frame if c.startswith(("proposed_","executed_")) and c!="executed_protocol" and c!="proposed_protocol"]

def _cohort(physical, logical_initial, family,method,generation,seed=None):
    if generation==0:
        # Pooled plots show the shared physical anchors ONCE per method;
        # within-family plots use the exact family-reencoded anchors only.
        if family=="all":
            d=physical[physical.generation==0]
        else:
            d=logical_initial[(logical_initial.grammar==family)&(logical_initial.method==method)]
    else:
        d=physical[(physical.generation==generation)&(physical.method==method)]
        if family!="all": d=d[d.grammar==family]
    if seed is not None: d=d[d.seed==seed]
    return d

def _summarize(d, family, method, generation, seed, cols):
    success=d[d.target_reached]
    out={"grammar":family,"method":method,"generation":generation,"seed":seed,
         "attempts":len(d),"successes":len(success),
         "completion_rate":len(success)/len(d) if len(d) else np.nan}
    for m in METRICS:
        x=pd.to_numeric(success[m],errors="coerce"); x=x[np.isfinite(x)]
        out.update({m+"_n":len(x),m+"_mean":float(x.mean()) if len(x) else np.nan,
                    m+"_median":float(x.median()) if len(x) else np.nan,
                    m+"_q25":float(x.quantile(.25)) if len(x) else np.nan,
                    m+"_q75":float(x.quantile(.75)) if len(x) else np.nan,
                    m+"_min":float(x.min()) if len(x) else np.nan})
    # Primary complexity comparison is paired on identical successful candidates.
    # Also export unconditional selected-cohort means to make selection bias visible.
    for c in cols:
        out[c+"_mean_success"]=_mean(success[c]) if len(success) else np.nan
        out[c+"_mean_all_selected"]=_mean(d[c]) if len(d) else np.nan
    return out

def _new_figure(n, generations, title, ylabel):
    cols=min(n,3); rows=(n+cols-1)//cols
    width=max(12, min(21,cols*(5.3 if generations[-1]>8 else 4.6)))
    fig,axs=plt.subplots(rows,cols,figsize=(width,3.6*rows+.9),squeeze=False,sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.89,bottom=.14,wspace=.17,hspace=.34)
    for ax in axs.flat[n:]: ax.set_visible(False)
    fig.suptitle(title,fontsize=17,fontweight="bold")
    fig.supylabel(ylabel,x=.018,fontsize=11)
    return fig,axs.flat

def _format_ax(ax, method, gens, initial=True):
    ax.set_title(method,fontweight="bold",fontsize=12)
    step=max(1,int(np.ceil(max(gens)/10)))
    ticks=[g for g in gens if g==0 or g%step==0 or g==gens[-1]]
    ax.set_xticks(ticks,["Init" if x==0 and initial else str(x) for x in ticks])
    ax.set_xlim(min(gens)-.5,max(gens)+.5)
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="both",labelsize=8)

def _save(fig,path):
    fig.savefig(path,dpi=125,facecolor="white")
    plt.close(fig);return path

def _violin(cohorts,scope,methods,gens,metric,out):
    fig,axes=_new_figure(len(methods),gens,f"{scope.title()}: {METRICS[metric]} by generation",METRICS[metric])
    rng=np.random.default_rng(802)
    # Share a y scale across methods within a scope. No clipping of outliers.
    ys=np.concatenate([pd.to_numeric(d.loc[d.target_reached,metric],errors="coerce").to_numpy(float)
                       for (f,_,_),d in cohorts.items() if f==scope])
    ys=ys[np.isfinite(ys)]
    upper=max(float(ys.max())*1.11,1e-9) if len(ys) else 1.
    for ax,method in zip(axes,methods):
        means=[]
        for g in gens:
            d=cohorts[scope,method,g]; s=d[d.target_reached]
            x=pd.to_numeric(s[metric],errors="coerce"); mask=np.isfinite(x)
            s=s.loc[mask]; y=x[mask].to_numpy(float)
            means.append(np.mean(y) if len(y) else np.nan)
            if len(y)>=3 and np.ptp(y)>max(1e-12,1e-10*np.max(np.abs(y))):
                v=ax.violinplot(y,positions=[g],widths=.75,showextrema=False)
                for b in v["bodies"]:
                    b.set_facecolor("#a3b9d5");b.set_edgecolor("#54769d");b.set_alpha(.5)
            if len(y):
                color=["#64748b" if g==0 else COLORS.get(f,"#64748b") for f in s.grammar]
                ax.scatter(g+rng.uniform(-.16,.16,len(y)),y,c=color,s=13 if len(gens)>9 else 23,alpha=.65,zorder=4,linewidths=0)
            if len(gens)<=6:
                ax.text(g,.022*upper,f"{len(s)}/{len(d)}",ha="center",va="bottom",fontsize=8,color="#475569")
        ax.plot(gens,means,"o-",color="#172b4d",ms=3.3,lw=1.5,zorder=5)
        _format_ax(ax,method,gens)
        ax.set_ylim(-.045*upper,upper)
        if not np.any(np.isfinite(means)): ax.text(.5,.5,"No target-reaching observations",transform=ax.transAxes,ha="center",fontsize=10)
    handles=[Line2D([0],[0],marker="o",linestyle="none",color=c,label=g,markersize=5) for g,c in COLORS.items()]
    handles += [Line2D([0],[0],marker="o",color="#172b4d",label="Mean",markersize=4)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.022),ncol=5,frameon=False,fontsize=9)
    fig.text(.5,.077,"Generation · newly evaluated successful waveforms; shared anchors at Init"+(" · labels: valid/attempted" if len(gens)<=6 else " · counts in CSV"),ha="center",fontsize=9)
    return _save(fig,out)

def _segments(summary,scope,methods,gens,out):
    data=summary[summary.grammar==scope]
    fig,axes=_new_figure(len(methods),gens,f"{scope.title()}: proposed vs executed segments","Mean segments per successful waveform")
    max_y=max(1.,float(data.proposed_n_segments_mean_success.max(skipna=True))) if len(data) and data.proposed_n_segments_mean_success.notna().any() else 1.
    for ax,method in zip(axes,methods):
        d=data[data.method==method].set_index("generation").reindex(gens)
        i=d.executed_n_I_mean_success.to_numpy(float); v=d.executed_n_V_mean_success.to_numpy(float)
        ax.bar(gens,i,color=IC,width=.68);ax.bar(gens,v,bottom=i,color=VC,width=.68)
        ax.plot(gens,d.proposed_n_segments_mean_success,"o--",color="#334155",ms=3.2,lw=1.5)
        _format_ax(ax,method,gens);ax.set_ylim(0,max_y*1.18)
    fig.legend(handles=[Patch(facecolor=IC,label="Executed I segments"),Patch(facecolor=VC,label="Executed V segments"),Line2D([0],[0],marker="o",ls="--",color="#334155",label="Proposed total")],loc="lower center",bbox_to_anchor=(.5,.022),ncol=3,frameon=False,fontsize=10)
    fig.text(.5,.077,"Generation · paired comparison using the same successful waveforms",ha="center",fontsize=9)
    return _save(fig,out)

def _segment_distributions(cohorts,scope,methods,gens,max_segments,out):
    """Discrete distributions, conditional on reaching target; no-success columns masked."""
    n=len(methods); fig,axs=plt.subplots(2,n,figsize=(max(13,n*2.9),6.6),squeeze=False,sharey=True)
    fig.subplots_adjust(left=.07,right=.93,top=.87,bottom=.18,wspace=.16,hspace=.28)
    image=None
    for j,method in enumerate(methods):
        for i,(c,lab) in enumerate([("executed_n_I","Current segments"),("executed_n_V","Voltage segments")]):
            ax=axs[i,j]
            matrix=np.full((max_segments+1,len(gens)),np.nan)
            for k,g in enumerate(gens):
                d=cohorts[scope,method,g]
                counts=d.loc[d.target_reached,c].to_numpy(int)
                if len(counts):
                    matrix[:,k]=np.bincount(counts,minlength=max_segments+1)[:max_segments+1]/len(counts)
            cmap=plt.get_cmap("Blues").copy();cmap.set_bad("#d1d5db")
            image=ax.imshow(np.ma.masked_invalid(matrix),origin="lower",aspect="auto",vmin=0,vmax=1,cmap=cmap,interpolation="nearest")
            if i==0:ax.set_title(method,fontsize=10,fontweight="bold")
            if j==0:ax.set_ylabel(lab)
            step=max(1,int(np.ceil(max(gens)/5))); ticks=[k for k,g in enumerate(gens) if g==0 or g%step==0 or g==gens[-1]]
            ax.set_xticks(ticks,["I" if gens[k]==0 else str(gens[k]) for k in ticks],fontsize=7)
            ax.set_yticks(range(max_segments+1));ax.tick_params(axis="y",labelsize=7)
    cb=fig.colorbar(image,ax=axs.ravel().tolist(),location="right",fraction=.025,pad=.018)
    cb.set_label("Fraction of successful waveforms")
    fig.suptitle(f"{scope.title()}: executed segment-count distributions",fontsize=16,fontweight="bold")
    fig.text(.5,.10,"Generation (I = shared initial anchors); gray columns = no successful waveforms",ha="center",fontsize=9)
    return _save(fig,out)

def _success(summary,scopes,methods,gens,out):
    fig,axes=_new_figure(len(scopes),gens,"Charging completion rate across generation and grammar","Successful physical evaluations (%)")
    cmap=plt.get_cmap("tab10")
    for ax,scope in zip(axes,scopes):
        for j,m in enumerate(methods):
            d=summary[(summary.grammar==scope)&(summary.method==m)].set_index("generation").reindex(gens)
            ax.plot(gens,100*d.completion_rate,"o-",label=m,color=cmap(j),ms=3.5,lw=1.5)
        _format_ax(ax,scope.title(),gens);ax.set_ylim(-3,103)
    fig.legend(handles=[Line2D([0],[0],color=cmap(j),marker="o",label=m,markersize=4) for j,m in enumerate(methods)],loc="lower center",bbox_to_anchor=(.5,.022),ncol=min(6,len(methods)),frameon=False,fontsize=9)
    fig.text(.5,.077,"Generation · successes / selected physical attempts, pooled over seeds",ha="center",fontsize=9)
    return _save(fig,out)

def _coefficients(summary,methods,gens,scope,out,active=False):
    # Pooled in a single method panel format per family, with gap on no success.
    data=summary[summary.grammar==scope]
    name="mean_lagrange_effective_degree" if scope=="lagrange" else "mean_fourier_active_harmonic_pairs"
    suffix=name if active else "n_coefficients"
    ylabel=("Estimated effective degree / segment" if scope=="lagrange" else "Active native harmonic pairs / segment") if active else "Mean encoded coefficients / waveform"
    fig,axes=_new_figure(len(methods),gens,f"{scope.title()}: "+("shape complexity (1% amplitude tolerance)" if active else "encoded coefficient count"),ylabel)
    for ax,method in zip(axes,methods):
        d=data[data.method==method].set_index("generation").reindex(gens)
        for p,ls,c in [("proposed","o--","#64748b"),("executed","o-",COLORS[scope])]:
            ax.plot(gens,d[p+"_"+suffix+"_mean_success"],ls,color=c,ms=3.5,lw=1.5)
        _format_ax(ax,method,gens)
    fig.legend(handles=[Line2D([0],[0],marker="o",ls="--",color="#64748b",label="Proposed"),Line2D([0],[0],marker="o",color=COLORS[scope],label="Executed")],loc="lower center",bbox_to_anchor=(.5,.022),ncol=2,frameon=False,fontsize=10)
    fig.text(.5,.077,"Generation · assigned physical anchors at Init; gaps = no successful waveforms",ha="center",fontsize=9)
    return _save(fig,out)

def _scatter(physical,methods,metric,out):
    data=physical[(physical.generation>0)&physical.target_reached]
    # Rows are segments and coefficient counts; columns are algorithm.
    n=len(methods); fig,axs=plt.subplots(2,n,figsize=(max(12,n*2.85),7.0),squeeze=False,sharex="row",sharey="row")
    fig.subplots_adjust(left=.065,right=.99,top=.86,bottom=.15,wspace=.13,hspace=.33)
    rng=np.random.default_rng(431)
    for j,m in enumerate(methods):
        for i,c in enumerate(["executed_n_segments","executed_n_coefficients"]):
            ax=axs[i,j]; d=data[data.method==m]
            for f,color in COLORS.items():
                q=d[d.grammar==f]; x=q[metric].to_numpy(float); y=q[c].to_numpy(float)
                valid=np.isfinite(x)&np.isfinite(y)
                ax.scatter(x[valid],y[valid]+rng.uniform(-.07,.07,valid.sum()),color=color,s=11,alpha=.6,linewidths=0)
            if i==0:ax.set_title(m,fontsize=10,fontweight="bold")
            ax.grid(alpha=.16);ax.tick_params(labelsize=7);ax.spines[["top","right"]].set_visible(False)
    axs[0,0].set_ylabel("Executed segments");axs[1,0].set_ylabel("Executed coefficients")
    fig.suptitle(f"Executed complexity versus {METRICS[metric].lower()}",fontsize=16,fontweight="bold")
    fig.text(.5,.085,METRICS[metric]+" · newly selected successes only; small vertical jitter for overlap",ha="center",fontsize=9)
    fig.legend(handles=[Line2D([0],[0],marker="o",linestyle="none",color=c,label=f) for f,c in COLORS.items()],loc="lower center",bbox_to_anchor=(.5,.025),ncol=4,frameon=False,fontsize=9)
    return _save(fig,out)

def generate_generation_analysis(run_dir, physical_frame, campaign_frame, cfg):
    """Write all generation distributions and complexity data/figures."""
    run_dir=Path(run_dir); folder=run_dir/"figures"/"generation_analysis";folder.mkdir(parents=True,exist_ok=True)
    physical=_enrich(physical_frame,cfg)
    if not physical.candidate_id.is_unique: raise ValueError("Physical ledger has duplicate candidate IDs")
    init=_enrich(campaign_frame[campaign_frame.generation==0].copy(),cfg)
    methods=list(cfg["methods"]);families=list(cfg["grammars"]);scopes=["all"]+families
    gens=list(range(1+int(cfg["search"]["generations"])))
    cols=_metrics_columns(physical)
    # Same selected physical cohort for all metrics; family anchors from logical encodings.
    cohorts={(scope,m,g):_cohort(physical,init,scope,m,g) for scope in scopes for m in methods for g in gens}
    rows=[]; seedrows=[]
    for (f,m,g),d in cohorts.items():
        rows.append(_summarize(d,f,m,g,"all",cols))
        for seed in cfg["seeds"]:seedrows.append(_summarize(d[d.seed==seed],f,m,g,seed,cols))
    summary=pd.DataFrame(rows);summary.to_csv(run_dir/"generation_metrics.csv",index=False)
    if seedrows:pd.DataFrame(seedrows).to_csv(run_dir/"generation_metrics_by_seed.csv",index=False)
    keys=["candidate_id","seed","method","grammar","generation","target_reached","status"]+list(METRICS)+cols
    physical[keys].to_csv(run_dir/"waveform_complexity.csv",index=False)
    init[keys].to_csv(run_dir/"initial_grammar_complexity.csv",index=False)
    metadata={"physical_records":len(physical),"unique_physical_candidates":int(physical.candidate_id.nunique()),
              "logical_initial_rows":len(init),"grammar_scopes":scopes,"methods":methods,"generations":gens,
              "lagrange_degree":cfg["grammar"]["lagrange_degree"],"fourier_harmonics":cfg["grammar"]["fourier_harmonics"],
              "shape_tolerance_fraction":.01,"successful_cohorts":"Generation-specific selected target-reaching physical cases, not cumulative archive.",
              "initial":"Pooled charts count each physical anchor once in each method panel; family plots use their assigned anchor group, exactly encoded when shared. Hold staircase anchors are independently simulated in diverse mode.",
              "complexity":"Nominal coefficients exclude durations and phase bounds; effective Lagrange order and active Fourier pairs are diagnostic, not evolvable. Fourier phase span is independent.",
              "failure":"Failed/incomplete cases contribute to attempts and completion denominator, not successful metric distributions; all-selected complexity also provided.",
              "violin":"Individual finite successful observations, violin only for at least three non-identical observations; gaps have no finite results.",
              "complexity_scatter":"Successful new physical evaluations only; slight vertical jitter for visibility.",
              "pooling":"Combined over configured seeds; generation_metrics_by_seed.csv is emitted for every profile."}
    (run_dir/"generation_analysis.json").write_text(json.dumps(metadata,indent=2)+"\n")
    plots=[]
    for scope in scopes:
        for metric in METRICS:
            plots.append(_violin(cohorts,scope,methods,gens,metric,folder/f"{scope}_{metric}_violins.png"))
        plots.append(_segments(summary,scope,methods,gens,folder/f"{scope}_segment_complexity.png"))
        plots.append(_segment_distributions(cohorts,scope,methods,gens,int(cfg["grammar"]["max_segments"]),folder/f"{scope}_segment_distributions.png"))
    plots.append(_success(summary,scopes,methods,gens,folder/"completion_rates.png"))
    for scope in ("lagrange","fourier"):
        if scope in families:
            plots.append(_coefficients(summary,methods,gens,scope,folder/f"{scope}_coefficient_counts.png"))
            plots.append(_coefficients(summary,methods,gens,scope,folder/f"{scope}_active_shape_complexity.png",active=True))
    for metric in METRICS:
        plots.append(_scatter(physical,methods,metric,folder/f"complexity_vs_{metric}.png"))
    return plots
