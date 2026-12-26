"""Direct-trajectory outcome, operator, Pareto and complexity diagnostics."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reporting import (save_json,records_frame,pareto_indices,hypervolume_2d,read_jsonl,_write_csv,
                       plot_protocol_trace,plot_program_comparison,representative_records,plot_latent,
                       plot_candidate_distributions,plot_truncation_diagnostics)
from direct_space import complexity,intensity,segment_value
RISKS={"gross_mAh":"Gross lithium deposition (mAh)","peak_mAh":"Peak metallic lithium (mAh)",
       "dead_mAh":"Dead lithium (mAh)","exposure_mAh_min":"Plating exposure (mAh min)"}
COLORS=["#64748b","#d97706","#2563eb","#059669","#9635ad","#db2777","#0891b2","#7c3aed"]
def save(fig,folder,name):
    path=Path(folder)/name;fig.tight_layout();fig.savefig(path,dpi=145,bbox_inches="tight");plt.close(fig);return path

def initial_gallery(entries,seed,c,root):
    root=Path(root);folder=root/"figures";folder.mkdir(parents=True,exist_ok=True)
    cols=4;rows=int(np.ceil(len(entries)/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(14,2.25*rows),sharex=True,sharey=True,squeeze=False)
    for i,ax in enumerate(axs.flat):
        if i>=len(entries):ax.axis("off");continue
        p,m=entries[i];t=0.
        for b in p["segments"]:
            z=(t+np.asarray(b["t_s"]))/60
            ax.plot(z,intensity(b["mode"],b["values"],c),".-",ms=2,lw=1.15,color="#2563eb" if b["mode"]=="I" else "#16934d")
            t+=b["duration_s"]
        ax.set(title=f"{i:02d} {m['initial_template'].replace('_',' ')} · {m['initial_mode']}",ylim=(-.04,1.04))
        ax.title.set_fontsize(8);ax.grid(alpha=.18)
    fig.supxlabel("Proposed time (min)");fig.supylabel("Normalized charging strength (blue = I, green = V)")
    return save(fig,folder,f"initialization_seed{seed}.png")

def _num(x):return pd.to_numeric(x,errors="coerce")
def _mean(x):
    a=_num(x).dropna();return float(a.mean()) if len(a) else np.nan
def _med(x):
    a=_num(x).dropna();return float(a.median()) if len(a) else np.nan
def _ref(c,metric):return [c["metrics"]["hypervolume_reference"][0],c["metrics"]["hypervolume_reference"][1] if metric=="gross_mAh" else c["metrics"]["risk_references"][metric]]
def _front(d,metric):return d.iloc[pareto_indices(d[["time_min",metric]].to_numpy(float))]
def report_run(root,records,proposals,protocols,c,campaign_history):
    root=Path(root);folder=root/"figures";folder.mkdir(exist_ok=True)
    p=records_frame(records);f=records_frame(campaign_history)
    n=len(p);methods=c["methods"];seeds=c["seeds"]
    _write_csv(root/"evaluations.csv",p.to_dict("records"));_write_csv(root/"campaign_history.csv",f.to_dict("records"));_write_csv(root/"proposals.csv",proposals)
    G=pd.DataFrame(read_jsonl(root/"generations.jsonl"));G.to_csv(root/"generation_summary.csv",index=False)
    cx=[]
    for r in records:
        row={k:r.get(k) for k in ("candidate_id","seed","method","generation","status","target_reached","time_min","gross_mAh","peak_mAh","dead_mAh","exposure_mAh_min")}
        for pref,k in [("proposed","protocol"),("executed","executed_protocol")]:
            row.update({pref+"_"+k2:v for k2,v in complexity(r[k],c).items()})
        cx.append(row)
    C=pd.DataFrame(cx);C.to_csv(root/"waveform_complexity.csv",index=False)
    cols=[k for k in C if k.startswith(("executed_","proposed_"))]
    f=f.merge(C[["candidate_id",*cols]],on="candidate_id",how="left",validate="many_to_one")
    p=p.merge(C[["candidate_id",*cols]],on="candidate_id",how="left",validate="one_to_one")
    fields=["time_min",*RISKS,*cols];summaries=[];genrows=[];frontrows=[];budget=[]
    for (m,seed),d in f.groupby(["method","seed"],sort=False):
        success=d[d.target_reached];new=d[d.generation>0];ns=new[new.target_reached]
        sr=dict(method=m,seed=int(seed),preference_lambda=float(d.preference_lambda.iloc[0]),records=len(d),new_attempts=len(new),new_successes=len(ns),
                new_completion_rate=len(ns)/len(new) if len(new) else np.nan,targets=len(success),
                best_time_min=success.time_min.min() if len(success) else np.nan,
                lowest_gross_mAh=success.gross_mAh.min() if len(success) else np.nan,
                new_mean_time_min=_mean(ns.time_min),new_mean_gross_mAh=_mean(ns.gross_mAh),
                numerical_failures=int(new.status.eq("numerical_failure").sum()))
        for metric in RISKS:
            sr["hypervolume_"+metric]=hypervolume_2d(success[["time_min",metric]].to_numpy(float),_ref(c,metric))
            a=_front(success,metric)
            for _,r in a.iterrows():frontrows.append(dict(r.to_dict(),pareto_metric=metric,front_scope="method_seed"))
            for t in [20,30,40,60,90,180]:
                x=success[success.time_min<=t][metric].dropna()
                budget.append(dict(method=m,seed=seed,time_budget_min=t,risk_metric=metric,best_damage=x.min() if len(x) else np.nan,attained=bool(len(x))))
        summaries.append(sr)
        for g,a in d.groupby("generation"):
            good=a[a.target_reached]
            gr=dict(method=m,seed=int(seed),generation=int(g),attempts=len(a),successes=len(good),completion_rate=len(good)/len(a))
            for v in fields:
                gr[v+"_mean"]=_mean(good[v]);gr[v+"_median"]=_med(good[v])
                if v in cols:gr[v+"_mean_all"]=_mean(a[v])
            genrows.append(gr)
    for metric in RISKS:
        for _,r in _front(p[p.target_reached],metric).iterrows():frontrows.append(dict(r.to_dict(),pareto_metric=metric,front_scope="physical_union"))
    _write_csv(root/"pareto_protocols.csv",frontrows);pd.DataFrame(budget).to_csv(root/"time_budget_attainment.csv",index=False)
    A=pd.DataFrame(summaries);A.to_csv(root/"algorithm_summary.csv",index=False)
    gen=pd.DataFrame(genrows);gen.to_csv(root/"generation_metrics.csv",index=False)
    # Distinct physical anchor evaluations only.
    anc=p[p.generation==0];a_cols=["candidate_id","seed","initial_template","initial_mode","status","target_reached","time_min",*RISKS,"elapsed_s","final_soc",*cols]
    anc[a_cols].to_csv(root/"initialization_metrics.csv",index=False)
    ini=anc.groupby(["initial_template","initial_mode"]).agg(attempts=("candidate_id","count"),successes=("target_reached","sum")).reset_index()
    ini["completion_rate"]=ini.successes/ini.attempts;ini.to_csv(root/"initialization_summary.csv",index=False)
    # All requests and realized operators logged, selected count separated.
    operators={}
    for r in proposals:
        k=(r["method"],r["seed"],r.get("requested_operator",r["operator"]),r["operator"])
        x=operators.setdefault(k,[0,0,0]);x[0]+=1;x[1]+=int(bool(r["selected"]));x[2]+=int(bool(r.get("fallback_reason")))
    O=pd.DataFrame([dict(method=k[0],seed=k[1],requested_operator=k[2],actual_operator=k[3],proposals=a,selected=b,fallbacks=d) for k,(a,b,d) in operators.items()])
    O.to_csv(root/"operator_counts.csv",index=False)
    p[[k for k in p.columns if k not in {"protocol","executed_protocol","step_records","initial_reference_protocol","window_flags","flow_actions"}]].to_csv(root/"physics_metrics.csv",index=False)
    # Figures: four independent Pareto views.
    figs=[]
    fig,axs=plt.subplots(2,2,figsize=(12,9))
    for ax,(metric,label) in zip(axs.flat,RISKS.items()):
        for m,color in zip(methods,COLORS):
            d=f[(f.method==m)&f.target_reached];d=d.drop_duplicates("candidate_id")
            ax.scatter(d.time_min,d[metric],s=13,alpha=.18,color=color)
            a=_front(d,metric).sort_values("time_min")
            ax.plot(a.time_min,a[metric],".-",lw=1.5,color=color,label=m)
        a=_front(p[p.target_reached],metric).sort_values("time_min")
        ax.plot(a.time_min,a[metric],"k--",lw=1.2,label="Physical union")
        ax.set(xlabel="Time to 80% SOC (min)",ylabel=label,yscale="symlog");ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7,ncol=2);fig.suptitle("Direct sampled trajectory: observed Pareto fronts")
    figs.append(save(fig,folder,"pareto_fronts.png"))
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,(metric,label) in zip(axs.flat,RISKS.items()):
        for m,color in zip(methods,COLORS):
            d=G[G.method==m];a=d.groupby("generation")["hypervolume_gross" if metric=="gross_mAh" else "hypervolume_"+metric].agg(["mean","min","max"])
            ax.plot(a.index,a["mean"],".-",color=color,label=m);ax.fill_between(a.index,a["min"],a["max"],alpha=.15,color=color)
        ax.set(xlabel="Generation",ylabel="Normalized HV",title=label);ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7,ncol=2);figs.append(save(fig,folder,"hypervolume_by_generation.png"))
    for metric,label in [("time_min","Charging time (min)"),*RISKS.items(),("executed_control_points","Executed direct sample points"),("executed_mode_blocks","Executed control blocks"),("executed_TV_I_A","Executed current command TV (A)"),("executed_TV_V_V","Executed voltage command TV (V)"),("executed_extrema","Executed command extrema")]:
        fig,axs=plt.subplots(int(np.ceil(len(methods)/2)),2,figsize=(12,3.2*int(np.ceil(len(methods)/2))),sharex=True,squeeze=False)
        for ax,m,color in zip(axs.flat,methods,COLORS):
            d=f[(f.method==m)&f.target_reached]
            for g,a in d.groupby("generation"):
                v=_num(a[metric]).dropna().to_numpy()
                if len(v)>2 and np.ptp(v)>1e-12:
                    parts=ax.violinplot(v,positions=[g],widths=.7,showextrema=False)
                    for body in parts["bodies"]:body.set_facecolor(color);body.set_alpha(.35)
                ax.scatter(np.full(len(v),g),v,s=12,color=color,alpha=.45)
            a=d.groupby("generation")[metric].mean();ax.plot(a.index,a,".-",color=color)
            ax.set(title=m,xlabel="Generation",ylabel=label);ax.grid(alpha=.2)
        fig.suptitle("Successful waveforms only; initial shared population shown at generation 0")
        figs.append(save(fig,folder,metric+"_by_generation.png"))
    fig,ax=plt.subplots(figsize=(8,4))
    for m,color in zip(methods,COLORS):
        a=gen[gen.method==m].groupby("generation").completion_rate.mean()
        ax.plot(a.index,a,".-",label=m,color=color)
    ax.set(xlabel="Generation",ylabel="Completion fraction",ylim=(-.02,1.02));ax.legend();ax.grid(alpha=.2)
    figs.append(save(fig,folder,"completion_by_generation.png"))
    fig,ax=plt.subplots(figsize=(10,7))
    oo=O[O.method.str.contains("GA|GFlowNet")].groupby("requested_operator")[["proposals","selected"]].sum()
    if len(oo):oo.sort_values("proposals").plot.barh(ax=ax)
    ax.set(xlabel="Number of candidates",ylabel="Requested direct operator",title="Proposed and physically selected operations")
    figs.append(save(fig,folder,"operator_coverage.png"))
    figs.extend([plot_candidate_distributions(proposals,folder),plot_latent(proposals,folder),plot_truncation_diagnostics(p,folder)])
    rep=representative_records(f);_write_csv(root/"representative_protocols.csv",rep)
    for r in rep:
        for fn in [plot_protocol_trace(root,r,c),plot_program_comparison(root,r,c)]:
            if fn:figs.append(fn)
    # New gallery: 10 reproducibly sampled distinct physical trajectories per risk front.
    sample_rows=[]
    for metric in RISKS:
        front=_front(p[p.target_reached],metric).drop_duplicates("candidate_id")
        if front.empty:continue
        a=front.sample(n=min(10,len(front)),replace=False,random_state=42).sort_values("time_min")
        for k,(_,r) in enumerate(a.iterrows(),1):
            sample_rows.append(dict(pareto_metric=metric,gallery_index=k,candidate_id=r.candidate_id,method=r.method,
                                    seed=r.seed,generation=r.generation,time_min=r.time_min,risk_value=r[metric],trace_path=r.trace_path))
        fig,axs=plt.subplots(int(np.ceil(len(a)/2)),2,figsize=(13,2.8*int(np.ceil(len(a)/2))+1.5),squeeze=False)
        for ax in axs.flat:ax.set_visible(False)
        # Shared scales within this gallery, but exact physical time per panel.
        traces=[np.load(root/r.trace_path) for _,r in a.iterrows()]
        vmin=min(float(np.min(z["V_V"])) for z in traces);vmax=max(float(np.max(z["V_V"])) for z in traces)
        imin=min(0.,min(float(np.min(-z["I_A"])) for z in traces));imax=max(float(np.max(-z["I_A"])) for z in traces)
        for k,(ax,(_,r),z) in enumerate(zip(axs.flat,a.iterrows(),traces),1):
            ax.set_visible(True);t=z["t_s"]/60;mode=z["mode"]
            other=ax.twinx();ax.plot(t,z["V_V"],color="#16826c",lw=1.5);other.plot(t,-z["I_A"],color="#2458a6",lw=1.5)
            starts=np.r_[0,np.flatnonzero(np.diff(mode)!=0)+1];ends=np.r_[starts[1:],len(t)-1]
            for j,end in zip(starts,ends):ax.axvspan(t[j],t[end],color="#bce8c8" if mode[j] else "#b9d8f6",alpha=.20,lw=0)
            ax.set(xlabel="Elapsed time (min)",ylabel="Voltage (V)",xlim=(0,t[-1]*1.01),ylim=(vmin-.05,vmax+.05))
            other.set(ylabel="Charging current (A)",ylim=(imin-.04*max(imax-imin,1),imax+.04*max(imax-imin,1)))
            ax.tick_params(axis="y",colors="#16826c");other.tick_params(axis="y",colors="#2458a6")
            ax.set_title(f"{k:02d} {r.method}, seed {r.seed}, gen {r.generation} | {r.time_min:.2f} min | {r[metric]:.3g}",fontsize=9)
            z.close()
        fig.suptitle(f"Pooled physical time–{RISKS[metric]} front: {len(a)} of {len(front)} candidates (seed 42)\nGreen voltage; blue charging current (−I); background green V-control, blue I-control. Each trace stops at 80% SOC.",fontsize=11)
        figs.append(save(fig,folder,f"pareto_gallery_{metric}.png"))
    pd.DataFrame(sample_rows).to_csv(root/"pareto_gallery_samples.csv",index=False)
    # Failed survival, TB training, and the physical distribution of reconstruction locations.
    G[["method","seed","generation","failed_cohort_count","failed_retained_count","active_failed_parents","failed_retained_ids"]].to_csv(root/"failed_retention.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4.2))
    for m,color in zip(methods,COLORS):
        gg=G[G.method==m].groupby("generation")
        axs[0].plot(gg["failed_cohort_count"].sum(),".-",color=color,label=m);axs[1].plot(gg["failed_retained_count"].sum(),".-",color=color)
    axs[0].set(title="Failed physical attempts",xlabel="Generation",ylabel="Count across seeds");axs[1].set(title="Failed waveforms retained (ceil(20%))",xlabel="Generation",ylabel="Count across seeds");axs[0].legend(fontsize=7,ncol=2)
    figs.append(save(fig,folder,"failed_retention.png"))
    flow_rows=[];loc_counts={}
    for _,r in G.iterrows():
        fd=r.get("flow_diagnostics")
        if isinstance(fd,dict) and r.get("flow_active"):
            flow_rows.append(dict(method=r.method,seed=r.seed,generation=r.generation,**{k:v for k,v in fd.items() if isinstance(v,(float,int))}))
    FD=pd.DataFrame(flow_rows);FD.to_csv(root/"flow_training_metrics.csv",index=False)
    if len(FD):
        fig,axs=plt.subplots(1,2,figsize=(12,4))
        for m,color in zip(methods,COLORS):
            d=FD[FD.method==m]
            if len(d):
                q=d.groupby("generation");axs[0].plot(q.tb_loss.mean(),".-",label=m,color=color);axs[1].plot(q.catalogue_size.mean(),".-",label=m,color=color)
        axs[0].set(title="Trajectory-balance replay loss",xlabel="Generation",ylabel="Mean squared residual",yscale="symlog");axs[1].set(title="Frozen adaptive layout catalogue",xlabel="Generation",ylabel="Number of unique layouts");axs[0].legend(fontsize=7)
        figs.append(save(fig,folder,"flow_training.png"))
    for r in proposals:
        if str(r.get("operator","")).startswith("flow_"):
            counts=np.bincount(np.minimum(19,np.floor(20*np.asarray(r.get("flow_regenerated_times_normalized",[]),float)).astype(int)),minlength=20)
            for j,num_samples in enumerate(counts):
                if num_samples:
                    key=(r["method"],r["seed"],r["generation"],r["operator"],bool(r["selected"]),j)
                    loc_counts[key]=loc_counts.get(key,0)+int(num_samples)
    L=pd.DataFrame([dict(method=k[0],seed=k[1],generation=k[2],operator=k[3],selected=k[4],time_bin=k[5],regenerated_samples=n) for k,n in loc_counts.items()])
    if len(L):
        L.to_csv(root/"flow_reconstruction_locations.csv",index=False)
        fig,axs=plt.subplots(2,2,figsize=(12,7),sharex=True,squeeze=False)
        for ax,m in zip(axs.flat,[m for m in methods if "GFlowNet" in m]):
            d=L[(L.method==m)&(L.operator!="flow_global")]
            for op,col in [("flow_local","#059669"),("flow_large","#d97706")]:
                a=d[d.operator==op].groupby("time_bin").regenerated_samples.sum().reindex(range(20),fill_value=0).to_numpy()
                if a.sum():ax.stairs(a/a.sum()*20,np.linspace(0,1,21),label=op,color=col)
            ax.set(title=m,xlabel="Normalized time in proposed waveform",ylabel="Reconstruction density");ax.legend(fontsize=8)
        figs.append(save(fig,folder,"flow_reconstruction_locations.png"))
    physical_front=_front(p[p.target_reached],"gross_mAh")
    union={}
    for metric in RISKS:union[metric]=hypervolume_2d(p.loc[p.target_reached,["time_min",metric]].to_numpy(float),_ref(c,metric))
    summary=dict(actual_simulator_attempts=n,initial_attempts=len(anc),initial_successes=int(anc.target_reached.sum()),
                 new_attempts=int((p.generation>0).sum()),target_reaching_records=int(p.target_reached.sum()),
                 status_counts=p.status.value_counts().to_dict(),proposal_records=len(proposals),
                 logical_campaign_records=len(f),campaigns=summaries,union_hypervolumes=union,
                 gross_union_front_points=len(physical_front),figures=[str(x.relative_to(root)) for x in figs if x])
    save_json(root/"summary.json",summary)
    lines=["# Direct sampled waveform evolution — execution report","",
           f"Physical attempts: {n}. Initial shared anchors: {len(anc)} ({summary['initial_successes']} target-reaching). Target-reaching total: {summary['target_reaching_records']}.",
           "Only target-reaching attempts enter the four independent time–damage fronts. The initial population is shared, not physically repeated. Generation plots use newly evaluated cohorts; initial anchors appear logically in each method panel.",
           "The realized prefix terminates at the calibrated 80% SOC event and includes the exact off-grid endpoint. Command values and block modes are evolved directly; the simulator linearly interpolates within each same-mode block.",
           "V2 retains ceil(20% of each failed cohort) as active parents; all failed evaluations remain in the surrogate and physical ledger. GFlowNet uses grouped multiscale masks and local/large reconstruction; lambda variants use matched physical budgets.",
           "Selected candidate budgets are matched by method. Short LIGHT results are descriptive; they do not establish an algorithm ranking or experimental safety.","",
           "## Figures"]
    lines += [f"- [{x.stem}]({x.relative_to(root)})" for x in figs if x]
    lines += ["","## Data","- [Method/seed summary](algorithm_summary.csv)","- [Generation metrics](generation_metrics.csv)","- [Waveform complexity](waveform_complexity.csv)","- [Initialization](initialization_metrics.csv)","- [Operator coverage](operator_counts.csv)","- [Pareto memberships](pareto_protocols.csv)","- [Physics](physics_metrics.csv)","- [Budget attainment](time_budget_attainment.csv)"]
    (root/"report.md").write_text("\n".join(lines))
    return summary
