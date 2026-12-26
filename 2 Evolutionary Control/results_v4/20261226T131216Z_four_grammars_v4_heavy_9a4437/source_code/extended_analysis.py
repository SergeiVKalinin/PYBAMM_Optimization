"""Seed-blocked statistics, empirical attainment, and physics/complexity diagnostics."""
from __future__ import annotations
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from reporting import pareto_indices, hypervolume_2d, read_jsonl, save_json

RISKS={"gross_mAh":"Gross deposition (mAh)","peak_mAh":"Peak plated Li (mAh)",
       "dead_mAh":"New dead Li (mAh)","exposure_mAh_min":"Plating exposure (mAh min)"}
HV={"gross_mAh":"hypervolume_gross",**{k:"hypervolume_"+k for k in RISKS if k!="gross_mAh"}}
PHYS={
 "max_A":"Peak absolute current (A)","max_V":"Peak sampled voltage (V)","min_V":"Minimum sampled voltage (V)",
 "peak_charge_current_A":"Peak charging current (A)","peak_discharge_current_A":"Peak discharge current (A)",
 "rms_current_A":"RMS current (A)","time_above_diagnostic_voltage_s":"Time above diagnostic voltage (s)",
 "time_below_diagnostic_voltage_s":"Time below diagnostic voltage (s)",
 "time_above_diagnostic_current_s":"Time above diagnostic current (s)",
 "fraction_above_diagnostic_voltage":"Fraction above diagnostic voltage",
 "fraction_above_diagnostic_current":"Fraction above diagnostic current",
 "charge_in_Ah":"Charge in (Ah)","charge_out_Ah":"Charge out (Ah)","charge_throughput_Ah":"Charge throughput (Ah)",
 "net_charge_in_Ah":"Net charge in (Ah)","energy_in_Wh":"Input energy (Wh)","energy_out_Wh":"Output energy (Wh)",
 "energy_net_in_Wh":"Net input energy (Wh)","time_current_control_s":"Current control time (s)",
 "time_voltage_control_s":"Voltage control time (s)","current_control_fraction":"Current control fraction",
 "voltage_control_fraction_observed":"Voltage control fraction",
 "current_total_variation_A":"Current response variation (A)","voltage_total_variation_V":"Voltage response variation (V)",
 "gross_current_control_mAh":"Deposition in current control (mAh)","gross_voltage_control_mAh":"Deposition in voltage control (mAh)",
 "fraction_gross_voltage_control":"Deposition fraction in voltage control",
 "net_stripping_proxy_mAh":"Integrated negative net plating rate (mAh)",
 "min_negative_surface_potential_V":"Minimum negative-electrode surface potential (V)",
 "time_negative_surface_potential_below_zero_s":"Time negative surface potential below zero (s)",
 "clipped_voltage_duration_sampled_s":"Sampled clipped-command duration (s)",
 "balance_residual_mAh":"Plating balance residual (mAh)","max_soc_boundary_jump":"Max SOC boundary jump",
 "local_plating_peak_mol_m3":"Peak local plated lithium (mol/m³)",
 "final_plated_mAh":"Final active plated Li (mAh)"}
COLORS=["#64748b","#d97706","#2563eb","#059669","#9333ea","#dc2626"]
KEY=["grammar","method","seed","generation"]

def finite(s):
    a=pd.to_numeric(s,errors="coerce").to_numpy(float); return a[np.isfinite(a)]
def mean(s):
    a=finite(s); return float(np.mean(a)) if len(a) else np.nan
def median(s):
    a=finite(s); return float(np.median(a)) if len(a) else np.nan

def summarize_cohort(d):
    good=d[d.target_reached]; new=len(d); n=len(good)
    valid=good["within_diagnostic_window"].notna()
    within=good["within_diagnostic_window"].eq(True)
    row=dict(new_attempts=new,new_successes=n,new_completion_rate=n/new if new else np.nan,
             numerical_failure_rate=d.status.eq("numerical_failure").mean() if new else np.nan,
             diagnostic_observed_successes=int(valid.sum()),diagnostic_within_successes=int((valid&within).sum()),
             diagnostic_within_fraction_success=float((valid&within).sum()/valid.sum()) if valid.any() else np.nan,
             joint_60min_50mAh_successes=int(((good.time_min<=60)&(good.gross_mAh<=50)).sum()),
             joint_60min_50mAh_rate=float(((good.time_min<=60)&(good.gross_mAh<=50)).sum()/new) if new else np.nan)
    for c in PHYS:
        row[c+"_mean"]=mean(good[c]); row[c+"_median"]=median(good[c]); row[c+"_n"]=len(finite(good[c]))
    return row

def save(fig,folder,name):
    path=folder/name; fig.tight_layout(rect=[0,0.045,1,.95]); fig.savefig(path,dpi=135,bbox_inches="tight",facecolor="white");plt.close(fig);return path

def curve_plot(frame,fields,methods,folder,name,title,x="generation"):
    n=len(fields); ncol=min(n,3); nrow=int(np.ceil(n/ncol))
    fig,axes=plt.subplots(nrow,ncol,figsize=(5*ncol,3.2*nrow+0.8),squeeze=False)
    for ax,(field,label) in zip(axes.flat,fields):
        for method,color in zip(methods,COLORS):
            r=frame[frame.method==method]
            for seed,q in r.groupby("seed"):
                q=q.sort_values(x); ax.plot(q[x],q[field],color=color,alpha=.26,lw=.8)
            if x=="generation":
                grp=r.groupby("generation")[field]; a=grp.agg(["mean","min","max"]).reset_index()
                ax.plot(a.generation,a["mean"],color=color,lw=1.8,label=method)
                ax.fill_between(a.generation,a["min"],a["max"],color=color,alpha=.08)
            else:
                # Different seed time grids: show separate trajectories, no invalid interpolation.
                for j,(_,q) in enumerate(r.groupby("seed")):
                    ax.plot(q.sort_values(x)[x],q.sort_values(x)[field],color=color,lw=1.25,alpha=.8,label=method if j==0 else None)
        ax.set(xlabel="Generation" if x=="generation" else "Cumulative campaign wall time (min)",ylabel=label);ax.grid(alpha=.2)
        if x=="generation":ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in list(axes.flat)[n:]: ax.set_visible(False)
    h,l=axes.flat[0].get_legend_handles_labels()
    if h: fig.legend(h,l,loc="lower center",ncol=min(6,len(h)),fontsize=8)
    fig.suptitle(title,fontsize=13)
    return save(fig,folder,name)

def _scope(frame,scope):
    return frame if scope=="all" else frame[frame.grammar==scope]

def run_extended_analysis(run_dir,physical_frame,campaign_frame,cfg):
    root=Path(run_dir);folder=root/"figures"/"extended_analysis";folder.mkdir(parents=True,exist_ok=True)
    methods=list(cfg["methods"]); families=list(cfg["grammars"]); seeds=list(cfg["seeds"]); scopes=["all"]+families
    n_gen=int(cfg["search"]["generations"]); gens=range(n_gen+1)
    p=physical_frame.copy()
    for c in PHYS:
        p[c]=pd.to_numeric(p[c],errors="coerce") if c in p else np.nan
    if "within_diagnostic_window" not in p:p["within_diagnostic_window"]=None
    p["target_reached"]=p.target_reached.astype(bool)
    new=p[p.generation>0]; initial=p[p.generation==0]
    p[["candidate_id","seed","grammar","method","generation","status","target_reached","within_diagnostic_window","time_min",*RISKS,*PHYS]].to_csv(root/"physics_metrics.csv",index=False)
    # Per-generation seed statistics: shared initialization counted only once per panel.
    grouped={(str(f),str(m),int(seed),int(g)):d for (f,m,seed,g),d in new.groupby(KEY,sort=False)}
    grouped_all={(str(m),int(seed),int(g)):d for (m,seed,g),d in new.groupby(["method","seed","generation"],sort=False)}
    # A hold staircase has its own independently measured anchor group.
    # Family-specific membership is determined from the logical histories,
    # never from the unrelated physical anchors of another representation.
    logical_init=campaign_frame[campaign_frame.generation==0]
    anchor_ids={(str(f),int(seed)):set(d.candidate_id) for (f,seed),d in logical_init.groupby(["grammar","seed"])}
    def anchors_for(scope,seed):
        a=initial[initial.seed==seed]
        return a if scope=="all" else a[a.candidate_id.isin(anchor_ids.get((scope,int(seed)),set()))]
    empty=p.iloc[:0]; rows=[]
    for scope,m,seed,g in itertools.product(scopes,methods,seeds,gens):
        d=anchors_for(scope,seed) if g==0 else (grouped_all.get((m,seed,g),empty) if scope=="all" else grouped.get((scope,m,seed,g),empty))
        rows.append(dict(grammar=scope,method=m,seed=seed,generation=g,**summarize_cohort(d)))
    physics=pd.DataFrame(rows);physics.to_csv(root/"physics_generation_by_seed.csv",index=False)
    k=pd.read_csv(root/"generation_metrics_by_seed.csv")
    curve=k.merge(physics,on=KEY,how="left",validate="one_to_one")
    G=pd.DataFrame(read_jsonl(root/"generations.jsonl"))
    gc=list(HV.values())+["best_reward"]
    if len(G):
        G=G.sort_values(KEY); G["campaign_wall_min"]=pd.to_numeric(G.get("generation_wall_s",0),errors="coerce").fillna(0)/60
        G["campaign_wall_min"]=G.groupby(["grammar","method","seed"])["campaign_wall_min"].cumsum()
        log=G[KEY+gc+["campaign_wall_min","dkl_active","flow_active"]].copy()
        pooled=log.groupby(["method","seed","generation"],as_index=False).agg(
            {**{c:"mean" for c in gc},"campaign_wall_min":"sum","dkl_active":"mean","flow_active":"mean"})
        pooled["grammar"]="all";log=pd.concat([log,pooled],ignore_index=True)
        curve=curve.merge(log,on=KEY,how="left",validate="one_to_one")
    else:
        for c in gc+["campaign_wall_min","dkl_active","flow_active"]: curve[c]=np.nan
    curve.to_csv(root/"seed_generation_benchmark.csv",index=False)
    keys=["grammar","method","generation"]
    numeric=[c for c in curve.select_dtypes(include=["number","bool"]).columns if c not in KEY]
    aggregate=curve.groupby(keys)[numeric].agg(["count","mean","std","min","max"])
    aggregate.columns=[f"{c}_seed_{s}" for c,s in aggregate.columns]
    aggregate.copy().reset_index().to_csv(root/"seed_generation_aggregate.csv",index=False)
    end=curve[curve.generation==n_gen];end.to_csv(root/"seed_final_generation.csv",index=False)
    # Early/late windows: candidate metrics estimated within seed, not pooled across seeds.
    window=max(1,n_gen//4)
    comp=pd.read_csv(root/"waveform_complexity.csv")
    complex_cols=[c for c in comp.columns if c.startswith(("proposed_","executed_"))]
    p=p.merge(comp[["candidate_id",*complex_cols]],on="candidate_id",how="left",validate="one_to_one")
    new=p[p.generation>0]; good=new[new.target_reached]
    moments=["time_min",*RISKS,*complex_cols,*PHYS]
    windows=[]; ends=[]; budgets=[]; memberships=[]; diagnostic_fronts=[]
    for scope,m,seed in itertools.product(scopes,methods,seeds):
        d=_scope(new[(new.method==m)&(new.seed==seed)],scope); success=d[d.target_reached]
        anc=anchors_for(scope,seed)
        archive=pd.concat([success,anc[anc.target_reached]],ignore_index=True)
        # All scopes use physical anchors once. They are not relabeled as new candidates.
        for label,subset in [("early",d[d.generation<=window]),("late",d[d.generation>n_gen-window])]:
            a=subset[subset.target_reached]
            windows.append(dict(grammar=scope,method=m,seed=seed,window=label,attempts=len(subset),successes=len(a),
                completion_rate=len(a)/len(subset) if len(subset) else np.nan,
                **{c+"_mean":mean(a[c]) for c in moments}))
        r=dict(grammar=scope,method=m,seed=seed,attempts=len(d),successes=len(success),
               completion_rate=len(success)/len(d) if len(d) else np.nan,
               diagnostic_window_successes=int(success.within_diagnostic_window.eq(True).sum()),
               best_time_min=finite(archive.time_min).min() if len(finite(archive.time_min)) else np.nan,
               **{c+"_new_success_mean":mean(success[c]) for c in ["time_min",*RISKS]},
               **{c+"_new_success_median":median(success[c]) for c in ["time_min",*RISKS]})
        for metric,hv in HV.items():
            ref=[cfg["metrics"]["hypervolume_reference"][0],cfg["metrics"]["hypervolume_reference"][1] if metric=="gross_mAh" else cfg["metrics"]["risk_references"][metric]]
            r[hv]=hypervolume_2d(archive[["time_min",metric]].to_numpy(float),ref)
            bounded=archive[archive.within_diagnostic_window.eq(True)]
            r[hv+"_diagnostic_only"]=hypervolume_2d(bounded[["time_min",metric]].to_numpy(float),ref)
            for _,row in bounded.iloc[pareto_indices(bounded[["time_min",metric]].to_numpy(float))].iterrows():
                diagnostic_fronts.append(dict(grammar=scope,method=m,seed=seed,risk_metric=metric,
                    candidate_id=row.candidate_id,time_min=row.time_min,damage=row[metric],max_A=row.max_A,min_V=row.min_V,max_V=row.max_V))
            # Complexity/damage comparison on physically evaluated new feasible waveforms:
            # membership is against full within-seed archive including shared anchors.
            ids=set(archive.iloc[pareto_indices(archive[["time_min",metric]].to_numpy(float))].candidate_id)
            isfront=success.candidate_id.isin(ids)
            for label,subset in [("front",success[isfront]),("nonfront",success[~isfront])]:
                memberships.append(dict(grammar=scope,method=m,seed=seed,risk_metric=metric,membership=label,n=len(subset),
                     **{c+"_mean":mean(subset[c]) for c in ["time_min",metric,*complex_cols,*PHYS]}))
            for budget in sorted(set([20,30,40,60,90,float(cfg["metrics"]["hypervolume_reference"][0])])):
                for filt,q in [("all_target_reaching",archive),("diagnostic_window_only",bounded)]:
                    q=q[(q.time_min<=budget)&np.isfinite(q[metric])]
                    win=q.loc[q[metric].idxmin()] if len(q) else None
                    budgets.append(dict(grammar=scope,method=m,seed=seed,risk_metric=metric,filter=filt,time_budget_min=budget,
                         attained=bool(len(q)),best_damage=float(win[metric]) if win is not None else np.nan,
                         best_candidate_id=win.candidate_id if win is not None else "",best_time_min=float(win.time_min) if win is not None else np.nan))
        ends.append(r)
    W=pd.DataFrame(windows);W.to_csv(root/"seed_early_late.csv",index=False)
    E=pd.DataFrame(ends);E.to_csv(root/"seed_final_archive.csv",index=False)
    enumeric=[c for c in E.select_dtypes(include="number") if c!="seed"]
    ea=E.groupby(["grammar","method"])[enumeric].agg(["count","mean","std","min","max"])
    ea.columns=[f"{c}_seed_{s}" for c,s in ea.columns]
    ea.copy().reset_index().to_csv(root/"seed_final_archive_aggregate.csv",index=False)
    wk=["grammar","method","seed"]
    we=W[W.window=="early"].set_index(wk);wl=W[W.window=="late"].set_index(wk)
    wcols=[c for c in we.select_dtypes(include="number").columns if c not in ("attempts","successes")]
    (wl[wcols]-we[wcols]).add_suffix("_late_minus_early").reset_index().to_csv(root/"seed_early_late_changes.csv",index=False)
    pd.DataFrame(diagnostic_fronts,columns=["grammar","method","seed","risk_metric","candidate_id","time_min","damage","max_A","min_V","max_V"]).to_csv(root/"diagnostic_pareto_membership.csv",index=False)
    # Paired seed/grammar contrasts; only three seeds, no pseudo-replicated p-values.
    contrasts=[]
    for scope in scopes:
        pool=E[E.grammar==scope]
        for a,b in itertools.combinations(methods,2):
            aa=pool[pool.method==a].set_index("seed");bb=pool[pool.method==b].set_index("seed")
            for metric in ["completion_rate","best_time_min",*HV.values(),*[c+"_new_success_mean" for c in ["time_min",*RISKS]]]:
                delta=(aa[metric]-bb[metric]).dropna()
                contrasts.append(dict(grammar=scope,method_a=a,method_b=b,metric=metric,n_seeds=len(delta),
                    mean_a_minus_b=delta.mean(),min_delta=delta.min(),max_delta=delta.max(),
                    paired_seed_deltas=json.dumps({str(s):float(v) for s,v in delta.items()})))
    pd.DataFrame(contrasts).to_csv(root/"paired_seed_contrasts.csv",index=False)
    B=pd.DataFrame(budgets);B.to_csv(root/"seed_time_budget_attainment.csv",index=False)
    bkeys=["grammar","method","risk_metric","filter","time_budget_min"]
    ba=B.groupby(bkeys,as_index=False).agg(seeds=("seed","size"),attained_seeds=("attained","sum"),attainment_fraction=("attained","mean"),
       median_best_damage=("best_damage","median"),minimum_best_damage=("best_damage","min"),maximum_best_damage=("best_damage","max"))
    ba.to_csv(root/"time_budget_attainment_summary.csv",index=False)
    pd.DataFrame(memberships).to_csv(root/"pareto_complexity_physics.csv",index=False)
    # Prequential reward predictions: selected-only, prior to physical evaluation, not independent test data.
    pred=[]; 
    if "pred_mean" in new and "reward" in new:
        for (f,m,seed,g),q in new.groupby(KEY):
            y=pd.to_numeric(q.reward,errors="coerce"); z=pd.to_numeric(q.pred_mean,errors="coerce"); ok=np.isfinite(y)&np.isfinite(z); e=z[ok]-y[ok]
            if len(e): pred.append(dict(grammar=f,method=m,seed=seed,generation=g,n=len(e),rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),bias=np.mean(e)))
    pd.DataFrame(pred,columns=KEY+["n","rmse","mae","bias"]).to_csv(root/"dkl_prequential_by_seed_generation.csv",index=False)
    # Physics correlations and redundancy, by scope and seed+method; not causal.
    corrfields=["time_min",*RISKS,*PHYS]; corr=[]
    for scope,m,seed in itertools.product(scopes,methods,seeds):
        d=_scope(good[(good.method==m)&(good.seed==seed)],scope)
        c=d[corrfields].corr(method="spearman",min_periods=3)
        for i,j in itertools.combinations(corrfields,2):
            if i not in ["time_min",*RISKS]: continue
            n=int((d[i].notna()&d[j].notna()).sum())
            corr.append(dict(grammar=scope,method=m,seed=seed,x=i,y=j,n_pairs=n,spearman=c.loc[i,j]))
    pd.DataFrame(corr).to_csv(root/"physics_spearman_by_seed.csv",index=False)
    plots=[]
    fields=[("time_min_mean","Mean time (min)"),("gross_mAh_mean","Mean gross deposition (mAh)"),
            ("peak_mAh_mean","Mean peak plated Li (mAh)"),("dead_mAh_mean","Mean dead Li (mAh)"),
            ("exposure_mAh_min_mean","Mean exposure (mAh min)"),("completion_rate","Completion rate"),
            ("executed_n_segments_mean_success","Mean executed segments"),("executed_n_I_mean_success","Current segments"),
            ("executed_n_V_mean_success","Voltage segments")]
    for scope in scopes:
        q=curve[curve.grammar==scope]
        plots.append(curve_plot(q,fields,methods,folder,f"{scope}_seed_outcomes.png",f"{scope}: new cohorts; solid = seed mean, band = seed range"))
        plots.append(curve_plot(q,[(v,RISKS[k]+" HV") for k,v in HV.items()],methods,folder,f"{scope}_seed_hypervolume.png",f"{scope}: cumulative normalized hypervolume; pooled = mean of grammar HVs"))
    q=curve[curve.grammar=="all"]
    plots.append(curve_plot(q,[(v,RISKS[k]+" HV") for k,v in HV.items()],methods,folder,"wall_time_hypervolume.png","Cumulative campaign wall time incl. search, training, solves; excludes publication",x="campaign_wall_min"))
    fields2=[(c+"_mean",PHYS[c]) for c in ["max_A","max_V","time_above_diagnostic_voltage_s","time_above_diagnostic_current_s",
         "charge_throughput_Ah","energy_net_in_Wh","current_total_variation_A","voltage_total_variation_V","voltage_control_fraction_observed"]]
    for scope in scopes:
        plots.append(curve_plot(curve[curve.grammar==scope],fields2,methods,folder,f"{scope}_physics_evolution.png",f"{scope}: successful cohort physical diagnostics (not constraints)"))
    plots.append(curve_plot(q,[(c+"_mean",PHYS[c]) for c in ["time_current_control_s","time_voltage_control_s","gross_current_control_mAh","gross_voltage_control_mAh","fraction_gross_voltage_control","net_stripping_proxy_mAh"]],
                            methods,folder,"mode_resolved_physics.png","Successful cohorts: physical time and deposition by control mode"))
    for scope,cols in [("lagrange",["executed_n_coefficients","executed_mean_lagrange_effective_degree"]),("fourier",["executed_n_coefficients","executed_mean_fourier_active_harmonic_pairs","executed_mean_fourier_phase_span"])]:
        if scope in families:plots.append(curve_plot(curve[curve.grammar==scope],[(c+"_mean_success",c.replace("executed_","").replace("_"," ")) for c in cols],methods,folder,f"{scope}_seed_shape_complexity.png",f"{scope}: fixed encoding, observed effective complexity"))
    # Budget attainment and trade-off: seed-to-seed range of minimum damage conditional on attainment.
    fig,axs=plt.subplots(2,2,figsize=(12,8),squeeze=False)
    for ax,(metric,label) in zip(axs.flat,RISKS.items()):
        for m,color in zip(methods,COLORS):
            r=ba[(ba.grammar=="all")&(ba.method==m)&(ba.risk_metric==metric)&(ba["filter"]=="all_target_reaching")].sort_values("time_budget_min")
            ax.plot(r.time_budget_min,r.median_best_damage,marker="o",color=color,label=m)
            ax.fill_between(r.time_budget_min,r.minimum_best_damage,r.maximum_best_damage,color=color,alpha=.1)
        ax.set(xlabel="Charging-time budget (min)",ylabel=label,yscale="symlog");ax.grid(alpha=.2)
    h,l=axs.flat[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=6,fontsize=8)
    fig.suptitle("Observed minimum damage at time budgets: seed median and range among attaining seeds")
    plots.append(save(fig,folder,"seed_time_budget_damage.png"))
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for scope,ax in [("all",axs[0]),("all",axs[1])]:
        filt="all_target_reaching" if ax is axs[0] else "diagnostic_window_only"
        for m,color in zip(methods,COLORS):
            r=ba[(ba.grammar==scope)&(ba.method==m)&(ba.risk_metric=="gross_mAh")&(ba["filter"]==filt)].sort_values("time_budget_min")
            ax.plot(r.time_budget_min,r.attainment_fraction,marker="o",color=color,label=m)
        ax.set(title=filt.replace("_"," "),xlabel="Time budget (min)",ylabel="Fraction of seeds with a feasible waveform",ylim=(-.05,1.05));ax.grid(alpha=.2)
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=6,fontsize=8)
    plots.append(save(fig,folder,"seed_time_budget_attainment.png"))
    # Physics vs time and damage; actual response extrema, not commanded coefficients.
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    for ax,c in zip(axs.flat,["max_A","max_V","charge_throughput_Ah","fraction_above_diagnostic_voltage","fraction_above_diagnostic_current","voltage_total_variation_V"]):
        for m,color in zip(methods,COLORS):
            r=good[good.method==m];ax.scatter(r[c],r.gross_mAh,s=7,alpha=.25,color=color,label=m)
        ax.set(xlabel=PHYS[c],ylabel="Gross deposition (mAh)",yscale="symlog");ax.grid(alpha=.2)
    h,l=axs.flat[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=6,fontsize=8)
    fig.suptitle("Physical response vs gross deposition (new successful candidates; correlations not causality)")
    plots.append(save(fig,folder,"physical_damage_scatter.png"))
    # Directly visualize redundancy in originally reported damage readouts.
    c=good[["time_min",*RISKS]].corr(method="spearman",min_periods=3)
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(c.to_numpy(),vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(c)),labels=c.columns,rotation=40,ha="right");ax.set_yticks(range(len(c)),labels=c.columns)
    for i,j in itertools.product(range(len(c)),repeat=2):
        val=c.iloc[i,j];ax.text(j,i,f"{val:.2f}" if np.isfinite(val) else "NA",ha="center",va="center",fontsize=9)
    fig.colorbar(im,ax=ax);fig.suptitle("Pooled descriptive Spearman correlation (adaptive samples, not independent replicates)")
    plots.append(save(fig,folder,"damage_metric_redundancy.png"))
    tables=["physics_metrics.csv","physics_generation_by_seed.csv","seed_generation_benchmark.csv","seed_generation_aggregate.csv","seed_final_generation.csv","seed_early_late.csv","seed_final_archive.csv","seed_final_archive_aggregate.csv","seed_early_late_changes.csv","diagnostic_pareto_membership.csv","paired_seed_contrasts.csv","seed_time_budget_attainment.csv","time_budget_attainment_summary.csv","pareto_complexity_physics.csv","dkl_prequential_by_seed_generation.csv","physics_spearman_by_seed.csv","extended_analysis.json"]
    save_json(root/"extended_analysis.json",dict(seeds=seeds,seed_count=len(seeds),scope=scopes,tables=tables,
        definition="Seed means/ranges and sample SD across independent runs; no significance tests. Matched seed labels enable descriptive paired contrasts. A cohort with no successes has missing conditional means. Pooled generation HV is the equal-weight mean of grammar HV; pooled final archive HV uses union of grammars. Seed attainment uses full observed archive plus initial anchors once.",
        generation_zero="Generation-zero pooled panels count physical anchors once; each grammar panel uses only the anchors assigned to its own group.",
        early_late_window_generations=window,thresholds=dict(voltage_V=cfg["physics"]["diagnostic_voltage_V"],absolute_current_A=cfg["physics"]["diagnostic_current_A"]),
        diagnostics="Observed response extrema are sampled. Threshold durations assume linear interpolation within each segment, not across switches. Throughput is absolute current integral; energy out is positive discharge energy. Variation sums absolute sampled increments including boundary jumps, separately by physical unit. Negative net plating rate is an integrated proxy, not a direct chemical stripping flux. Diagnostic-window filtering is post hoc and never changes search rewards, feasibility, or Pareto archive.",
        statistical_limits="Successful-cohort means are conditional on target attainment. Within-seed adaptive evaluations are not independent replicates. FULL vs HEAVY changes both grammar capacity and evaluation budget; not an isolated causal comparison.",
        figures=[x.relative_to(root).as_posix() for x in plots]))
    return plots,tables
