"""Direct-space eight-method benchmark: random, GA, masked GFlowNet, and DKL allocation."""
from __future__ import annotations
import copy
import math
import time
import numpy as np
from direct_space import (GRAMMARS, encode_protocol, sample_protocol, mutate_protocol, crossover_protocol, protocol_key, convert_protocol, validate_protocol, truncate_protocol, MUTATIONS, CROSSOVERS)


SEARCH_DEFAULTS=dict(initial_size=12,generations=2,pool_size=96,batch_size=6,
    n_priority=4,beta=1.,dkl_min_train=6,dkl_steps=35,dkl_lr=.025,
    dkl_hidden=32,dkl_latent=4,immigrant_fraction=.15,crossover_probability=.70,
    mutation_probability=.85,tournament_size=3,time_ref_min=180.,damage_ref_mAh=100.,
    time_weight=1.,damage_weight=1.,incomplete_penalty=10.,failure_penalty=20.,flow_bins=12,flow_steps=40,flow_lr=.003,flow_epsilon=.12,flow_beta=1.,incomplete_parent_fraction=.20,failed_retention_fraction=.20)

def search_config(config):
    return {**SEARCH_DEFAULTS,**config.get("search",{})}

def _number(record,names,default=np.nan):
    for name in names:
        try:
            value=float(record[name])
            if np.isfinite(value): return value
        except (KeyError,TypeError,ValueError): pass
    return float(default)

def score_record(record,config):
    """Decision penalties remain separate from unknown physical measurements."""
    s=search_config(config); physics=config.get("physics",{})
    initial=_number(record,["initial_soc"],physics.get("initial_soc",.2))
    target=_number(record,["target_soc"],physics.get("target_soc",.8))
    final=_number(record,["final_soc","soc_final"],initial)
    progress=float(np.clip((final-initial)/max(target-initial,1e-12),0.,1.))
    if "progress" in record and not np.isfinite(_number(record,["final_soc","soc_final"])):
        progress=float(np.clip(_number(record,["progress"],0.),0.,1.))
    reached=bool(record.get("target_reached",record.get("reached_target",False)))
    time_min=_number(record,["time_min","time_to_target_min"])
    if not np.isfinite(time_min): time_min=_number(record,["time_to_target_s","t_to_target_s"])/60.
    damage=_number(record,["gross_mAh"])
    status=str(record.get("status",record.get("termination_status",""))).lower()
    failed=bool(record.get("numerical_failure",False)) or status in {
        "solver_error","numerical_failure","numerical_error","exception","error"}
    if not status and record.get("error") and not reached: failed=True
    if reached and np.isfinite(time_min) and np.isfinite(damage):
        reward=-s["time_weight"]*time_min/s["time_ref_min"]-s["damage_weight"]*np.log1p(max(damage,0.)/s["damage_ref_mAh"])
        return float(reward),"completed_measured_utility",1.
    if reached: return -float(s["failure_penalty"]),"missing_metric_penalty",progress
    if failed: return -float(s["failure_penalty"])-(1-progress),"numerical_failure_penalty",progress
    return -float(s["incomplete_penalty"])-(1-progress),"incomplete_charge_penalty",progress

class _DKLPredictor:
    def __init__(self,model,train_x,train_y,mean,scale,diagnostics):
        self.model=model; self.train_x=train_x; self.train_y=train_y
        self.mean=mean; self.scale=scale; self.diagnostics=diagnostics
    def predict(self,X):
        import torch
        xx=torch.as_tensor(np.asarray(X),dtype=torch.float64)
        self.model.eval()
        with torch.no_grad():
            z=self.model.encoder(xx); zt=self.model.encoder(self.train_x); L=self.model.factor(zt)
            k=self.model.kernel(zt,z); alpha=torch.cholesky_solve(self.train_y[:,None],L)
            mu=(k.T@alpha).squeeze(1); v=torch.linalg.solve_triangular(L,k,upper=False)
            variance=(self.model.signal_variance()-(v*v).sum(0)).clamp_min(1e-10)
        return mu.numpy()*self.scale+self.mean,np.sqrt(variance.numpy())*self.scale,z.numpy()

def fit_dkl(X,y,config,seed):
    """Joint neural feature learning and exact RBF GP likelihood optimization.

    Sigma is conditional GP uncertainty with fitted encoder/hyperparameters;
    it does not integrate uncertainty in neural-network parameters.
    """
    import torch
    from torch import nn
    s=search_config(config); torch.manual_seed(int(seed)); torch.set_num_threads(1)
    xx=torch.as_tensor(np.asarray(X),dtype=torch.float64)
    yy=np.asarray(y,float); center=float(yy.mean()); scale=max(float(yy.std()),.05)
    target=torch.as_tensor((yy-center)/scale,dtype=torch.float64)
    class DeepKernel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=nn.Sequential(nn.Linear(xx.shape[1],int(s["dkl_hidden"])),nn.Tanh(),
                nn.Linear(int(s["dkl_hidden"]),int(s["dkl_latent"])),nn.Tanh()).double()
            self.log_length=nn.Parameter(torch.tensor(0.,dtype=torch.float64))
            self.log_signal=nn.Parameter(torch.tensor(0.,dtype=torch.float64))
            self.log_noise=nn.Parameter(torch.tensor(-2.5,dtype=torch.float64))
        def signal_variance(self): return torch.exp(2*self.log_signal.clamp(-5,4))
        def kernel(self,a,b):
            length=torch.exp(self.log_length.clamp(-5,4))
            return self.signal_variance()*torch.exp(-.5*torch.cdist(a/length,b/length).square())
        def factor(self,z):
            K=self.kernel(z,z); noise=torch.exp(2*self.log_noise.clamp(-7,1))
            eye=torch.eye(len(z),dtype=z.dtype,device=z.device); jitter=1e-7
            for _ in range(7):
                L,info=torch.linalg.cholesky_ex(K+(noise+jitter)*eye)
                if int(info.max().item())==0: return L
                jitter*=10
            raise RuntimeError("GP Cholesky failed after jitter escalation")
        def loss(self):
            z=self.encoder(xx); L=self.factor(z); alpha=torch.cholesky_solve(target[:,None],L)
            return .5*(target[:,None]*alpha).sum()+torch.log(torch.diagonal(L)).sum()+.5*len(xx)*math.log(2*math.pi)
    start=time.perf_counter(); model=DeepKernel()
    optimizer=torch.optim.Adam(model.parameters(),lr=float(s["dkl_lr"]),weight_decay=1e-5)
    losses=[]; best=float("inf"); best_state=None
    for _ in range(int(s["dkl_steps"])):
        optimizer.zero_grad(); loss=model.loss()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite deep-kernel likelihood")
        value=float(loss.item()); losses.append(value)
        if value<best: best=value; best_state=copy.deepcopy(model.state_dict())
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),20.); optimizer.step()
    if best_state is not None: model.load_state_dict(best_state)
    diag=dict(training_count=len(xx),input_dimension=int(xx.shape[1]),latent_dimension=int(s["dkl_latent"]),
        fit_s=time.perf_counter()-start,nll=losses,best_nll=best,
        observation_noise_std=float(torch.exp(model.log_noise.detach()).item())*scale,
        reward_center=center,reward_scale=scale)
    predictor=_DKLPredictor(model,xx,target,center,scale,diag)
    train_mu,_,_=predictor.predict(np.asarray(X)); diag["training_rmse"]=float(np.sqrt(np.mean((train_mu-yy)**2)))
    return predictor

def pareto_mask(points):
    a=np.asarray(points,float)
    if len(a)==0: return np.zeros(0,dtype=bool)
    keep=np.all(np.isfinite(a),axis=1)
    for i in np.where(keep)[0]:
        if np.any(np.all(a<=a[i],axis=1)&np.any(a<a[i],axis=1)): keep[i]=False
    return keep

def hypervolume_2d(points,reference=(180.,100.)):
    a=np.asarray(points,float).reshape(-1,2); ref=np.asarray(reference,float)
    if len(a)==0: return 0.
    a=a[np.all(np.isfinite(a),axis=1)&np.all(a<ref,axis=1)&np.all(a>=0,axis=1)]
    if len(a)==0: return 0.
    a=a[np.argsort(a[:,0])]; best=ref[1]; area=0.
    for x,y in a:
        if y<best: area+=(ref[0]-x)*(best-y); best=y
    return float(area/np.prod(ref))

METHODS=("Random","DKL-Random","GA","DKL-GA","GFlowNet-L05","DKL-GFlowNet-L05","GFlowNet-L10","DKL-GFlowNet-L10")
def preference(method):
    return 1. if method.endswith("-L10") else .5

def campaign_config(config,method):
    # 2x the prior proposed lambda-weighted utility preserves V1's scale at lambda=.5.
    c=copy.deepcopy(config);l=preference(method)
    c["search"].update(time_weight=2*l,damage_weight=2*(1-l),preference_lambda=l)
    return c

def retained_failures(cohort,cfg):
    failures=[r for r in cohort if not r["target_reached"]]
    n=math.ceil(search_config(cfg)["failed_retention_fraction"]*len(failures))
    # Physical incompletion preferred over solver failure, then closest to target.
    def key(r):
        return (r.get("status")!="numerical_failure",_number(r,["charge_progress","progress"],0.),r.get("reward",-1e6),r["candidate_id"])
    return sorted(failures,key=key,reverse=True)[:n]

def active_parent_pool(history,retained_ids):
    return [r for r in history if r["target_reached"] or r["candidate_id"] in retained_ids]

def _parent(history,rng,cfg):
    completed=[r for r in history if r["target_reached"] and r.get("executed_protocol",{}).get("segments")]
    incomplete=[r for r in history if not r["target_reached"]]
    if completed and (not incomplete or rng.random()>=search_config(cfg)["incomplete_parent_fraction"]): pool=completed
    else: pool=incomplete or history
    if completed and pool is completed and search_config(cfg).get("parent_policy","reward_tournament")=="pareto_mixture" and rng.random()<.5:
        front=np.flatnonzero(pareto_mask([[r["time_min"],r["gross_mAh"]] for r in pool]))
        if len(front): return pool[int(rng.choice(front))]
    ix=rng.choice(len(pool),size=min(len(pool),int(search_config(cfg)["tournament_size"])),replace=False)
    return max((pool[int(i)] for i in ix),key=lambda r:r["reward"])
def _parent_program(row):
    # An incomplete parent retains its proposed program so that additional
    # charging remains available; successful parents use exact realized prefix.
    p=row.get("executed_protocol") if row["target_reached"] else row["protocol"]
    return copy.deepcopy(p if p and p["segments"] else row["protocol"])
def operator_schedule(poolsize,rng):
    """A shuffled cycle covers every operator in a 24-proposal LIGHT pool."""
    base=["mut:"+x for x in MUTATIONS]+["cross:"+x for x in CROSSOVERS]+["immigrant"]*3
    plan=[]
    while len(plan)<poolsize:plan.extend(rng.permutation(base).tolist())
    return plan[:poolsize]

def _genetic(f,history,cfg,rng,request):
    if not history or request=="immigrant":
        p,m=sample_protocol(f,cfg,rng,True)
        return p,dict(operator="immigrant",requested_operator="immigrant",parents=[],random_correlation=m["correlation"])
    pa=_parent(history,rng,cfg); child=_parent_program(pa)
    if not child["segments"]:
        return sample_protocol(f,cfg,rng),dict(operator="immigrant",requested_operator=request,parents=[],fallback_reason="empty parent")
    if request.startswith("cross:"):
        pb=_parent(history,rng,cfg)
        q,m=crossover_protocol(child,_parent_program(pb),cfg,rng,request.split(":",1)[1])
        meta=dict(m,parents=[pa["candidate_id"],pb["candidate_id"]],requested_operator=request)
        # Additional mutation on one quarter of recombination proposals.
        if rng.random()<.25:
            q,mm=mutate_protocol(q,cfg,rng)
            meta.update(operator=m["operator"]+"+"+mm["operator"],secondary_mutation=mm["operator"],
                        secondary_requested_operator=mm["requested_operator"])
        return q,meta
    q,m=mutate_protocol(child,cfg,rng,request.split(":",1)[1])
    return q,dict(m,parents=[pa["candidate_id"]],requested_operator=request)

def _dkl_acquire(history,pool,cfg,seed):
    """Feasibility-aware DKL: regress time and log damage on successes only.
    Regression of the binary completion label is a heuristic probability,
    NOT a calibrated GP classifier. Expected utility mixes measured classes.
    Sparse success fallback: the V2 scalar-reward DKL.
    """
    import numpy as np
    from scipy.special import ndtr
    s=search_config(cfg); X=np.stack([encode_protocol(r["protocol"],cfg) for r in history]); Z=np.stack([encode_protocol(p,cfg) for p in pool])
    y=np.array([r["reward"] for r in history]); ok=np.array([bool(r["target_reached"]) and np.isfinite(_number(r,["time_min"])) and np.isfinite(_number(r,["gross_mAh"])) for r in history])
    diagnostics={}
    def fit(xx,yy,offset,name):
        m=fit_dkl(xx,yy,cfg,seed+offset); diagnostics[name]=m.diagnostics; return m.predict(Z)
    if ok.sum()<max(4,int(s["dkl_min_train"])):
        mu,sd,latent=fit(X,y,0,"scalar_sparse_success")
        return mu,sd,mu+s["beta"]*sd,latent,dict(diagnostics=diagnostics,mode="scalar_sparse_success"),{}
    tm=np.array([r["time_min"] for r,good in zip(history,ok) if good])/s["time_ref_min"]
    dmg=np.array([r["gross_mAh"] for r,good in zip(history,ok) if good]); gd=np.log1p(np.maximum(dmg,0)/s["damage_ref_mAh"])
    mt,st,latent=fit(X[ok],tm,1,"conditional_time")
    md,sd,_=fit(X[ok],gd,2,"conditional_log_damage")
    if ok.all(): pf=np.ones(len(pool))
    else:
        mf,sf,_=fit(X,ok.astype(float),3,"completion_regression")
        pf=np.clip(ndtr((mf-.5)/np.maximum(sf,.08)),.001,.999)
    conditional=-s["time_weight"]*np.maximum(mt,0)-s["damage_weight"]*np.maximum(md,0)
    variance=(s["time_weight"]*st)**2+(s["damage_weight"]*sd)**2
    unsuccessful=float(np.mean(y[~ok])) if (~ok).any() else -s["incomplete_penalty"]
    mu=pf*conditional+(1-pf)*unsuccessful
    sigma=np.sqrt(np.maximum(0,pf*variance+pf*(1-pf)*(conditional-unsuccessful)**2))
    # Optimism on the mixture, with two slots reserved for exploration in FULL.
    return mu,sigma,mu+s["beta"]*sigma,latent,dict(diagnostics=diagnostics,mode="separate_feasibility_time_damage"),dict(completion_score=pf,pred_time_min=np.maximum(mt,0)*s["time_ref_min"],pred_log_damage=np.maximum(md,0))
def prepare_initial_records(initial_records,grammar,method,config):
    history=[]
    for r in initial_records:
        r=copy.deepcopy(r); p,e=convert_protocol(r["protocol"],grammar,config)
        if e>1e-9: raise ValueError("Initial physical identity not exact")
        executed,e=convert_protocol(r["executed_protocol"],grammar,config)
        if e>1e-9: raise ValueError("Initial realized identity not exact")
        r.update(grammar=grammar,method=method,protocol=p,executed_protocol=executed,sourceStage="initial",generation=0,preference_lambda=preference(method))
        r["reward"],r["reward_status"],r["charge_progress"]=score_record(r,campaign_config(config,method))
        history.append(r)
    return history

def run_campaign(grammar,method,config,evaluator,seed,initial_records,journal=None):
    if method not in METHODS: raise ValueError(method)
    config=campaign_config(config,method)
    s=search_config(config); poolsize=int(s["pool_size"]); batch=int(s["batch_size"]); priority=int(s["n_priority"])
    if not 0<=priority<=batch<=poolsize: raise ValueError("Invalid allocation")
    # Matched seeds by generator pair; independent adaptive policies diverge.
    family=GRAMMARS.index(grammar); generator=method.replace("DKL-","")
    rng=np.random.default_rng(int(seed)+1000*family+100*("Random","GA","GFlowNet-L05","GFlowNet-L10").index(generator))
    history=prepare_initial_records(initial_records,grammar,method,config)
    seen={protocol_key(r["protocol"]) for r in history}; generations=[]; flow=None
    retained=retained_failures(history,config); retained_ids={r["candidate_id"] for r in retained}
    if generator.startswith("GFlowNet"):
        from masked_flow import MaskedFlow
        flow=MaskedFlow(config,int(seed)+700+100*int(preference(method)==1.))
    def summarize(g,extra):
        good=[r for r in history if r["target_reached"]]; vals=[[r["time_min"],r["gross_mAh"]] for r in good]
        d=dict(grammar=grammar,method=method,seed=int(seed),generation=g,records=len(history),target_reached_count=len(good),
               preference_lambda=preference(method),best_reward=float(max(r["reward"] for r in history)),hypervolume_gross=hypervolume_2d(vals,config["metrics"]["hypervolume_reference"]),**extra)
        for metric in ("peak_mAh","dead_mAh","exposure_mAh_min"):
            ref=config["metrics"]["risk_references"][metric]; d["hypervolume_"+metric]=hypervolume_2d([[r["time_min"],r[metric]] for r in good],[config["metrics"]["hypervolume_reference"][0],ref])
        generations.append(d)
        if journal: journal("generation",d)
    summarize(0,dict(dkl_active=False,flow_active=False,failed_cohort_count=sum(not r["target_reached"] for r in history),failed_retained_count=len(retained),failed_retained_ids=sorted(retained_ids),active_failed_parents=len(retained_ids)))
    for g in range(1,int(s["generations"])+1):
        began=time.perf_counter(); flow_diag={}; flow_active=False
        pool=[]; meta=[]; local=set(); tries=0
        parents=active_parent_pool(history,retained_ids)
        plan=operator_schedule(poolsize,rng) if generator=="GA" else None
        if flow is not None:
            flow.freeze_catalog(history,parents,rng)
            flow_diag=flow.train_replay(history,rng);flow_active=True
            mix=np.asarray(s.get("flow_proposal_mix",[.30,.40,.30]),float);mix/=mix.sum()
            # Explicit target mix per candidate pool, largest-remainder rounding.
            counts=np.floor(poolsize*mix).astype(int)
            for j in np.argsort(-(poolsize*mix-counts),kind="stable")[:poolsize-counts.sum()]:counts[j]+=1
            plan=rng.permutation(np.repeat(["global","local","large"],counts)).tolist()
            flow_diag["proposal_mix_requested"]=dict(zip(["global","local","large"],map(int,counts)))
        while len(pool)<poolsize:
            tries+=1
            if tries>poolsize*100: raise RuntimeError("Failed to generate distinct candidates")
            if generator=="Random":
                p,rm=sample_protocol(grammar,config,rng,True);m=dict(operator="random",requested_operator="random",parents=[],random_correlation=rm["correlation"])
            elif flow is not None:
                kind=plan[len(pool)];pa=_parent(parents,rng,config) if kind!="global" and parents else None
                if pa is not None:
                    from direct_space import proposal_parent
                    from masked_flow import layout_key
                    try:
                        base=proposal_parent(_parent_program(pa),config)
                        if layout_key(base) not in flow.index:pa=None
                    except ValueError:pa=None
                p,m=flow.propose(kind,rng,pa)
                m["requested_operator"]="flow_"+kind
                if kind!="global" and pa is None:m["fallback_reason"]="no eligible valid reconstruction parent"
            else:p,m=_genetic(grammar,parents or history,config,rng,plan[len(pool)])
            validate_protocol(p,config); key=protocol_key(p)
            if key in local or key in seen: continue
            local.add(key); pool.append(p); meta.append(m)
        mu=sd=acq=np.full(poolsize,np.nan); latent=[None]*poolsize; dkl_extra={}; diagnostics={}; active=False
        if method.startswith("DKL-") and len(history)>=int(s["dkl_min_train"]):
            try:
                mu,sd,acq,latent,diagnostics,dkl_extra=_dkl_acquire(history,pool,config,int(seed)+g*100+family*10000)
                if not np.isfinite(acq).all(): raise RuntimeError("nonfinite acquisition")
                active=True
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                diagnostics=dict(fallback=f"{type(exc).__name__}: {exc}"); mu=sd=acq=np.full(poolsize,np.nan); latent=[None]*poolsize
        if active:
            top=list(np.argsort(-acq,kind="stable")[:priority]); remaining=[i for i in range(poolsize) if i not in top]
            other=list(rng.choice(remaining,size=batch-len(top),replace=False)); selected=top+other
            reasons={int(i):("ucb_top" if i in top else "random_exploration") for i in selected}
        else:
            selected=list(rng.choice(poolsize,size=batch,replace=False))
            reason="dkl_fallback_random" if method.startswith("DKL-") else "direct_generator"
            reasons={int(i):reason for i in selected}
        rows=[]
        for i,p in enumerate(pool):
            cid=f"{grammar}_{method}_{seed}_g{g:03d}_p{i:03d}"
            row=dict(candidate_id=cid,grammar=grammar,method=method,seed=int(seed),generation=g,protocol=p,
                     preference_lambda=preference(method),selected=i in reasons,selection_reason=reasons.get(i,"not_selected"),pred_mean=float(mu[i]),pred_std=float(sd[i]),acquisition=float(acq[i]),
                     latent=None if latent[i] is None else np.asarray(latent[i]).tolist(),**meta[i])
            for key,values in dkl_extra.items(): row[key]=float(values[i])
            rows.append(row)
        if journal: journal("proposals",rows)
        cohort=[]
        for ix in selected:
            i=int(ix); p=pool[i]; row=rows[i]; seen.add(protocol_key(p))
            r,trace=evaluator(p,row["candidate_id"])
            r.update({k:v for k,v in row.items() if k not in ("latent",)})
            r.update(sourceStage="new")
            r["reward"],r["reward_status"],r["charge_progress"]=score_record(r,config)
            r["prediction_error"]=r["reward"]-float(mu[i]) if np.isfinite(mu[i]) else np.nan
            if "executed_protocol" not in r: r["executed_protocol"]=truncate_protocol(p,r["elapsed_s"],config)
            history.append(r);cohort.append(r)
            if journal: journal("evaluation",dict(record=r,trace=trace,protocol=p))
        new_retained=retained_failures(cohort,config);retained_ids.update(r["candidate_id"] for r in new_retained)
        summarize(g,dict(dkl_active=active,fit_diagnostics=diagnostics,flow_active=flow_active,flow_diagnostics=flow_diag,
                         failed_cohort_count=sum(not r["target_reached"] for r in cohort),failed_retained_count=len(new_retained),
                         failed_retained_ids=[r["candidate_id"] for r in new_retained],active_failed_parents=len(retained_ids),
                         proposed=poolsize,selected=batch,duplicate_rejections=tries-poolsize,generation_wall_s=time.perf_counter()-began))
        if journal: journal("checkpoint",dict(grammar=grammar,method=method,seed=seed,generation=g,history_ids=[r["candidate_id"] for r in history],retained_failed_ids=sorted(retained_ids),rng_state=rng.bit_generator.state))
        print(f"{grammar:9s} {method:14s} seed={seed} gen={g:02d} | target {generations[-1]['target_reached_count']}/{len(history)} | HV {generations[-1]['hypervolume_gross']:.5f} | DKL={active} Flow={flow_active}",flush=True)
    return dict(grammar=grammar,method=method,seed=seed,history=history,generations=generations)
