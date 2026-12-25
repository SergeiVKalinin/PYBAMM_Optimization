"""Fixed-grammar evolution and jointly trained neural-encoder Gaussian processes."""
from __future__ import annotations
import copy
import math
import time
import numpy as np
from grammar import (GRAMMARS, encode_protocol, make_initial_protocols, sample_protocol,
    mutate_protocol, crossover_protocol, protocol_key, convert_protocol, validate_protocol)

SEARCH_DEFAULTS=dict(initial_size=12,generations=2,pool_size=96,batch_size=6,
    n_priority=4,beta=1.,dkl_min_train=6,dkl_steps=35,dkl_lr=.025,
    dkl_hidden=32,dkl_latent=4,immigrant_fraction=.15,crossover_probability=.70,
    mutation_probability=.85,tournament_size=3,time_ref_min=180.,damage_ref_mAh=100.,
    time_weight=1.,damage_weight=1.,incomplete_penalty=10.,failure_penalty=20.)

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

def _parent(history,rng,config):
    n=min(int(search_config(config)["tournament_size"]),len(history))
    candidates=rng.choice(len(history),size=n,replace=False)
    return max((history[int(i)] for i in candidates),key=lambda r:r["reward"])

def _proposal(grammar,method,history,config,rng):
    s=search_config(config)
    if method=="Random" or not history or rng.random()<s["immigrant_fraction"]:
        return sample_protocol(grammar,config,rng),dict(operator="random",parents=[],approximation_rmse=0.)
    pa=_parent(history,rng,config); child=copy.deepcopy(pa["protocol"])
    metadata=dict(operator="copy",parents=[pa["candidate_id"]],approximation_rmse=0.)
    if rng.random()<s["crossover_probability"]:
        pb=_parent(history,rng,config); child,cross=crossover_protocol(child,pb["protocol"],config,rng)
        metadata.update(cross); metadata["parents"].append(pb["candidate_id"])
    if rng.random()<s["mutation_probability"]:
        child,mutation=mutate_protocol(child,config,rng)
        previous=metadata["operator"]; metadata.update(mutation)
        metadata["operator"]=(previous+"+"+mutation["operator"]) if previous=="crossover" else mutation["operator"]
    return child,metadata

def run_campaign(grammar,method,config,evaluator,seed,initial_records=None,journal=None):
    """Execute one campaign. No saved experiment information is required.

    evaluator(protocol,candidate_id) -> (record,trace).
    initial_records are evaluated rows that contain protocol and candidate_id.
    journal(event,payload) receives evaluation, proposal, generation, checkpoint.
    """
    aliases={"random":"Random","ga":"GA","dkl-ga":"DKL-GA","dkl_ga":"DKL-GA","dkl":"DKL-GA"}
    method=aliases.get(str(method).lower(),method)
    if grammar not in GRAMMARS or method not in ("Random","GA","DKL-GA"):
        raise ValueError("Unknown grammar or search method")
    s=search_config(config); n_batch=int(s["batch_size"]); n_priority=int(s["n_priority"])
    if not 0<=n_priority<=n_batch<=int(s["pool_size"]): raise ValueError("Invalid acquisition batch sizes")
    rng=np.random.default_rng(int(seed)+1000*GRAMMARS.index(grammar)+100*("Random","GA","DKL-GA").index(method))
    history=[]; proposals=[]; generations=[]; seen=set(); call_count=0; evaluation_count=0; campaign_started=time.perf_counter()
    emit=journal if journal is not None else lambda event,payload:None
    def annotate(row,protocol,candidate_id,generation,extra=None):
        r=copy.deepcopy(row)
        r.update(candidate_id=candidate_id,grammar=grammar,method=method,seed=int(seed),generation=int(generation),protocol=copy.deepcopy(protocol))
        r["reward"],r["reward_status"],r["charge_progress"]=score_record(r,config)
        r.update(extra or {})
        return r
    if initial_records is not None:
        for entry in initial_records:
            protocol,err=convert_protocol(entry["protocol"],grammar,config)
            if err>1e-7: raise ValueError("Shared initial protocol is not exactly representable in this grammar")
            cid=entry["candidate_id"]
            r=annotate(entry,protocol,cid,0,dict(evaluation_reused=True,initial_conversion_rmse=err))
            history.append(r); seen.add(protocol_key(protocol))
    else:
        for index,protocol in enumerate(make_initial_protocols(grammar,config,rng)):
            cid=f"{grammar}_{method}_{seed}_init{index:03d}"
            record,trace=evaluator(protocol,cid)
            evaluation_count+=1; call_count+=int(bool(record.get("actual_simulation",True)))
            r=annotate(record,protocol,cid,0,dict(evaluation_reused=False,selection_reason="initial"))
            history.append(r); seen.add(protocol_key(protocol))
            emit("evaluation",dict(record=r,trace=trace,protocol=protocol))
    for generation in range(1,int(s["generations"])+1):
        start=time.perf_counter(); pool=[]; pool_metadata=[]; pool_seen=set(); attempts=0; duplicates=0
        while len(pool)<int(s["pool_size"]) and attempts<int(s["pool_size"])*100:
            attempts+=1; protocol,metadata=_proposal(grammar,method,history,config,rng); validate_protocol(protocol,config)
            key=protocol_key(protocol)
            if key in seen or key in pool_seen: duplicates+=1; continue
            pool.append(protocol); pool_metadata.append(metadata); pool_seen.add(key)
        if len(pool)<n_batch: raise RuntimeError("Insufficient unique protocols for the acquisition batch")
        encoded=np.stack([encode_protocol(p,config) for p in pool])
        pred_mean=np.full(len(pool),np.nan); pred_std=np.full(len(pool),np.nan); acquisition=np.full(len(pool),np.nan)
        latent=[None]*len(pool); fit_diagnostics={}; fallback=""; dkl_active=False
        if method=="DKL-GA":
            if len(history)<int(s["dkl_min_train"]): fallback="insufficient_training_records"
            else:
                try:
                    X=np.stack([encode_protocol(r["protocol"],config) for r in history]); y=np.array([r["reward"] for r in history])
                    model=fit_dkl(X,y,config,int(seed)+generation+1000*GRAMMARS.index(grammar))
                    pred_mean,pred_std,z=model.predict(encoded); latent=z.tolist()
                    acquisition=pred_mean+float(s["beta"])*pred_std
                    if not np.all(np.isfinite(acquisition)): raise RuntimeError("Nonfinite acquisition values")
                    fit_diagnostics=model.diagnostics; dkl_active=True
                except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                    fallback=f"DKL fit failed: {type(exc).__name__}: {exc}"
        if dkl_active:
            top=np.argsort(-acquisition,kind="stable")[:n_priority].tolist()
            remaining=np.array([i for i in range(len(pool)) if i not in top])
            exploration=rng.choice(remaining,size=n_batch-n_priority,replace=False).tolist()
            selected=top+exploration; reasons={i:"ucb_top" for i in top}
            reasons.update({i:"random_exploration" for i in exploration})
        else:
            selected=rng.choice(len(pool),size=n_batch,replace=False).tolist()
            label="dkl_fallback_random" if method=="DKL-GA" else ("random_search" if method=="Random" else "evolutionary_offspring")
            reasons={i:label for i in selected}
        rows=[]
        for i,(protocol,meta) in enumerate(zip(pool,pool_metadata)):
            cid=f"{grammar}_{method}_{seed}_g{generation:03d}_p{i:03d}"
            row=dict(candidate_id=cid,grammar=grammar,method=method,seed=int(seed),generation=generation,
                protocol=protocol,protocol_key=protocol_key(protocol),
                finish_voltage_V=float(protocol["finish_voltage_V"]),
                exploratory_duration_planned_s=float(sum(seg["duration_s"] for seg in protocol["segments"])),
                finish_budget_s=float(config["grammar"]["max_horizon_s"]-sum(seg["duration_s"] for seg in protocol["segments"])),
                pred_mean=float(pred_mean[i]),pred_std=float(pred_std[i]),
                acquisition=float(acquisition[i]),latent=latent[i],selected=i in reasons,
                selection_reason=reasons.get(i,"not_selected"),dkl_active=dkl_active,dkl_fallback=fallback,**meta)
            proposals.append(row); rows.append(row); emit("proposal",row)
        observed_errors=[]
        for i in selected:
            proposal=rows[i]; protocol=pool[i]; cid=proposal["candidate_id"]
            record,trace=evaluator(protocol,cid)
            evaluation_count+=1; call_count+=int(bool(record.get("actual_simulation",True)))
            extra={key:proposal[key] for key in ("selection_reason","parents","operator","pred_mean","pred_std","acquisition","dkl_active","approximation_rmse")}
            extra["evaluation_reused"]=not bool(record.get("actual_simulation",True))
            r=annotate(record,protocol,cid,generation,extra)
            if dkl_active:
                r["prediction_error"]=r["reward"]-proposal["pred_mean"]
                r["standardized_prediction_error"]=r["prediction_error"]/max(proposal["pred_std"],1e-8)
                observed_errors.append(r["prediction_error"])
            history.append(r); seen.add(protocol_key(protocol))
            emit("evaluation",dict(record=r,trace=trace,protocol=protocol))
        completed=[r for r in history if bool(r.get("target_reached",r.get("reached_target",False)))]
        points=[[_number(r,["time_min","time_to_target_min"],_number(r,["time_to_target_s","t_to_target_s"])/60.),_number(r,["gross_mAh"])] for r in completed]
        gen=dict(grammar=grammar,method=method,seed=int(seed),generation=generation,
            logical_evaluations=len(history),new_simulator_attempts=call_count,selected_evaluator_calls=evaluation_count,
            proposed_raw=attempts,proposed_unique=len(pool),duplicate_proposals=duplicates,selected_count=len(selected),
            selected_fraction=len(selected)/len(pool),dkl_active=dkl_active,dkl_fallback=fallback,
            prioritized_count=n_priority if dkl_active else 0,random_count=(n_batch-n_priority) if dkl_active else n_batch,
            target_reached_count=len(completed),best_reward=max(r["reward"] for r in history),
            hypervolume_gross=hypervolume_2d(points,config.get("metrics",{}).get("hypervolume_reference",[180.,100.])),
            fit_diagnostics=fit_diagnostics,prequential_rmse=float(np.sqrt(np.mean(np.square(observed_errors)))) if observed_errors else np.nan,
            generation_wall_s=time.perf_counter()-start,campaign_wall_s=time.perf_counter()-campaign_started)
        generations.append(gen); emit("generation",gen)
        emit("checkpoint",dict(grammar=grammar,method=method,seed=int(seed),generation=generation,
            rng_state=rng.bit_generator.state,history=history,proposals=proposals,generations=generations))
        print(f"{grammar:8s} {method:6s} seed={seed} generation={generation:02d}: "
              f"{len(selected)}/{len(pool)} evaluated, target={len(completed)}/{len(history)}, "
              f"DKL={'active' if dkl_active else ('fallback' if method=='DKL-GA' else 'n/a')}",flush=True)
    return dict(grammar=grammar,method=method,seed=int(seed),history=history,proposals=proposals,
        generations=generations,new_simulator_attempts=call_count,selected_evaluator_calls=evaluation_count,
        wall_s=time.perf_counter()-campaign_started)
