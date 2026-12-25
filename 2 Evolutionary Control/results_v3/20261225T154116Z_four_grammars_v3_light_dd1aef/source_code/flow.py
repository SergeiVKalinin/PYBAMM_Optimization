"""Hybrid discrete/continuous autoregressive GFlowNet on a unique-prefix tree.
Positive reward density is defined relative to the explicit uniform-action
reference measure P0. Continuous actions have categorical bins and uniform
within-bin residuals; no quantization of evaluated physical parameters.
"""
from __future__ import annotations
import copy, math, time
import numpy as np
from grammar import grammar_config, coefficient_bounds, validate_protocol, phase, duration, protocol_key
KINDS=("decision","mode","duration","coefficient","phase_kind","phase_start","phase_span")
def _choose_action(walk_choose,kind,count,continuous=False):
    v=walk_choose(kind,int(count),bool(continuous))
    if continuous:
        if not np.isfinite(v) or not 0<=float(v)<=1: raise ValueError("Out-of-domain continuous action")
        return float(v)
    if not 0<=int(v)<count or float(int(v))!=float(v): raise ValueError("Invalid discrete action")
    return int(v)
def walk(family,cfg,choose):
    """All legal trajectories have exactly one ordered construction path."""
    g=grammar_config(cfg); h=g["max_horizon_s"]; lo=g["min_duration_s"]; bins=int(cfg["search"]["flow_bins"])
    ss=[]; used=0.
    while len(ss)<g["max_segments"] and h-used>=lo-1e-8:
        # Forced first ADD; after the first segment, 0 = ADD, 1 = STOP.
        if ss and _choose_action(choose,"decision",2)==1: break
        m=("I","V")[_choose_action(choose,"mode",2)]
        upper=min(g["max_duration_s"],h-used); width=max(0.,upper-lo)
        u=_choose_action(choose,"duration",bins,True) if width>1e-8 else 0.
        d=float(lo+width*u); bounds=coefficient_bounds(family,m,cfg)
        coeff=[float(a+(b-a)*_choose_action(choose,"coefficient",bins,True)) for a,b in bounds]
        s=dict(mode=m,duration_s=d,coeff=coeff)
        if family=="fourier":
            if _choose_action(choose,"phase_kind",2)==0: s["phase"]=[0.,1.]
            else:
                # Continuous normalized actions are supported on an open interval
                # in generation; exact boundary anchors use the full-phase atom.
                x=_choose_action(choose,"phase_start",bins,True)
                y=_choose_action(choose,"phase_span",bins,True)
                a=min(x,1-1e-12); b=a+(1-a)*max(y,1e-12); s["phase"]=[a,b]
        ss.append(s); used+=d
    p=dict(grammar=family,segments=ss); validate_protocol(p,cfg); return p
def encode_actions(p,cfg):
    """Exact inverse for supported physical programs; no rounding/snapping."""
    validate_protocol(p,cfg); g=grammar_config(cfg); bins=int(cfg["search"]["flow_bins"])
    f=p["grammar"]; ss=p["segments"]; actions=[]; used=0.
    def add(k,v,cont=False,count=None):
        if cont:
            if not -1e-8<=v<=1+1e-8: raise ValueError("Outside reference support")
            v=float(np.clip(v,0,1))
        actions.append(dict(kind=k,value=v,continuous=cont,count=int(count if count is not None else (bins if cont else 2))))
    for j,s in enumerate(ss):
        if j: add("decision",0)
        add("mode",int(s["mode"]=="V")); lo=g["min_duration_s"]; width=max(0.,min(g["max_duration_s"],g["max_horizon_s"]-used)-lo)
        if width>1e-8: add("duration",(s["duration_s"]-lo)/width,True)
        for v,(a,b) in zip(s["coeff"],coefficient_bounds(f,s["mode"],cfg)): add("coefficient",(v-a)/(b-a),True)
        if f=="fourier":
            a,b=phase(s); full=(a==0 and b==1); add("phase_kind",int(not full))
            if not full: add("phase_start",a,True); add("phase_span",(b-a)/(1-a),True)
        used+=s["duration_s"]
    if len(ss)<g["max_segments"] and g["max_horizon_s"]-used>=g["min_duration_s"]-1e-8: add("decision",1)
    return actions
def decode_actions(family,actions,cfg):
    index=0
    def take(kind,count,continuous):
        nonlocal index
        if index>=len(actions): raise ValueError("Incomplete construction")
        a=actions[index]; index+=1
        if a["kind"]!=kind or a["count"]!=count or a["continuous"]!=continuous: raise ValueError("Action mismatch")
        return a["value"]
    p=walk(family,cfg,take)
    if index!=len(actions): raise ValueError("Unused construction actions")
    return p
def action_match(p,q):
    if p["grammar"]!=q["grammar"] or len(p["segments"])!=len(q["segments"]): return False
    return all(a["mode"]==b["mode"] and np.isclose(a["duration_s"],b["duration_s"],rtol=1e-10,atol=1e-7)
               and np.allclose(a["coeff"],b["coeff"],rtol=1e-10,atol=1e-9) and np.allclose(phase(a),phase(b),rtol=0,atol=1e-10)
               for a,b in zip(p["segments"],q["segments"]))
def feature_context(prefix,kind,count,cont,max_actions,bins):
    arr=np.zeros(3*max_actions+len(KINDS)+3,dtype=np.float32)
    for i,a in enumerate(prefix):
        arr[3*i:3*i+3]=[(1+KINDS.index(a["kind"]))/len(KINDS),float(a["value"]),float(a["continuous"])]
    arr[3*max_actions+KINDS.index(kind)]=1.
    arr[-3:]=[len(prefix)/max_actions,count/bins,float(cont)]
    return arr
class FlowPolicy:
    def __init__(self,family,cfg,seed):
        import torch
        from torch import nn
        torch.manual_seed(int(seed)); self.f=family; self.cfg=copy.deepcopy(cfg); self.bins=int(cfg["search"]["flow_bins"])
        self.max_actions=grammar_config(cfg)["max_segments"]*(6+len(coefficient_bounds(family,"I",cfg)))+2
        n=3*self.max_actions+len(KINDS)+3
        self.model=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,self.bins))
        self.logZ=nn.Parameter(torch.tensor(0.)); self.opt=torch.optim.Adam(list(self.model.parameters())+[self.logZ],lr=float(cfg["search"]["flow_lr"]))
    def _state(self,prefix,k,c,cont): return feature_context(prefix,k,c,cont,self.max_actions,self.bins)
    def sample(self,rng,epsilon=None):
        import torch
        epsilon=float(self.cfg["search"]["flow_epsilon"] if epsilon is None else epsilon); seq=[]
        def draw(k,c,cont):
            x=self._state(seq,k,c,cont)
            with torch.no_grad():
                logits=self.model(torch.from_numpy(x))[:c]; probs=torch.softmax(logits,0).numpy().astype(float)
            probs=(1-epsilon)*probs+epsilon/c; j=int(rng.choice(c,p=probs/probs.sum()))
            v=float((j+rng.uniform(1e-10,1-1e-10))/c) if cont else j
            seq.append(dict(kind=k,count=c,continuous=cont,value=v)); return v
        p=walk(self.f,self.cfg,draw); return p,seq
    def fit(self,rows,rng):
        """Off-policy trajectory balance on exact evaluated construction paths.
        Tree backward probability is 1 in normalized action coordinates.
        Target dP/dP0 proportional exp(beta*utility). Each continuous bin
        residual has identical uniform conditional density under P0 and PF,
        hence log density ratio = log p(bin) + log(number of bins).
        """
        import torch
        t=time.perf_counter(); x=[]; target=[]; count=[]; groups=[]; rewards=[]; excluded=0
        # Exact original paths, never truncated executed programs as reward labels.
        for row in rows:
            p=row["protocol"]
            try:
                actions=row.get("flow_actions") or encode_actions(p,self.cfg)
                replay=decode_actions(self.f,actions,self.cfg)
                if not action_match(replay,p): raise ValueError("Replay mismatch")
            except (ValueError,KeyError,TypeError,OverflowError):
                excluded+=1; continue
            rid=len(rewards); rewards.append(float(self.cfg["search"]["flow_beta"]*row["reward"]))
            prefix=[]
            for a in actions:
                c=int(a["count"]); v=float(a["value"]); j=min(c-1,int(v*c)) if a["continuous"] else int(v)
                x.append(self._state(prefix,a["kind"],c,a["continuous"])); target.append(j); count.append(c); groups.append(rid); prefix.append(a)
        if not rewards: raise RuntimeError("No exact GFlowNet replay paths")
        xt=torch.as_tensor(np.asarray(x),dtype=torch.float32); yt=torch.tensor(target); ct=torch.tensor(count); gt=torch.tensor(groups); rt=torch.tensor(rewards,dtype=torch.float32)
        masks=torch.arange(self.bins)[None,:]<ct[:,None]; losses=[]
        # All evaluated paths are used, balanced by trajectory (not token count).
        for _ in range(int(self.cfg["search"]["flow_steps"])):
            self.opt.zero_grad(); logits=self.model(xt).masked_fill(~masks,-1e9)
            lp=torch.log_softmax(logits,1)[torch.arange(len(yt)),yt]+torch.log(ct.float())
            sums=torch.zeros(len(rewards)).scatter_add_(0,gt,lp)
            loss=((self.logZ+sums-rt)**2).mean()
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite trajectory balance loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(list(self.model.parameters())+[self.logZ],10.); self.opt.step(); losses.append(float(loss.detach()))
        return dict(replay_count=len(rewards),excluded_off_support=excluded,loss=losses,final_loss=losses[-1],logZ=float(self.logZ.detach()),fit_s=time.perf_counter()-t)
