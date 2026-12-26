"""Direct-waveform masked, multiscale GFlowNet; hybrid terminal reference measure.

At each generation freeze a finite catalogue of unique physical layouts (mode
blocks, continuous durations and explicit node times) drawn from the broad
V1 layout prior and evaluated parents. A trainable categorical root chooses a
layout. Each following action fills one disjoint *group* of samples anywhere
in it, using a conditional mixture of product densities (continuous in bins,
plus endpoint atoms). A group can be removed irrespective of construction order.
Thus the same complete waveform has many legal paths and exact reverse weights.
The catalogue is an adaptive search restriction, not a claim of density
matching across the entire continuous layout space. Local masks start at
partial states reached by backward deletion; only complete measured
proposed waveforms are replayed, via legal root-to-terminal paths.
"""
from __future__ import annotations
import math, copy
import numpy as np
import torch
from torch import nn
from direct_space import (sample_protocol, proposal_parent, intensity, physical,
                          validate_protocol, duration, protocol, block)
EPS=1e-8
AT=.01

def layout_key(p):
    return tuple((b["mode"],tuple(float(v) for v in b["t_s"])) for b in p["segments"])

def layout(p,c):
    """Disjoint global anchor group and contiguous fine-window groups."""
    h=duration(p); rows=[]; groups=[]; anchors=[]; offset=0; t0=0.
    for bi,b in enumerate(p["segments"]):
        ts=np.asarray(b["t_s"],float); d=float(b["duration_s"]); n=len(ts)
        nodes=np.arange(offset,offset+n)
        # Endpoints, middle, and one more widely separated point in long blocks.
        a=np.unique(np.r_[0,n-1,(n-1)//2, (n-1)//4,3*(n-1)//4] if n>=10 else np.r_[0,n-1,(n-1)//2]).astype(int)
        anchors.extend(nodes[a].tolist()); rest=[i for i in range(n) if i not in set(a)]
        # Split into contiguous local windows (max 5 samples per action).
        for j in rest:
            if j==rest[0] or j-1 not in rest or len(groups[-1])>=5:groups.append([])
            groups[-1].append(int(nodes[j]))
        for j,t in enumerate(ts):
            rows.append([(t0+t)/h,t/d,h/c["grammar"]["max_horizon_s"],d/h,float(b["mode"]=="V"),bi/max(1,len(p["segments"])-1),float(j in a),len(p["segments"])/c["grammar"]["max_segments"]])
        offset+=n;t0+=d
    groups=[anchors]+groups
    assert sorted(sum(groups,[]))==list(range(offset))
    ds=np.array([b["duration_s"] for b in p["segments"]])/h
    topo=np.array([h/c["grammar"]["max_horizon_s"],len(ds)/c["grammar"]["max_segments"],p["segments"][0]["mode"]=="V",offset/(c["grammar"]["max_horizon_s"]/c["grammar"]["sample_spacing_s"]*3+4*c["grammar"]["max_segments"]),ds.min(),ds.max(),np.std(ds),sum(b["duration_s"] for b in p["segments"] if b["mode"]=="V")/h],np.float32)
    return dict(p=copy.deepcopy(p),features=np.asarray(rows,np.float32),groups=groups,topology=topo,key=layout_key(p))

def values(p,c):
    return np.concatenate([intensity(b["mode"],b["values"],c) for b in p["segments"]]).clip(0,1)

def to_protocol(L,q,c):
    bs=[];off=0
    for b in L["p"]["segments"]:
        n=len(b["t_s"]);bs.append(block(b["mode"],b["t_s"],physical(b["mode"],q[off:off+n],c),c));off+=n
    p=protocol(bs);validate_protocol(p,c);return p

class Model(nn.Module):
    def __init__(self,bins,hidden=48,mix=3):
        super().__init__();self.bins=bins;self.mix=mix
        self.root=nn.Sequential(nn.Linear(8,hidden),nn.SiLU(),nn.Linear(hidden,1))
        self.embed=nn.Sequential(nn.Linear(10,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(3*hidden,hidden),nn.SiLU())
        self.node=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU())
        self.pick=nn.Linear(hidden,1);self.component=nn.Linear(hidden,mix)
        self.amplitude=nn.Linear(hidden,mix*(bins+2))
        self.logZ=nn.Parameter(torch.zeros(()))
    def forward(self,feat,q,assigned,valid,groupmat):
        x=self.embed(torch.cat([feat,q.unsqueeze(-1),assigned.unsqueeze(-1)],-1))
        valid=valid.unsqueeze(-1);known=assigned.unsqueeze(-1)*valid
        ctx=self.context(torch.cat([(x*valid).sum(1)/valid.sum(1).clamp_min(1),(x*known).sum(1)/known.sum(1).clamp_min(1),
                                     torch.where(valid>0,x,torch.full_like(x,-1e5)).amax(1)],-1))
        h=self.node(torch.cat([x,ctx[:,None,:].expand_as(x)],-1))
        counts=groupmat.sum(-1).clamp_min(1)
        g=groupmat@h/counts.unsqueeze(-1)
        scores=self.pick(g).squeeze(-1)
        bias=torch.zeros_like(scores);bias[:,0]=(assigned.sum(1)==0).float()*.8
        return scores+bias,self.component(g),self.amplitude(h).reshape(*h.shape[:2],self.mix,self.bins+2)

def _batch(states):
    # Each state is (layout, values (with arbitrary values for unassigned), assigned groups).
    B=len(states);N=max(len(L["features"]) for L,_,_ in states);G=max(len(L["groups"]) for L,_,_ in states)
    feat=np.zeros((B,N,8),np.float32);qs=np.zeros((B,N),np.float32);known=np.zeros_like(qs);valid=np.zeros_like(qs)
    mat=np.zeros((B,G,N),np.float32);legal=np.zeros((B,G),bool)
    for i,(L,q,filled) in enumerate(states):
        n=len(q);feat[i,:n]=L["features"];valid[i,:n]=1
        for j,idx in enumerate(L["groups"]):
            mat[i,j,idx]=1
            if j in filled:known[i,idx]=1;qs[i,idx]=q[idx]
            else:legal[i,j]=True
    return tuple(torch.from_numpy(a) for a in (feat,qs,known,valid,mat,legal))

def _logdensity(logits,q,bins):
    """Log densities w.r.t normalized reference: .01 atoms at 0,1 + .98 Uniform."""
    q=torch.as_tensor(q,dtype=torch.float32)
    cat=torch.where(q<=EPS,torch.zeros_like(q,dtype=torch.long),
         torch.where(q>=1-EPS,torch.full_like(q,bins+1,dtype=torch.long),(q*bins).long().clamp(0,bins-1)+1))
    # logits shape [n,mix,bins+2]; gather per node, mixture component.
    logp=torch.log_softmax(logits,-1).gather(-1,cat[:,None,None].expand(-1,logits.shape[1],1)).squeeze(-1)
    factor=torch.where((cat==0)|(cat==bins+1),torch.full_like(q,-math.log(AT)),torch.full_like(q,math.log(bins/(1-2*AT))))
    return (logp+factor[:,None]).sum(0)

def _draw(logits,rng,eps=0.):
    l=np.asarray(logits,float);p=np.exp(l-l.max());p=p/p.sum()
    p=(1-eps)*p+eps/len(p)
    return int(rng.choice(len(p),p=p))

class MaskedFlow:
    def __init__(self,c,seed):
        self.c=c;self.s=c["search"];torch.manual_seed(int(seed));torch.set_num_threads(1)
        self.model=Model(int(self.s["flow_bins"]));self.opt=torch.optim.Adam(self.model.parameters(),lr=float(self.s["flow_lr"]))
        self.catalog=[];self.index={};self.rng=np.random.default_rng(int(seed)+77)
    def add(self,p):
        k=layout_key(p)
        if k not in self.index:self.index[k]=len(self.catalog);self.catalog.append(layout(p,self.c))
        return self.index[k]
    def freeze_catalog(self,history,parents,rng):
        # Include every measured proposed layout (replay support), exact parent layouts
        # after proposal-only repair, and an independent fresh global layout prior.
        self.catalog=[];self.index={}
        for r in history:self.add(r["protocol"])
        for r in parents:
            try:self.add(proposal_parent(r.get("executed_protocol") if r["target_reached"] else r["protocol"],self.c))
            except (ValueError,TypeError,KeyError):pass
        for _ in range(int(self.s.get("flow_fresh_layouts",32))):self.add(sample_protocol("direct",self.c,rng))
        assert self.catalog
    def _root_logits(self):
        return self.model.root(torch.as_tensor(np.stack([L["topology"] for L in self.catalog]))).squeeze(-1)
    def train_replay(self,history,rng):
        # Measured rewards only; all terminal failures remain observations.
        B=min(int(self.s.get("flow_replay_batch",8)),len(history));steps=int(self.s["flow_steps"]);losses=[];resids=[]
        reward=np.asarray([r["reward"] for r in history]);rank=np.argsort(np.argsort(reward));weights=(rank+1.)**.6;weights/=weights.sum()
        for _ in range(steps):
            sel=rng.choice(len(history),size=B,replace=False,p=.5*weights+.5/len(history))
            states=[];specs=[];targets=[];roots=[]
            for j,ix in enumerate(sel):
                r=history[int(ix)];li=self.index[layout_key(r["protocol"])];L=self.catalog[li];q=values(r["protocol"],self.c);filled=set()
                order=rng.permutation(len(L["groups"]))
                roots.append(li);targets.append(float(self.s["flow_beta"])*float(r["reward"]))
                for k,g in enumerate(order):
                    g=int(g);states.append((L,q,filled.copy()));specs.append((j,g,L["groups"][g],q[L["groups"][g]],k+1));filled.add(g)
            feat,qs,known,valid,mat,legal=_batch(states)
            picks,mixes,amps=self.model(feat,qs,known,valid,mat)
            logchoose=torch.log_softmax(picks.masked_fill(~legal,-1e9),-1)
            terms=[];owners=[]
            for i,(j,g,inds,q,k) in enumerate(specs):
                lp=_logdensity(amps[i,inds],q,self.model.bins)
                density=torch.logsumexp(torch.log_softmax(mixes[i,g],-1)+lp,0)
                terms.append(logchoose[i,g]+density+math.log(k));owners.append(j) # PB=1/k
            root_lp=torch.log_softmax(self._root_logits(),0)[roots]
            total=torch.zeros(B).index_add(0,torch.as_tensor(owners),torch.stack(terms))
            # Uniform root reference over frozen catalogue; density ratio +log K.
            residual=self.model.logZ+root_lp+math.log(len(self.catalog))+total-torch.as_tensor(targets,dtype=torch.float32)
            loss=residual.square().mean();self.opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.);self.opt.step()
            losses.append(float(loss.detach()));resids.append(float(residual.detach().abs().mean()))
        if not np.isfinite(losses).all():raise RuntimeError("Nonfinite masked flow TB loss")
        return dict(tb_loss=float(np.mean(losses)),tb_last=losses[-1],tb_abs_residual=float(np.mean(resids)),logZ=float(self.model.logZ.detach()),replay_steps=steps,catalogue_size=len(self.catalog))
    def _mask(self,L,q,kind,rng):
        groups=L["groups"];n=len(groups)
        if kind=="global":return set()
        # Small contiguous temporal neighborhood; coarse group optional only for
        # large reconstruction. If all nodes are anchors, reconstruct the group.
        frac=rng.uniform(.15,.40) if kind=="local" else rng.uniform(.55,.90)
        k=max(1,min(n,int(np.ceil(n*frac))))
        centers=np.asarray([L["features"][idx,0].mean() for idx in groups])
        center=rng.uniform(0,1)
        eligible=np.arange(n) if kind=="large" or n==1 else np.arange(1,n)
        drop=eligible[np.argsort(np.abs(centers[eligible]-center))[:k]].tolist()
        if kind=="large" and 0 not in drop and rng.random()<.5:drop.append(0)
        return set(range(n))-set(drop)
    @torch.no_grad()
    def propose(self,kind,rng,parent=None):
        eps=float(self.s["flow_epsilon"])
        if parent is None or kind=="global":
            li=_draw(self._root_logits().numpy(),rng,eps);L=self.catalog[li];q=np.zeros(len(L["features"]));filled=set();kind="global";pid=None
        else:
            p=proposal_parent(parent["executed_protocol"] if parent["target_reached"] else parent["protocol"],self.c)
            li=self.index[layout_key(p)];L=self.catalog[li];q=values(p,self.c);filled=self._mask(L,q,kind,rng);pid=parent["candidate_id"]
        original=filled.copy();order=[];resynth=[i for j,idx in enumerate(L["groups"]) if j not in filled for i in idx]
        while len(filled)<len(L["groups"]):
            feat,qs,known,valid,mat,legal=_batch([(L,q,filled)])
            picks,mixes,amps=self.model(feat,qs,known,valid,mat)
            avail=np.flatnonzero(legal.numpy()[0]);g=int(avail[_draw(picks[0,avail].numpy(),rng,eps)])
            comp=_draw(mixes[0,g].numpy(),rng,eps);idx=L["groups"][g]
            for i in idx:
                cat=_draw(amps[0,i,comp].numpy(),rng,eps)
                q[i]=0. if cat==0 else (1. if cat==self.model.bins+1 else (cat-1+rng.uniform(EPS,1-EPS))/self.model.bins)
            filled.add(g);order.append(g)
        p=to_protocol(L,q,self.c)
        return p,dict(operator="flow_"+kind,requested_operator="flow_"+kind,parents=[] if pid is None else [pid],
                     flow_layout_index=li,flow_group_count=len(L["groups"]),flow_group_order=order,flow_initial_groups=sorted(original),
                     flow_regenerated_fraction=len(resynth)/len(q),flow_regenerated_time_min=float(L["features"][resynth,0].min()*duration(p)/60),
                     flow_regenerated_time_max=float(L["features"][resynth,0].max()*duration(p)/60),
                     flow_regenerated_times_normalized=L["features"][resynth,0].tolist())
