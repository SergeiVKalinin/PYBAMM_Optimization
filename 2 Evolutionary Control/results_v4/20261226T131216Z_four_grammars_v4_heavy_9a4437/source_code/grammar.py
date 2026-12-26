"""Exact time-restriction algebra for typed, variable-duration waveform programs."""
from __future__ import annotations
import copy, hashlib, json
import numpy as np
GRAMMARS=("hold","ramp","lagrange","fourier")
GRAMMAR_DEFAULTS=dict(max_segments=8,min_duration_s=60.,max_duration_s=10800.,max_horizon_s=10800.,
    current_bounds_A=[-15.,0.],voltage_bounds_V=[3.4,5.],voltage_max_V=5.,lagrange_degree=3,
    fourier_harmonics=2,fourier_amplitude_fraction=.20,parameter_mutation_fraction=.10,decode_points=17,
    phase_partial_probability=.25)
def grammar_config(config): return {**GRAMMAR_DEFAULTS,**config.get("grammar",{})}
def chebyshev_nodes(degree):
    if degree<1: raise ValueError("Lagrange degree must be positive")
    return (1-np.cos(np.pi*np.arange(degree+1)/degree))/2
def coefficient_count(family,cfg):
    g=grammar_config(cfg)
    return {"hold":1,"ramp":2,"lagrange":int(g["lagrange_degree"])+1,"fourier":2+2*int(g["fourier_harmonics"])}[family]
def mode_bounds(mode,cfg):
    g=grammar_config(cfg)
    return np.asarray(g[{"I":"current_bounds_A","V":"voltage_bounds_V"}[mode]],float)
def coefficient_bounds(family,mode,cfg):
    lo,hi=mode_bounds(mode,cfg); n=coefficient_count(family,cfg)
    bounds=np.tile([lo,hi],(n,1))
    if family=="fourier":
        amp=grammar_config(cfg)["fourier_amplitude_fraction"]*(hi-lo)
        bounds[2:]=[-amp,amp]
    return bounds
def phase(s): return tuple(map(float,s.get("phase",[0.,1.])))
def segment_value(segment,family,tau):
    x=np.asarray(tau,float); c=np.asarray(segment["coeff"],float)
    if family=="hold": y=np.zeros_like(x)+c[0]
    elif family=="ramp": y=c[0]+(c[1]-c[0])*x
    elif family=="lagrange":
        nodes=chebyshev_nodes(len(c)-1); y=np.zeros_like(x)
        for j,v in enumerate(c):
            basis=np.ones_like(x)
            for k,node in enumerate(nodes):
                if k!=j: basis *= (x-node)/(nodes[j]-node)
            y+=v*basis
    elif family=="fourier":
        a,b=phase(segment); x=a+(b-a)*x
        y=c[0]+(c[1]-c[0])*x
        for k in range(1,(len(c)-2)//2+1):
            y+=c[2*k]*np.sin(2*np.pi*k*x)+c[2*k+1]*(np.cos(2*np.pi*k*x)-1)
    else: raise ValueError(family)
    return float(y) if y.ndim==0 else y
def constant_segment(mode,duration_s,value,family,cfg):
    n=coefficient_count(family,cfg)
    c=[float(value)]*n if family!="fourier" else [float(value)]*2+[0.]*(n-2)
    s=dict(mode=mode,duration_s=float(duration_s),coeff=c)
    if family=="fourier": s["phase"]=[0.,1.]
    return s
def execution_segments(p,cfg): return [dict(copy.deepcopy(s),stage="waveform") for s in p["segments"]]
def duration(p): return float(sum(s["duration_s"] for s in p["segments"]))
def validate_protocol(p,cfg,executed=False):
    g=grammar_config(cfg); f=p["grammar"]; segs=p["segments"]
    if f not in GRAMMARS or not (int(executed)==0 and 1<=len(segs)<=g["max_segments"] or executed and 0<=len(segs)<=g["max_segments"]):
        raise ValueError("Invalid grammar/segment count")
    for s in segs:
        if s["mode"] not in ("I","V") or len(s["coeff"])!=coefficient_count(f,cfg) or not np.all(np.isfinite(s["coeff"])):
            raise ValueError("Invalid segment mode or coefficients")
        d=float(s["duration_s"])
        if not np.isfinite(d) or d<=0 or d>g["max_duration_s"]+1e-6 or (not executed and d<g["min_duration_s"]-1e-7):
            raise ValueError("Invalid segment duration")
        if f=="fourier":
            a,b=phase(s)
            if not (0<=a<b<=1): raise ValueError("Invalid Fourier phase interval")
    if duration(p)>g["max_horizon_s"]+1e-6: raise ValueError("Horizon exceeded")
    return True
def protocol_key(p):
    z={"grammar":p["grammar"],"segments":[{"mode":s["mode"],"duration_s":round(float(s["duration_s"]),10),
        "coeff":[round(float(v),10) for v in s["coeff"]],**({"phase":[round(v,14) for v in phase(s)]} if p["grammar"]=="fourier" else {})} for s in p["segments"]]}
    return hashlib.sha256(json.dumps(z,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def restrict_segment(s,f,a,b,cfg):
    """Preserve command exactly on original normalized interval [a,b]."""
    a,b=float(a),float(b)
    if not 0<=a<b<=1: raise ValueError("Invalid restriction interval")
    out=copy.deepcopy(s); out["duration_s"]=float(s["duration_s"]*(b-a))
    if f=="hold": pass
    elif f=="ramp": out["coeff"]=[segment_value(s,f,a),segment_value(s,f,b)]
    elif f=="lagrange":
        nodes=chebyshev_nodes(len(s["coeff"])-1)
        out["coeff"]=segment_value(s,f,a+(b-a)*nodes).tolist()
    elif f=="fourier":
        u,v=phase(s); out["phase"]=[u+(v-u)*a,u+(v-u)*b]
    return out
def truncate_protocol(p,elapsed_s,cfg):
    """Return exact executed prefix up to elapsed time. Drop unused segments."""
    t=float(elapsed_s); remain=max(0.,min(t,duration(p))); out={"grammar":p["grammar"],"segments":[]}
    for s in p["segments"]:
        d=float(s["duration_s"])
        if remain<=1e-9: break
        if remain>=d-1e-8: out["segments"].append(copy.deepcopy(s)); remain-=d
        else: out["segments"].append(restrict_segment(s,p["grammar"],0.,remain/d,cfg)); break
    validate_protocol(out,cfg,executed=True); return out
def fit_segment(mode,d,family,fun,cfg):
    n=coefficient_count(family,cfg); x=np.linspace(0,1,257); y=np.asarray(fun(x),float)+np.zeros_like(x)
    if family=="hold": c=[float(np.trapezoid(y,x))]
    elif family=="ramp": c=[float(fun(0.)),float(fun(1.))]
    elif family=="lagrange": c=np.asarray(fun(chebyshev_nodes(n-1)),float).tolist()
    else:
        a,b=float(fun(0.)),float(fun(1.)); cols=[]
        for k in range(1,(n-2)//2+1): cols.extend([np.sin(2*np.pi*k*x),np.cos(2*np.pi*k*x)-1])
        c=[a,b,*np.linalg.lstsq(np.column_stack(cols),y-a-(b-a)*x,rcond=None)[0].tolist()]
    s=dict(mode=mode,duration_s=float(d),coeff=c)
    if family=="fourier": s["phase"]=[0.,1.]
    return s,float(np.sqrt(np.mean((segment_value(s,family,x)-y)**2)))
def merge_segments(a,b,f,cfg):
    if a["mode"]!=b["mode"]: raise ValueError("Cannot merge unlike modes")
    d=a["duration_s"]+b["duration_s"]; q=a["duration_s"]/d
    if f=="fourier" and a["coeff"]==b["coeff"]:
        u,v=phase(a); w,z=phase(b)
        if abs(v-w)<1e-12 and abs((v-u)/(z-u)-q)<1e-10:
            s=copy.deepcopy(a); s.update(duration_s=d,phase=[u,z]); return s,0.
    def fun(x):
        xx=np.asarray(x); return np.where(xx<q,segment_value(a,f,xx/q),segment_value(b,f,(xx-q)/(1-q)))
    return fit_segment(a["mode"],d,f,fun,cfg)
def repair_durations(p,cfg):
    """Only proposed offspring are repaired; NEVER use on executed waveforms."""
    p=copy.deepcopy(p); g=grammar_config(cfg); lo=g["min_duration_s"]; h=g["max_horizon_s"]; hi=min(h,g["max_duration_s"])
    maxn=min(int(g["max_segments"]),int(h//lo))
    if not p["segments"] or maxn<1: raise ValueError("Nonempty proposal required")
    old=p["segments"]; p["segments"]=old[:maxn]; d0=np.array([s["duration_s"] for s in p["segments"]],float)
    d=np.clip(d0,lo,hi); n=len(d)
    if d.sum()>h:
        free=d-lo; d=lo+free*(h-n*lo)/max(free.sum(),1e-12)
    for s,v in zip(p["segments"],d): s["duration_s"]=float(v)
    return p,bool(len(old)!=len(d) or not np.allclose(d0,d,rtol=0,atol=1e-8))
def random_segment(f,cfg,rng,mode=None,max_duration=None):
    g=grammar_config(cfg); m=mode or ("I" if rng.random()<.5 else "V"); bounds=coefficient_bounds(f,m,cfg)
    hi=min(g["max_duration_s"],g["max_horizon_s"] if max_duration is None else max_duration)
    s=dict(mode=m,duration_s=float(rng.uniform(g["min_duration_s"],hi)),coeff=rng.uniform(bounds[:,0],bounds[:,1]).tolist())
    if f=="fourier":
        if rng.random()<g["phase_partial_probability"]:
            a=float(rng.uniform(0,.9)); b=float(rng.uniform(a,1)); s["phase"]=[a,b]
        else: s["phase"]=[0.,1.]
    return s
def sample_protocol(f,cfg,rng):
    g=grammar_config(cfg); h=g["max_horizon_s"]; lo=g["min_duration_s"]
    n=int(rng.integers(1,min(g["max_segments"],int(h//lo))+1))
    total=float(rng.uniform(n*lo,h)); d=lo+(total-n*lo)*rng.dirichlet(np.ones(n))
    ss=[random_segment(f,cfg,rng) for _ in range(n)]
    for s,t in zip(ss,d): s["duration_s"]=float(t)
    p,_=repair_durations(dict(grammar=f,segments=ss),cfg); validate_protocol(p,cfg); return p
def make_initial_protocols(f,cfg,rng):
    """Matched constant-shaped anchors; no finishing-stage privilege."""
    g=grammar_config(cfg); n=int(cfg["search"]["initial_size"]); h=g["max_horizon_s"]
    candidates=[]
    def add(spec):
        if any(d<g["min_duration_s"] for _,d,_ in spec) or sum(d for _,d,_ in spec)>h+1e-8 or len(spec)>g["max_segments"]: return
        ss=[constant_segment(m,d,np.clip(v,*mode_bounds(m,cfg)),f,cfg) for m,d,v in spec]
        p,_=repair_durations(dict(grammar=f,segments=ss),cfg); candidates.append(p)
    for m,v in [("I",-2),("I",-5),("V",3.9),("V",4.05),("V",4.1),("I",-7.5),("V",4.2),("V",4.5),("I",-3),("I",-10),("V",3.7),("V",5.),("I",-4),("I",-6),("I",-12),("V",4.7)]:
        add([(m,h,v)])
    for i,v in [(-3,4.1),(-5,4.1),(-7.5,4.05),(-6,4.2)]:
        for t in [900.,1800.]:
            if h-t>=g["min_duration_s"]: add([("I",t,i),("V",h-t,v)])
    out=[]; seen=set()
    for p in candidates:
        k=protocol_key(p)
        if k not in seen: out.append(p); seen.add(k)
        if len(out)==n: return out
    while len(out)<n:
        p=sample_protocol("hold",cfg,rng); p,_=convert_protocol(p,f,cfg); k=protocol_key(p)
        if k not in seen: out.append(p); seen.add(k)
    return out
def convert_protocol(p,f,cfg):
    if p["grammar"]==f: return copy.deepcopy(p),0.
    out=[]; errors=[]
    for s in p["segments"]:
        c=np.asarray(s["coeff"]); old=p["grammar"]
        const=(np.all(c==c[0]) if old!="fourier" else c[0]==c[1] and np.all(c[2:]==0))
        if const: u,e=constant_segment(s["mode"],s["duration_s"],c[0],f,cfg),0.
        else: u,e=fit_segment(s["mode"],s["duration_s"],f,lambda x:segment_value(s,old,x),cfg)
        out.append(u); errors.append(e)
    return dict(grammar=f,segments=out),max(errors,default=0.)
def mutate_protocol(parent,cfg,rng,operator=None):
    p=copy.deepcopy(parent); f=p["grammar"]; ss=p["segments"]; g=grammar_config(cfg)
    if not ss: return sample_protocol(f,cfg,rng),dict(operator="immigrant",duration_bounds_applied=False)
    i=int(rng.integers(len(ss))); n=len(ss)
    choices=["levels","duration","global_duration","mode"]
    insert=n<min(g["max_segments"],int(g["max_horizon_s"]//g["min_duration_s"]))
    splits=[j for j,s in enumerate(ss) if s["duration_s"]>=2*g["min_duration_s"]]
    merges=[j for j in range(n-1) if ss[j]["mode"]==ss[j+1]["mode"]]
    if insert: choices+=["insert","extend"]
    if insert and splits: choices+=["split"]
    if n>1: choices+=["delete","reorder"]
    if merges: choices+=["merge"]
    if f=="fourier": choices+=["phase"]
    op=operator if operator in choices else str(rng.choice(choices))
    error=0.; s=ss[i]
    if op in ("insert","extend"): ss.insert(n if op=="extend" else int(rng.integers(n+1)),random_segment(f,cfg,rng))
    elif op=="delete": ss.pop(i)
    elif op=="split":
        i=int(rng.choice(splits)); s=ss[i]; a=g["min_duration_s"]/s["duration_s"]; q=float(rng.uniform(a,1-a))
        ss[i:i+1]=[restrict_segment(s,f,0,q,cfg),restrict_segment(s,f,q,1,cfg)]
    elif op=="merge":
        i=int(rng.choice(merges)); u,error=merge_segments(ss[i],ss[i+1],f,cfg); ss[i:i+2]=[u]
    elif op=="reorder":
        j=int(rng.choice([j for j in range(n) if j!=i])); ss[i],ss[j]=ss[j],ss[i]
    elif op=="duration": s["duration_s"]*=float(np.exp(rng.normal(0,.4)))
    elif op=="global_duration":
        scale=float(np.exp(rng.normal(0,.35)))
        for s in ss: s["duration_s"]*=scale
    elif op=="mode":
        old=coefficient_bounds(f,s["mode"],cfg); s["mode"]="V" if s["mode"]=="I" else "I"; new=coefficient_bounds(f,s["mode"],cfg)
        # Preserve normalized command/sign convention of parameter domains.
        s["coeff"]=(new[:,0]+(np.asarray(s["coeff"])-old[:,0])/(old[:,1]-old[:,0])*(new[:,1]-new[:,0])).tolist()
    elif op=="phase":
        a,b=phase(s)
        if rng.random()<.2: s["phase"]=[0.,1.]
        else:
            a=float(np.clip(a+rng.normal(0,.12),0.,.999999))
            span=float(np.clip((b-phase(s)[0])*np.exp(rng.normal(0,.35)),1e-8,1-a))
            s["phase"]=[a,a+span]
    else:
        bounds=coefficient_bounds(f,s["mode"],cfg); c=np.asarray(s["coeff"],float)
        ix=rng.choice(len(c),size=int(rng.integers(1,len(c)+1)),replace=False)
        c[ix]=np.clip(c[ix]+rng.normal(0,g["parameter_mutation_fraction"]*(bounds[ix,1]-bounds[ix,0])),bounds[ix,0],bounds[ix,1])
        s["coeff"]=c.tolist()
    p,repair=repair_durations(p,cfg); validate_protocol(p,cfg)
    return p,dict(operator=op,approximation_rmse=error,duration_bounds_applied=repair)
def crossover_protocol(a,b,cfg,rng,operator=None):
    f=a["grammar"]; assert f==b["grammar"]; aa=a["segments"]; bb=b["segments"]
    if not aa or not bb: return sample_protocol(f,cfg,rng),dict(operator="immigrant")
    choices=["block","within"]
    matching=[(i,j) for i,s in enumerate(aa) for j,t in enumerate(bb) if s["mode"]==t["mode"]]
    if matching: choices+=["coefficients"]
    op=operator if operator in choices else str(rng.choice(choices)); cuts=None
    if op=="block":
        i=int(rng.integers(1,len(aa)+1)); j=int(rng.integers(len(bb))); ss=copy.deepcopy(aa[:i]+bb[j:]); cuts=[i,j]
    elif op=="within":
        i=int(rng.integers(len(aa))); j=int(rng.integers(len(bb))); q,r=rng.uniform(.2,.8,2)
        ss=copy.deepcopy(aa[:i])+[restrict_segment(aa[i],f,0,q,cfg),restrict_segment(bb[j],f,r,1,cfg)]+copy.deepcopy(bb[j+1:]); cuts=[i,float(q),j,float(r)]
    else:
        i,j=matching[int(rng.integers(len(matching)))]; ss=copy.deepcopy(aa); c=np.array(aa[i]["coeff"]); d=np.array(bb[j]["coeff"]); mask=rng.random(len(c))<.5
        if not mask.any(): mask[int(rng.integers(len(c)))]=True
        c[mask]=d[mask]; ss[i]["coeff"]=c.tolist(); cuts=[i,j]
    p,repair=repair_durations(dict(grammar=f,segments=ss),cfg); validate_protocol(p,cfg)
    return p,dict(operator="crossover_"+op,cuts=cuts,approximation_rmse=0.,duration_bounds_applied=repair)
def encode_protocol(p,cfg):
    """Decoded, unclipped and applied samples + typed segment durations, padded.
    Only planned waveform information is supplied (no physical trajectory leakage)."""
    g=grammar_config(cfg); n=int(g["decode_points"]); tau=np.linspace(0,1,n); rows=[]
    for s in p["segments"]:
        lo,hi=mode_bounds(s["mode"],cfg); raw=segment_value(s,p["grammar"],tau)
        applied=np.minimum(raw,g["voltage_max_V"]) if s["mode"]=="V" else raw
        rows.append([1.,float(s["mode"]=="I"),float(s["mode"]=="V"),s["duration_s"]/g["max_horizon_s"],
            *((raw-lo)/(hi-lo)),*((applied-lo)/(hi-lo))])
    rows.extend([[0.]*(4+2*n) for _ in range(g["max_segments"]-len(rows))])
    return np.r_[np.asarray(rows,float).ravel(),duration(p)/g["max_horizon_s"]].astype(np.float32)
