"""Fixed typed charging grammars. Negative current charges the PyBaMM cell.

Fourier segments use an affine endpoint term and a truncated Fourier series.
The exploratory prefix has independent endpoints. A separate evolvable CV finish
uses the remaining global time budget; voltage-controlled commands are capped
at Vmax in the evaluator, not by changing the raw coefficients.
"""
from __future__ import annotations
import copy
import hashlib
import json
import numpy as np

GRAMMARS = ("hold", "ramp", "lagrange", "fourier")
GRAMMAR_DEFAULTS = dict(max_segments=6, min_duration_s=60.0,
    max_duration_s=10800.0, max_horizon_s=10800.0,
    current_bounds_A=[-15.0,0.0], voltage_bounds_V=[3.4,5.0],
    voltage_max_V=5.0, finish_voltage_min_V=3.4, min_finish_budget_s=60.0,
    lagrange_degree=3, fourier_harmonics=2, fourier_amplitude_fraction=.20,
    parameter_mutation_fraction=.10, operator_regime="structural")

def grammar_config(config):
    return {**GRAMMAR_DEFAULTS, **config.get("grammar", {})}

def finish_bounds(config):
    g=grammar_config(config)
    return float(g["finish_voltage_min_V"]), float(g["voltage_max_V"])

def prefix_budget(config):
    g=grammar_config(config)
    h=float(g["max_horizon_s"]); reserve=float(g["min_finish_budget_s"])
    if not 0 < reserve <= h: raise ValueError("Require a positive CV time reserve within the global horizon")
    return h-reserve

def repair_finish_voltage(v,config):
    lo,hi=finish_bounds(config)
    if not np.isfinite(v) or lo>=hi: raise ValueError("Invalid finish voltage or proposal range")
    return float(np.clip(v,lo,hi))

def execution_segments(protocol,config):
    """Materialize the CV suffix; its duration is derived, not a gene."""
    g=grammar_config(config)
    prefix=[dict(copy.deepcopy(s),stage="exploration") for s in protocol["segments"]]
    remaining=float(g["max_horizon_s"])-sum(s["duration_s"] for s in prefix)
    if remaining <= 0: raise ValueError("No time reserved for CV finish")
    finish=constant_segment("V",remaining,protocol["finish_voltage_V"],protocol["grammar"],config)
    return prefix+[dict(finish,stage="cv_finish")]

def chebyshev_nodes(degree):
    if degree < 1:
        raise ValueError("Lagrange degree must be positive")
    return (1-np.cos(np.pi*np.arange(degree+1)/degree))/2

def coefficient_count(grammar, config):
    g=grammar_config(config)
    if grammar=="hold": return 1
    if grammar=="ramp": return 2
    if grammar=="lagrange": return int(g["lagrange_degree"])+1
    if grammar=="fourier": return 2+2*int(g["fourier_harmonics"])
    raise ValueError(f"Unknown grammar {grammar!r}")

def mode_bounds(mode, config):
    g=grammar_config(config)
    if mode=="I": return np.asarray(g["current_bounds_A"],float)
    if mode=="V": return np.asarray(g["voltage_bounds_V"],float)
    raise ValueError(f"Unknown mode {mode!r}")

def segment_value(segment, grammar, tau):
    """Evaluate the actual representation, including any interior overshoot."""
    x=np.asarray(tau,float); c=np.asarray(segment["coeff"],float)
    if grammar=="hold": result=np.zeros_like(x)+c[0]
    elif grammar=="ramp": result=c[0]+(c[1]-c[0])*x
    elif grammar=="lagrange":
        nodes=chebyshev_nodes(len(c)-1); result=np.zeros_like(x)
        for j,value in enumerate(c):
            term=np.ones_like(x)
            for k in range(len(c)):
                if k!=j: term *= (x-nodes[k])/(nodes[j]-nodes[k])
            result += value*term
    elif grammar=="fourier":
        result=c[0]+(c[1]-c[0])*x
        for k in range(1,(len(c)-2)//2+1):
            result += c[2*k]*np.sin(2*np.pi*k*x)
            result += c[2*k+1]*(np.cos(2*np.pi*k*x)-1)
    else: raise ValueError(f"Unknown grammar {grammar!r}")
    return float(result) if result.ndim==0 else result

def constant_segment(mode,duration_s,value,grammar,config):
    n=coefficient_count(grammar,config)
    coeff=([float(value)]*2+[0.0]*(n-2)) if grammar=="fourier" else [float(value)]*n
    return dict(mode=mode,duration_s=float(duration_s),coeff=coeff)

def fit_segment(mode,duration_s,grammar,function,config):
    """Project into the same grammar and report its physical approximation RMSE."""
    n=coefficient_count(grammar,config)
    x=np.linspace(0,1,max(129,16*n+1)); y=np.asarray(function(x),float)+np.zeros_like(x)
    if grammar=="hold": coeff=[float(np.trapezoid(y,x))]
    elif grammar=="ramp": coeff=[float(function(0.0)),float(function(1.0))]
    elif grammar=="lagrange": coeff=np.asarray(function(chebyshev_nodes(n-1)),float).tolist()
    else:
        a0,a1=float(function(0.0)),float(function(1.0)); columns=[]
        for k in range(1,(n-2)//2+1):
            columns.extend([np.sin(2*np.pi*k*x),np.cos(2*np.pi*k*x)-1])
        amplitudes=np.linalg.lstsq(np.column_stack(columns),y-a0-(a1-a0)*x,rcond=None)[0]
        coeff=[a0,a1,*amplitudes.tolist()]
    segment=dict(mode=mode,duration_s=float(duration_s),coeff=coeff)
    error=float(np.sqrt(np.mean((segment_value(segment,grammar,x)-y)**2)))
    return segment,error

def repair_durations(protocol,config):
    """Apply explicit duration-domain bounds, with no change to command values."""
    p=copy.deepcopy(protocol); g=grammar_config(config)
    lo,hi=float(g["min_duration_s"]),float(g["max_duration_s"])
    horizon=prefix_budget(config); n=len(p["segments"])
    if n==0: return p,False
    if n*lo>horizon: raise ValueError("Minimum segment durations exceed horizon")
    original=np.array([s["duration_s"] for s in p["segments"]],float)
    d=np.clip(original,lo,hi)
    if d.sum()>horizon:
        free=d-lo; d=lo+free*(horizon-n*lo)/max(free.sum(),1e-12)
    for s,v in zip(p["segments"],d): s["duration_s"]=float(v)
    return p,bool(not np.allclose(original,d))

def validate_protocol(protocol,config):
    g=grammar_config(config); family=protocol.get("grammar"); segments=protocol.get("segments",[])
    if family not in GRAMMARS: raise ValueError("Unknown grammar")
    if not 0<=len(segments)<=int(g["max_segments"]): raise ValueError("Invalid prefix segment count")
    v=protocol.get("finish_voltage_V",np.nan); lo,hi=finish_bounds(config)
    if not np.isfinite(v) or not lo-1e-9<=v<=hi+1e-9: raise ValueError("Invalid CV finishing voltage")
    for s in segments:
        if s.get("mode") not in ("I","V"): raise ValueError("Invalid control mode")
        if len(s.get("coeff",[]))!=coefficient_count(family,config): raise ValueError("Wrong coefficient count")
        if not np.all(np.isfinite(s["coeff"])): raise ValueError("Nonfinite coefficients")
        d=s.get("duration_s",np.nan)
        if not np.isfinite(d) or not g["min_duration_s"]-1e-8<=d<=g["max_duration_s"]+1e-8:
            raise ValueError("Duration outside grammar domain")
    if sum(s["duration_s"] for s in segments)>prefix_budget(config)+1e-6:
        raise ValueError("Protocol exceeds configured horizon")
    return True

def protocol_key(protocol):
    """Command identity at a declared 10-decimal serialization precision."""
    canonical=dict(grammar=protocol["grammar"],finish_voltage_V=round(float(protocol["finish_voltage_V"]),10),segments=[dict(mode=s["mode"],
        duration_s=round(float(s["duration_s"]),10),coeff=[round(float(v),10) for v in s["coeff"]])
        for s in protocol["segments"]])
    return hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def random_segment(grammar,config,rng,mode=None):
    g=grammar_config(config); mode=mode or ("I" if rng.random()<.65 else "V")
    lo,hi=mode_bounds(mode,config); n=coefficient_count(grammar,config)
    if grammar=="fourier":
        amp=g["fourier_amplitude_fraction"]*(hi-lo)
        coeff=[*rng.uniform(lo,hi,2).tolist(),*rng.uniform(-amp,amp,n-2).tolist()]
    else: coeff=rng.uniform(lo,hi,n).tolist()
    duration=float(rng.uniform(g["min_duration_s"],min(g["max_duration_s"],g["max_horizon_s"]/2)))
    return dict(mode=mode,duration_s=duration,coeff=coeff)

def sample_protocol(grammar,config,rng):
    g=grammar_config(config)
    capacity=min(int(g["max_segments"]),int(prefix_budget(config)//g["min_duration_s"]))
    n=int(rng.integers(0,capacity+1))
    segments=[random_segment(grammar,config,rng) for _ in range(n)]
    if n:
        # Sample the total exploratory duration independently of segment count.
        # Otherwise most long multi-segment proposals exhaust the CV reserve.
        lo=float(g["min_duration_s"]); total=float(rng.uniform(n*lo,prefix_budget(config)))
        weights=np.array([s["duration_s"] for s in segments]); weights/=weights.sum()
        for seg,w in zip(segments,weights): seg["duration_s"]=float(lo+w*(total-n*lo))
    p=dict(grammar=grammar,segments=segments,finish_voltage_V=float(rng.uniform(*finish_bounds(config))))
    p,_=repair_durations(p,config); validate_protocol(p,config)
    return p

def make_initial_protocols(grammar,config,rng):
    """Shared constant-shaped anchors including CV-only baselines at several voltages."""
    g=grammar_config(config); count=int(config.get("search",{}).get("initial_size",12))
    horizon=prefix_budget(config); ilow,ihigh=mode_bounds("I",config)
    anchors=[]
    def add(segments,finish):
        p=dict(grammar=grammar,segments=segments,finish_voltage_V=repair_finish_voltage(finish,config))
        p,_=repair_durations(p,config); anchors.append(p)
    def current_segment(current,duration):
        return constant_segment("I",duration,float(np.clip(current,ilow,ihigh)),grammar,config)
    if horizon>=g["min_duration_s"]:
        for current in [-2.,-3.,-5.,-7.5]:
            add([current_segment(current,horizon)],4.1)
    for voltage in [3.9,4.05,4.1]: add([],voltage)
    if horizon>=g["min_duration_s"]:
        for current,switch,voltage in [(-3.,1800.,4.1),(-5.,900.,4.1),(-7.5,600.,4.05)]:
            add([current_segment(current,min(switch,horizon))],voltage)
    # Explicit CV-only high-voltage anchors in LIGHT; no hand-tuned preference.
    for voltage in [4.5,5.0,4.0,4.2,4.7]: add([],voltage)
    if horizon>=g["min_duration_s"]:
        for current in [-4.,-6.,-10.,-12.]:
            add([current_segment(current,horizon)],4.1)
        for current in [-3.,-5.,-7.5]:
            for switch in [300.,900.,1800.]:
                add([current_segment(current,min(switch,horizon))],4.1)
    out=[]; seen=set()
    for p in anchors:
        validate_protocol(p,config)
        key=protocol_key(p)
        if key not in seen: out.append(p); seen.add(key)
        if len(out)==count: return out
    while len(out)<count:
        # Constant anchors must be exactly transferable among all four families.
        p=sample_protocol("hold",config,rng)
        p,_=convert_protocol(p,grammar,config)
        key=protocol_key(p)
        if key not in seen: out.append(p); seen.add(key)
    return out

def convert_protocol(protocol,grammar,config):
    """Convert shared initial anchors; evolutionary operators never use this."""
    old=protocol["grammar"]; result=dict(grammar=grammar,segments=[],finish_voltage_V=float(protocol["finish_voltage_V"])); errors=[]
    for s in protocol["segments"]:
        c=np.asarray(s["coeff"],float)
        constant=(bool(np.all(c==c[0])) if old!="fourier"
                  else bool(c[0]==c[1] and np.all(c[2:]==0.)))
        if constant:
            new=constant_segment(s["mode"],s["duration_s"],float(c[0]),grammar,config); err=0.
        else:
            new,err=fit_segment(s["mode"],s["duration_s"],grammar,lambda t,s=s:segment_value(s,old,t),config)
        result["segments"].append(new); errors.append(err)
    return result,max(errors,default=0.)

def mutate_protocol(parent,config,rng):
    p=copy.deepcopy(parent); family=p["grammar"]; segments=p["segments"]; g=grammar_config(config)
    choices=["finish_voltage"]
    if segments: choices += ["levels","duration"]
    can_insert=len(segments)<g["max_segments"] and (len(segments)+1)*g["min_duration_s"]<=prefix_budget(config)
    if g["operator_regime"]=="structural":
        if can_insert: choices.append("insert")
        if segments: choices += ["delete","reorder","mode"]
        if len(segments)>1: choices.append("merge")
        if segments and can_insert: choices.append("split")
    operation=str(rng.choice(choices)); i=int(rng.integers(len(segments))) if segments else 0
    meta=dict(operator=operation,approximation_rmse=0.,approximation_units=None)
    if operation=="finish_voltage":
        lo,hi=finish_bounds(config)
        p["finish_voltage_V"]=repair_finish_voltage(p["finish_voltage_V"]+rng.normal(0,g["parameter_mutation_fraction"]*(hi-lo)),config)
        validate_protocol(p,config)
        return p,dict(meta,duration_bounds_applied=False)
    elif operation=="insert" and can_insert:
        segments.insert(int(rng.integers(len(segments)+1)),random_segment(family,config,rng))
    elif operation=="delete" and segments: segments.pop(i)
    elif operation=="split" and len(segments)<g["max_segments"]:
        eligible=[j for j,s in enumerate(segments) if s["duration_s"]>=2*g["min_duration_s"]]
        if eligible:
            i=int(rng.choice(eligible)); s=segments[i]; d=s["duration_s"]
            fraction=float(rng.uniform(g["min_duration_s"]/d,1-g["min_duration_s"]/d))
            a,e1=fit_segment(s["mode"],d*fraction,family,lambda x:segment_value(s,family,np.asarray(x)*fraction),config)
            b,e2=fit_segment(s["mode"],d*(1-fraction),family,lambda x:segment_value(s,family,fraction+np.asarray(x)*(1-fraction)),config)
            segments[i:i+1]=[a,b]
            meta.update(approximation_rmse=max(e1,e2),approximation_units="A" if s["mode"]=="I" else "V")
        else: operation="levels"
    elif operation=="merge":
        eligible=[j for j in range(len(segments)-1) if segments[j]["mode"]==segments[j+1]["mode"]]
        if eligible:
            i=int(rng.choice(eligible)); a,b=segments[i:i+2]
            duration=a["duration_s"]+b["duration_s"]; split=a["duration_s"]/duration
            def merged(x):
                xx=np.asarray(x)
                return np.where(xx<split,segment_value(a,family,xx/split),segment_value(b,family,(xx-split)/(1-split)))
            s,err=fit_segment(a["mode"],duration,family,merged,config)
            segments[i:i+2]=[s]; meta.update(approximation_rmse=err,approximation_units="A" if a["mode"]=="I" else "V")
        else: operation="levels"
    elif operation=="reorder" and len(segments)>1:
        j=int(rng.integers(len(segments))); segments[i],segments[j]=segments[j],segments[i]
    elif operation=="mode":
        s=segments[i]; oldlo,oldhi=mode_bounds(s["mode"],config); s["mode"]="V" if s["mode"]=="I" else "I"
        newlo,newhi=mode_bounds(s["mode"],config); c=np.asarray(s["coeff"]); ratio=(newhi-newlo)/(oldhi-oldlo)
        if family=="fourier": c[:2]=newlo+(c[:2]-oldlo)*ratio; c[2:]*=ratio
        else: c=newlo+(c-oldlo)*ratio
        s["coeff"]=c.tolist()
    elif operation=="duration": segments[i]["duration_s"]*=float(np.exp(rng.normal(0,.3)))
    else: operation="levels"
    if operation=="levels":
        i=min(i,len(segments)-1); s=segments[i]; lo,hi=mode_bounds(s["mode"],config); c=np.asarray(s["coeff"],float)
        indices=rng.choice(len(c),size=int(rng.integers(1,len(c)+1)),replace=False)
        c[indices]+=rng.normal(0,g["parameter_mutation_fraction"]*(hi-lo),len(indices))
        # Coefficient proposal bounds; the evaluator clips voltage commands at Vmax.
        if family=="fourier":
            c[:2]=np.clip(c[:2],lo,hi); bound=g["fourier_amplitude_fraction"]*(hi-lo); c[2:]=np.clip(c[2:],-bound,bound)
        else: c=np.clip(c,lo,hi)
        s["coeff"]=c.tolist()
    meta["operator"]=operation
    p,changed=repair_durations(p,config); meta["duration_bounds_applied"]=changed
    validate_protocol(p,config)
    return p,meta

def crossover_protocol(a,b,config,rng):
    if a["grammar"]!=b["grammar"]: raise ValueError("Crossovers never change grammar")
    g=grammar_config(config); ia=int(rng.integers(len(a["segments"])+1)); ib=int(rng.integers(len(b["segments"])+1))
    segments=copy.deepcopy(a["segments"][:ia]+b["segments"][ib:])
    capacity=min(int(g["max_segments"]),int(prefix_budget(config)//g["min_duration_s"]))
    truncated=max(0,len(segments)-capacity); segments=segments[:capacity]
    # Select the finish gene independently from the exploratory sequence cuts.
    donor=int(rng.integers(2)); finish=(a,b)[donor]["finish_voltage_V"]
    p,changed=repair_durations(dict(grammar=a["grammar"],segments=segments,finish_voltage_V=float(finish)),config); validate_protocol(p,config)
    return p,dict(operator="crossover",cuts=[ia,ib],finish_voltage_parent_index=donor,truncated_segments=truncated,duration_bounds_applied=changed,approximation_rmse=0.)

def encode_protocol(protocol,config):
    """Padded typed coefficients preserve segments and independent boundaries."""
    g=grammar_config(config); capacity=max(2,int(g["lagrange_degree"])+1,2+2*int(g["fourier_harmonics"]))
    features=[]
    for s in protocol["segments"]:
        lo,hi=mode_bounds(s["mode"],config); width=hi-lo; c=np.asarray(s["coeff"],float).copy()
        if protocol["grammar"]=="fourier": c[:2]=(c[:2]-(lo+hi)/2)/width; c[2:]/=width
        else: c=(c-(lo+hi)/2)/width
        row=[1.,float(s["mode"]=="I"),float(s["mode"]=="V"),s["duration_s"]/g["max_horizon_s"]]
        row += [float(protocol["grammar"]==name) for name in GRAMMARS]
        row += c.tolist()+[0.]*(capacity-len(c)); features.append(row)
    width=8+capacity; features += [[0.]*width for _ in range(g["max_segments"]-len(features))]
    lo,hi=finish_bounds(config)
    extra=[(float(protocol["finish_voltage_V"])-(lo+hi)/2)/(hi-lo),
           sum(s["duration_s"] for s in protocol["segments"])/g["max_horizon_s"]]
    return np.concatenate([np.asarray(features,dtype=np.float32).reshape(-1),np.asarray(extra,dtype=np.float32)])
