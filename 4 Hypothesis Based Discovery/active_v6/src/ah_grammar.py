"""Typed fixed-horizon waveform algebra with exact causal restrictions.

Fourier genes contain an affine term, harmonics and a phase window. Restriction
is exact within every family; arbitrary merging is an explicitly logged fit.
No command is pointwise clipped. Negative current charges the PyBaMM cell.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from functools import lru_cache
import numpy as np

GRAMMARS = ("hold", "ramp", "lagrange", "fourier")
GRAMMAR_DEFAULTS = dict(max_segments=8, min_duration_s=60.0,
    max_duration_s=600.0, max_horizon_s=600.0,
    current_bounds_A=[-15.0,0.0], voltage_bounds_V=[3.4,4.2],
    lagrange_degree=3, fourier_harmonics=2, fourier_amplitude_fraction=.20,
    parameter_mutation_fraction=.10, operator_regime="structural",
    phase_partial_probability=.25, bounded_parameter_sampling=True)

def grammar_config(config):
    return {**GRAMMAR_DEFAULTS, **config.get("grammar", {})}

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


def coefficient_bounds(grammar, mode, config):
    """Coefficient domains; continuous command bounds are checked separately."""
    lo,hi=mode_bounds(mode,config)
    bounds=np.tile([lo,hi],(coefficient_count(grammar,config),1))
    if grammar=="fourier":
        amplitude=float(grammar_config(config)["fourier_amplitude_fraction"])*(hi-lo)
        bounds[2:]=[-amplitude,amplitude]
    return bounds


def phase(segment):
    """Fourier base-function interval; omitted phase means the legacy [0,1]."""
    values=segment.get("phase",[0.,1.])
    if len(values)!=2:
        raise ValueError("Fourier phase must contain two endpoints")
    a,b=map(float,values)
    if not np.isfinite([a,b]).all() or not 0.<=a<b<=1.:
        raise ValueError("Fourier phase must satisfy 0 <= a < b <= 1")
    return a,b


def duration(protocol):
    return float(math.fsum(float(s["duration_s"]) for s in protocol["segments"]))


def _proposal_horizon(config):
    g=grammar_config(config)
    return float(config.get("experiment",{}).get("probe_duration_s",g["max_horizon_s"]))

def segment_value(segment, grammar, tau):
    """Evaluate the actual representation, including any interior overshoot."""
    if grammar not in GRAMMARS:
        raise ValueError(f"Unknown grammar {grammar!r}")
    x=np.asarray(tau,float); c=np.asarray(segment["coeff"],float)
    constant=(c[0]==c[1] and np.all(c[2:]==0.)) if grammar=="fourier" else np.all(c==c[0])
    if constant:
        result=np.zeros_like(x)+c[0]
        return float(result) if result.ndim==0 else result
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
        a,b=phase(segment); x=a+(b-a)*x
        result=c[0]+(c[1]-c[0])*x
        for k in range(1,(len(c)-2)//2+1):
            result += c[2*k]*np.sin(2*np.pi*k*x)
            result += c[2*k+1]*(np.cos(2*np.pi*k*x)-1)
    else: raise ValueError(f"Unknown grammar {grammar!r}")
    return float(result) if result.ndim==0 else result

def constant_segment(mode,duration_s,value,grammar,config):
    n=coefficient_count(grammar,config)
    coeff=([float(value)]*2+[0.0]*(n-2)) if grammar=="fourier" else [float(value)]*n
    segment=dict(mode=mode,duration_s=float(duration_s),coeff=coeff)
    if grammar=="fourier": segment["phase"]=[0.,1.]
    return segment


def restrict_segment(segment, grammar, left, right, config=None):
    """Exact command on the original local interval [left,right], without repair."""
    left,right=float(left),float(right)
    if not np.isfinite([left,right]).all() or not 0.<=left<right<=1.:
        raise ValueError("Restriction must satisfy 0 <= left < right <= 1")
    result=copy.deepcopy(segment)
    result["duration_s"]=float(segment["duration_s"])*(right-left)
    if grammar=="hold":
        pass
    elif grammar=="ramp":
        result["coeff"]=[segment_value(segment,grammar,left),segment_value(segment,grammar,right)]
    elif grammar=="lagrange":
        nodes=chebyshev_nodes(len(segment["coeff"])-1)
        result["coeff"]=segment_value(segment,grammar,left+(right-left)*nodes).tolist()
    elif grammar=="fourier":
        a,b=phase(segment)
        result["phase"]=[a+(b-a)*left,a+(b-a)*right]
    else:
        raise ValueError(f"Unknown grammar {grammar!r}")
    return result


def truncate_protocol(protocol, elapsed_s, config):
    """Exact executed/readout prefix; short terminal pieces are never repaired."""
    stop=float(elapsed_s)
    if not np.isfinite(stop) or stop<0:
        raise ValueError("Prefix time must be finite and nonnegative")
    total=duration(protocol)
    tolerance=max(1e-9,32*np.finfo(float).eps*max(1.,abs(total)))
    if stop>total+tolerance:
        raise ValueError("Prefix cannot extend beyond the prescribed command")
    remaining=min(stop,total)
    result=dict(grammar=protocol["grammar"],segments=[])
    for segment in protocol["segments"]:
        if remaining<=0. or (result["segments"] and remaining<=tolerance):
            break
        width=float(segment["duration_s"])
        if remaining>=width:
            result["segments"].append(copy.deepcopy(segment))
            remaining-=width
        else:
            result["segments"].append(restrict_segment(segment,protocol["grammar"],0.,remaining/width,config))
            remaining=0.
    validate_protocol(result,config,executed=True)
    return result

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
    if grammar=="fourier": segment["phase"]=[0.,1.]
    error=float(np.sqrt(np.mean((segment_value(segment,grammar,x)-y)**2)))
    return segment,error


def merge_segments(left, right, grammar, config):
    """Merge adjacent like-mode pieces; only compatible Fourier pieces are exact."""
    if left["mode"]!=right["mode"]:
        raise ValueError("Cannot merge different control modes")
    total=float(left["duration_s"])+float(right["duration_s"])
    split=float(left["duration_s"])/total
    if grammar=="fourier" and np.array_equal(left["coeff"],right["coeff"]):
        a,b=phase(left); c,d=phase(right)
        if abs(b-c)<1e-12 and abs((b-a)/(d-a)-split)<1e-10:
            result=copy.deepcopy(left)
            result.update(duration_s=total,phase=[a,d])
            return result,0.
    def joined(x):
        values=np.asarray(x,float)
        return np.where(values<split,segment_value(left,grammar,values/split),
                        segment_value(right,grammar,(values-split)/(1.-split)))
    return fit_segment(left["mode"],total,grammar,joined,config)

def repair_durations(protocol,config):
    """Repair proposed offspring only; retiming changes the physical-time command.

    Never call this on a recorded execution or readout prefix. Any suffix beyond
    the segment capacity is dropped explicitly before duration bounds apply.
    """
    p=copy.deepcopy(protocol); g=grammar_config(config)
    lo,hi=float(g["min_duration_s"]),float(g["max_duration_s"])
    horizon=min(float(g["max_horizon_s"]),_proposal_horizon(config))
    hi=min(hi,horizon)
    capacity=min(int(g["max_segments"]),int((horizon+1e-9)//lo))
    original_count=len(p["segments"])
    if not original_count or capacity<1:
        raise ValueError("At least one proposed segment must fit the horizon")
    p["segments"]=p["segments"][:capacity]; n=len(p["segments"])
    original=np.array([s["duration_s"] for s in p["segments"]],float)
    if not np.isfinite(original).all() or (original<=0).any():
        raise ValueError("Proposed durations must be finite and positive")
    d=np.clip(original,lo,hi)
    if d.sum()>horizon:
        free=d-lo; d=lo+free*(horizon-n*lo)/max(free.sum(),1e-12)
    for s,v in zip(p["segments"],d): s["duration_s"]=float(v)
    return p,bool(original_count!=n or not np.allclose(original,d,rtol=0,atol=1e-9))

def validate_protocol(protocol,config,executed=False):
    g=grammar_config(config); family=protocol.get("grammar"); segments=protocol.get("segments",[])
    if family not in GRAMMARS: raise ValueError("Unknown grammar")
    if not (0 if executed else 1)<=len(segments)<=int(g["max_segments"]): raise ValueError("Invalid segment count")
    for s in segments:
        if s.get("mode") not in ("I","V"): raise ValueError("Invalid control mode")
        if len(s.get("coeff",[]))!=coefficient_count(family,config): raise ValueError("Wrong coefficient count")
        if not np.all(np.isfinite(s["coeff"])): raise ValueError("Nonfinite coefficients")
        d=s.get("duration_s",np.nan)
        minimum=0. if executed else float(g["min_duration_s"])-1e-8
        if not np.isfinite(d) or d<=0 or d<minimum or d>g["max_duration_s"]+1e-8:
            raise ValueError("Duration outside grammar domain")
        if family=="fourier": phase(s)
    if sum(s["duration_s"] for s in segments)>g["max_horizon_s"]+1e-6:
        raise ValueError("Protocol exceeds configured horizon")
    return True

def protocol_key(protocol):
    """Command identity at a declared 10-decimal serialization precision."""
    canonical=dict(grammar=protocol["grammar"],segments=[dict(mode=s["mode"],
        duration_s=round(float(s["duration_s"]),10),coeff=[round(float(v),10) for v in s["coeff"]],
        **({"phase":[round(v,14) for v in phase(s)]} if protocol["grammar"]=="fourier" else {}))
        for s in protocol["segments"]])
    return hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def random_segment(grammar,config,rng,mode=None):
    g=grammar_config(config)
    allowed=list(g.get("allowed_modes",["I","V"]))
    if not allowed or any(x not in ("I","V") for x in allowed):
        raise ValueError("allowed_modes must contain I and/or V")
    mode=mode or (str(rng.choice(allowed)) if len(allowed)==1 else ("I" if rng.random()<.65 else "V"))
    if mode not in allowed:
        raise ValueError("Requested control mode is not allowed")
    lo,hi=mode_bounds(mode,config); n=coefficient_count(grammar,config)
    if grammar=="fourier":
        amp=g["fourier_amplitude_fraction"]*(hi-lo)
        coeff=[*rng.uniform(lo,hi,2).tolist(),*rng.uniform(-amp,amp,n-2).tolist()]
    else: coeff=rng.uniform(lo,hi,n).tolist()
    maximum=min(float(g["max_duration_s"]),_proposal_horizon(config))
    minimum=float(g["min_duration_s"])
    if maximum<minimum: raise ValueError("No segment duration fits the experiment")
    width=float(rng.uniform(minimum,maximum)) if maximum>minimum else minimum
    segment=dict(mode=mode,duration_s=width,coeff=coeff)
    if grammar=="fourier":
        if rng.random()<float(g["phase_partial_probability"]):
            a=float(rng.uniform(0.,.9)); b=float(rng.uniform(a+1e-8,1.))
            segment["phase"]=[a,b]
        else: segment["phase"]=[0.,1.]
    # An explicit parameter-space proposal transform, not pointwise clipping.
    # It contracts the entire analytic function about the domain center, using
    # a continuous certificate, so high-order random proposals do not starve.
    if g.get("bounded_parameter_sampling",True):
        lower,upper=segment_bounds(segment,grammar)
        center=(lo+hi)/2; scale=1.
        if lower<lo: scale=min(scale,(center-lo)/(center-lower))
        if upper>hi: scale=min(scale,(hi-center)/(upper-center))
        if scale<1.:
            scale=max(0.,scale*(1.-1e-10))
            values=np.asarray(segment["coeff"],float)
            if grammar=="fourier":
                values[:2]=center+scale*(values[:2]-center); values[2:]*=scale
            else: values=center+scale*(values-center)
            segment["coeff"]=values.tolist()
        segment["parameter_sampling_scale"]=float(scale)
    return segment

def sample_protocol(grammar,config,rng):
    g=grammar_config(config); horizon=_proposal_horizon(config)
    capacity=min(int(g["max_segments"]),int((horizon+1e-9)//float(g["min_duration_s"])))
    if capacity<1: raise ValueError("No proposed segments fit the horizon")
    n=int(rng.integers(1,capacity+1))
    p=dict(grammar=grammar,segments=[random_segment(grammar,config,rng) for _ in range(n)])
    p=normalize_program(p,config); validate_protocol(p,config)
    return p

def make_initial_protocols(grammar,config,rng):
    """Matched hold-shaped anchors, exactly encoded in every grammar family."""
    g=grammar_config(config); count=int(config.get("search",{}).get("initial_size",16))
    horizon=_proposal_horizon(config); allowed=list(g.get("allowed_modes",["I","V"]))
    patterns=[[("I",1.,value)] for value in (-2.,-3.,-5.,-7.5,-4.,-6.,-10.,-12.)]
    patterns += [[("V",1.,value)] for value in (3.85,3.9,4.,4.05,4.1,4.18)]
    patterns += [[("I",fraction,current),("V",1.-fraction,voltage)]
                 for current,fraction,voltage in [(-6.,.5,4.1),(-15.,.1,4.18),(-3.,.3,3.9),(-10.,.25,4.05)]]
    output=[]; seen=set()
    for pattern in patterns:
        if any(mode not in allowed for mode,_,_ in pattern): continue
        segments=[constant_segment(mode,fraction*horizon,float(np.clip(value,*mode_bounds(mode,config))),grammar,config)
                  for mode,fraction,value in pattern]
        candidate=normalize_program(dict(grammar=grammar,segments=segments),config)
        key=physical_program_key(candidate)
        if key not in seen: output.append(candidate); seen.add(key)
        if len(output)==count: return output
    capacity=min(int(g["max_segments"]),int((horizon+1e-9)//float(g["min_duration_s"])))
    while len(output)<count:
        size=int(rng.integers(1,capacity+1)); segments=[]
        for _ in range(size):
            mode=str(rng.choice(allowed)); lo,hi=mode_bounds(mode,config)
            width=float(rng.uniform(g["min_duration_s"],horizon))
            segments.append(constant_segment(mode,width,float(rng.uniform(lo,hi)),grammar,config))
        candidate=normalize_program(dict(grammar=grammar,segments=segments),config)
        key=physical_program_key(candidate)
        if key not in seen: output.append(candidate); seen.add(key)
    return output


def convert_protocol(protocol,grammar,config):
    """Convert shared initial anchors; evolutionary operators never use this."""
    if protocol["grammar"]==grammar:
        return copy.deepcopy(protocol),0.
    old=protocol["grammar"]; result=copy.deepcopy(protocol); result.update(grammar=grammar,segments=[]); errors=[]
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

def _finish_offspring(protocol, config, metadata):
    """Apply proposal-only constraints and retain each time/capacity repair."""
    before=[float(s["duration_s"]) for s in protocol["segments"]]
    bounded,bounds_changed=repair_durations(protocol,config)
    after_bounds=[float(s["duration_s"]) for s in bounded["segments"]]
    result=normalize_program(bounded,config)
    after=[float(s["duration_s"]) for s in result["segments"]]
    horizon_changed=not np.allclose(after_bounds,after,rtol=0,atol=1e-9)
    repair=dict(proposed_durations_s=before,bounded_durations_s=after_bounds,
                final_durations_s=after,truncated_segments=len(before)-len(after),
                duration_bounds_applied=bool(bounds_changed),
                fixed_horizon_normalized=bool(horizon_changed))
    metadata=dict(metadata)
    metadata.update(duration_bounds_applied=bool(bounds_changed or horizon_changed),
                    fixed_horizon_normalized=bool(horizon_changed),
                    truncated_segments=repair["truncated_segments"],duration_repair=repair)
    metadata["operator_events"]=[{k:copy.deepcopy(v) for k,v in metadata.items() if k!="operator_events"}]
    validate_protocol(result,config)
    return result,metadata


def mutate_protocol(parent,config,rng,operator=None):
    """Eligible V3 operators; global-duration mutation is excluded by design."""
    p=copy.deepcopy(parent); family=p["grammar"]; segments=p["segments"]; g=grammar_config(config)
    if not segments:
        return sample_protocol(family,config,rng),dict(operator="random_immigrant",operator_events=[])
    count=len(segments); i=int(rng.integers(count))
    capacity=min(int(g["max_segments"]),int((_proposal_horizon(config)+1e-9)//float(g["min_duration_s"])))
    splits=[j for j,s in enumerate(segments) if float(s["duration_s"])>=2*float(g["min_duration_s"])]
    merges=[j for j in range(count-1) if segments[j]["mode"]==segments[j+1]["mode"]]
    choices=["levels","duration"]
    if g["operator_regime"]=="structural":
        allowed=g.get("allowed_modes",["I","V"])
        if len(set(allowed))>1: choices.append("mode")
        if count<capacity:
            choices.extend(["insert","extend"])
            if splits: choices.append("split")
        if count>1: choices.extend(["delete","reorder"])
        if merges: choices.append("merge")
    if family=="fourier": choices.append("phase")
    if operator is not None and operator not in choices:
        raise ValueError(f"Mutation {operator!r} is not eligible; choices={choices}")
    operation=operator or str(rng.choice(choices))
    metadata=dict(operator=operation,approximation_rmse=0.,approximation_units=None)
    segment=segments[i]
    if operation in ("insert","extend"):
        at=count if operation=="extend" else int(rng.integers(count+1))
        segments.insert(at,random_segment(family,config,rng)); metadata["segment_indices"]=[at]
    elif operation=="delete":
        segments.pop(i); metadata["segment_indices"]=[i]
    elif operation=="split":
        i=int(rng.choice(splits)); segment=segments[i]
        lower=float(g["min_duration_s"])/float(segment["duration_s"])
        fraction=float(rng.uniform(lower,1.-lower)) if lower<.5 else .5
        segments[i:i+1]=[restrict_segment(segment,family,0.,fraction,config),
                         restrict_segment(segment,family,fraction,1.,config)]
        metadata.update(segment_indices=[i],restriction_cuts=[0.,fraction,1.],exact_restriction=True)
    elif operation=="merge":
        i=int(rng.choice(merges)); merged,error=merge_segments(segments[i],segments[i+1],family,config)
        metadata.update(segment_indices=[i,i+1],approximation_rmse=float(error),
                        approximation_units="A" if merged["mode"]=="I" else "V")
        segments[i:i+2]=[merged]
    elif operation=="reorder":
        j=int(rng.choice([j for j in range(count) if j!=i]))
        segments[i],segments[j]=segments[j],segments[i]; metadata["segment_indices"]=[i,j]
    elif operation=="mode":
        old=coefficient_bounds(family,segment["mode"],config)
        segment["mode"]="V" if segment["mode"]=="I" else "I"
        new=coefficient_bounds(family,segment["mode"],config)
        segment["coeff"]=(new[:,0]+(np.asarray(segment["coeff"])-old[:,0])/(old[:,1]-old[:,0])*(new[:,1]-new[:,0])).tolist()
        metadata["segment_indices"]=[i]
    elif operation=="duration":
        segment["duration_s"]*=float(np.exp(rng.normal(0.,.4)))
        metadata["segment_indices"]=[i]
    elif operation=="phase":
        a,b=phase(segment); previous=[a,b]
        if rng.random()<.2:
            segment["phase"]=[0.,1.]
        else:
            left=float(np.clip(a+rng.normal(0.,.12),0.,1.-1e-8))
            span=float(np.clip((b-a)*np.exp(rng.normal(0.,.35)),1e-8,1.-left))
            segment["phase"]=[left,min(1.,left+span)]
        metadata.update(segment_indices=[i],phase_before=previous,phase_after=segment["phase"][:])
    else:
        bounds=coefficient_bounds(family,segment["mode"],config)
        values=np.asarray(segment["coeff"],float)
        indices=rng.choice(len(values),size=int(rng.integers(1,len(values)+1)),replace=False)
        values[indices]=np.clip(values[indices]+rng.normal(0.,float(g["parameter_mutation_fraction"])*(bounds[indices,1]-bounds[indices,0])),bounds[indices,0],bounds[indices,1])
        segment["coeff"]=values.tolist(); metadata.update(segment_indices=[i],coefficient_indices=indices.astype(int).tolist())
    return _finish_offspring(p,config,metadata)


def crossover_protocol(a,b,config,rng,operator=None):
    """Block, exact within-segment, or matching-mode coefficient recombination."""
    if a["grammar"]!=b["grammar"]:
        raise ValueError("Crossovers never change grammar")
    family=a["grammar"]; left=a["segments"]; right=b["segments"]
    if not left or not right:
        return sample_protocol(family,config,rng),dict(operator="random_immigrant",operator_events=[])
    matching=[(i,j) for i,s in enumerate(left) for j,t in enumerate(right) if s["mode"]==t["mode"]]
    choices=["block","within"]+(["coefficients"] if matching else [])
    if operator is not None and operator not in choices:
        raise ValueError(f"Crossover {operator!r} is not eligible; choices={choices}")
    operation=operator or str(rng.choice(choices))
    metadata=dict(operator="crossover_"+operation,approximation_rmse=0.,approximation_units=None)
    if operation=="block":
        i=int(rng.integers(1,len(left)+1)); j=int(rng.integers(len(right)))
        segments=copy.deepcopy(left[:i]+right[j:]); metadata["cuts"]=[i,j]
    elif operation=="within":
        i=int(rng.integers(len(left))); j=int(rng.integers(len(right)))
        q,r=map(float,rng.uniform(.2,.8,2))
        segments=copy.deepcopy(left[:i])+[restrict_segment(left[i],family,0.,q,config),
                   restrict_segment(right[j],family,r,1.,config)]+copy.deepcopy(right[j+1:])
        metadata.update(cuts=[i,q,j,r],exact_restriction_before_repair=True)
    else:
        i,j=matching[int(rng.integers(len(matching)))]; segments=copy.deepcopy(left)
        values=np.asarray(left[i]["coeff"],float).copy(); donor=np.asarray(right[j]["coeff"],float)
        if values.shape!=donor.shape:
            raise ValueError("Coefficient orders are fixed within a campaign")
        mask=rng.random(len(values))<.5
        if not mask.any(): mask[int(rng.integers(len(values)))]=True
        values[mask]=donor[mask]; segments[i]["coeff"]=values.tolist()
        metadata.update(cuts=[i,j],coefficient_indices=np.flatnonzero(mask).astype(int).tolist())
    child=copy.deepcopy(a); child["segments"]=segments
    return _finish_offspring(child,config,metadata)

def encode_protocol(protocol,config):
    """Decode the whole command with the same phase-aware typed action encoder."""
    from ah_actions import encode_action
    full=copy.deepcopy(protocol); full["observation_time_s"]=duration(protocol)
    return encode_action(full,config)


FEATURE_NAMES = ("peak", "linear", "threshold", "time")


def normalize_program(protocol, config):
    """Project only durations onto the declared common diagnostic horizon.

    Levels, modes, coefficients, order and segment count are unchanged. This is
    an explicit experimental-design duration constraint, not waveform clipping.
    """
    p=copy.deepcopy(protocol); g=grammar_config(config)
    horizon=float(config.get("experiment",{}).get("probe_duration_s",g["max_horizon_s"]))
    segments=p.get("segments",[]); n=len(segments)
    if not 1<=n<=int(g["max_segments"]):
        raise ValueError("Invalid segment count")
    lo=float(g["min_duration_s"]); hi=min(float(g["max_duration_s"]),horizon)
    if n*lo>horizon+1e-9 or n*hi<horizon-1e-9:
        raise ValueError("Segment duration bounds cannot fit the diagnostic horizon")
    original=np.asarray([s["duration_s"] for s in segments],float)
    if not np.isfinite(original).all() or (original<=0).any():
        raise ValueError("Durations must be finite and positive")
    if np.isclose(original.sum(),horizon,atol=1e-9,rtol=0) and np.all((original>=lo)&(original<=hi)):
        return p
    weights=np.maximum(original-lo,0.)
    if weights.sum()==0: weights=np.ones(n)
    d=np.full(n,lo); remaining=horizon-n*lo; active=np.ones(n,dtype=bool)
    for _ in range(n+1):
        if remaining<=1e-10: break
        w=weights[active]
        if w.sum()==0: w=np.ones_like(w)
        shares=remaining*w/w.sum(); capacity=hi-d[active]
        take=np.minimum(shares,capacity)
        d[active]+=take; remaining-=float(take.sum())
        active=d<hi-1e-10
        if not active.any() and remaining>1e-8:
            raise ValueError("Unable to normalize durations")
    if abs(float(d.sum())-horizon)>1e-7:
        raise ValueError("Duration projection did not converge")
    d[-1]+=horizon-float(d.sum())
    for s,di in zip(segments,d): s["duration_s"]=float(di)
    validate_protocol(p,config)
    return p


def _segment_signature(segment):
    """Exact immutable values: no tolerance or rounding enters a cache key."""
    return (segment["mode"], float(segment["duration_s"]),
            tuple(float(value) for value in segment["coeff"]),
            None if "phase" not in segment else tuple(float(value) for value in segment["phase"]))


def _segment_from_signature(signature):
    mode, duration_s, coeff, window = signature
    segment = dict(mode=mode, duration_s=duration_s, coeff=list(coeff))
    if window is not None:
        segment["phase"] = list(window)
    return segment


def waveform_signature(protocol):
    """Immutable representation values, distinct from physical equivalence."""
    return protocol["grammar"], tuple(_segment_signature(s) for s in protocol["segments"])


def _program_from_signature(signature):
    family, segments = signature
    return dict(grammar=family, segments=[_segment_from_signature(s) for s in segments])


@lru_cache(maxsize=32)
def _lagrange_basis(count):
    """Construct each interpolation basis once, retaining the original arithmetic."""
    from numpy.polynomial import Polynomial
    nodes = chebyshev_nodes(count-1)
    result = []
    for j in range(count):
        basis = Polynomial([1.])
        for k in range(count):
            if k != j:
                basis *= Polynomial([-nodes[k], 1.])/(nodes[j]-nodes[k])
        result.append(tuple(basis.coef))
    return tuple(result)


@lru_cache(maxsize=8192)
def _polynomial_coefficients(grammar, coefficients):
    from numpy.polynomial import Polynomial
    c=np.asarray(coefficients,float)
    if grammar=="hold": return (float(c[0]),)
    if grammar=="ramp": return (float(c[0]),float(c[1]-c[0]))
    if grammar=="lagrange":
        p=Polynomial([0.])
        for value,basis in zip(c,_lagrange_basis(len(c))):
            p+=float(value)*Polynomial(basis)
        return tuple(p.coef)
    return None


def _segment_polynomial(segment, grammar):
    """Return a fresh Polynomial backed by cached immutable coefficients."""
    from numpy.polynomial import Polynomial
    coefficients=_polynomial_coefficients(grammar,tuple(float(x) for x in segment["coeff"]))
    return None if coefficients is None else Polynomial(coefficients)


def segment_integral(segment, grammar, left=0., right=1.):
    """Analytic integral over normalized local time, including partial phases.

    The sinc form avoids subtracting nearly equal trigonometric values for a
    very short phase interval. Physical-time integrals multiply by duration.
    """
    left,right=float(left),float(right)
    if not np.isfinite([left,right]).all() or not 0.<=left<=right<=1.:
        raise ValueError("Integral interval must lie within normalized segment time")
    width=right-left
    if width==0.: return 0.
    polynomial=_segment_polynomial(segment,grammar)
    if polynomial is not None:
        local=polynomial(np.polynomial.Polynomial([left,width]))
        return float(width*math.fsum(float(value)/(index+1) for index,value in enumerate(local.coef)))
    if grammar!="fourier": raise ValueError(f"Unknown grammar {grammar!r}")
    a,b=phase(segment); span=b-a; midpoint=a+span*(left+right)/2
    coefficients=np.asarray(segment["coeff"],float)
    value=coefficients[0]+(coefficients[1]-coefficients[0])*midpoint
    for k in range(1,(len(coefficients)-2)//2+1):
        angle=2*np.pi*k*midpoint
        value+=np.sinc(k*span*width)*(coefficients[2*k]*np.sin(angle)+coefficients[2*k+1]*np.cos(angle))-coefficients[2*k+1]
    return float(width*value)


@lru_cache(maxsize=8192)
def _critical_points(signature, grammar):
    segment=_segment_from_signature(signature)
    p=_segment_polynomial(segment,grammar)
    if p is not None:
        roots=p.deriv().roots()
        return tuple(sorted(float(z.real) for z in roots if abs(z.imag)<1e-8 and 0<z.real<1))
    if grammar!="fourier": raise ValueError(f"Unknown grammar {grammar!r}")
    left,right=phase(segment); span=right-left
    c=np.asarray(segment["coeff"],float); h=(len(c)-2)//2
    # dI/du is a finite Laurent polynomial in z=exp(2*pi*i*u).
    # Local tau has u=left+span*tau; span>0 preserves its derivative roots.
    coefficients=np.zeros(2*h+1,dtype=complex); coefficients[h]=c[1]-c[0]
    for k in range(1,h+1):
        omega=2*np.pi*k; b,a=c[2*k],c[2*k+1]
        coefficients[h+k]=omega*(b+1j*a)/2
        coefficients[h-k]=omega*(b-1j*a)/2
    nz=np.flatnonzero(np.abs(coefficients)>1e-14)
    if not len(nz): return ()
    roots=np.polynomial.polynomial.polyroots(coefficients[nz[0]:nz[-1]+1])
    points=[]
    for z in roots:
        if abs(abs(z)-1)<1e-4:
            base=float((np.angle(z)/(2*np.pi))%1)
            for u in (base-1.,base,base+1.):
                tau=(u-left)/span
                if 1e-12<tau<1-1e-12:
                    points.append(float(tau))
    return tuple(sorted(set(round(value,14) for value in points)))


def segment_critical_points(segment, grammar):
    """Interior stationary points, cached by exact coefficients and phase."""
    return list(_critical_points(_segment_signature(segment),grammar))


def segment_bounds(segment, grammar, conservative_fourier=True):
    """Continuous command bounds, not sampled-grid bounds.

    Polynomial bounds use all derivative roots. The Fourier admissibility bound
    is conservative: it can reject a valid waveform but cannot accept interior
    overshoot merely because a grid missed it.
    """
    return _segment_bounds(_segment_signature(segment),grammar,bool(conservative_fourier))


@lru_cache(maxsize=8192)
def _segment_bounds(signature, grammar, conservative_fourier):
    segment=_segment_from_signature(signature)
    if grammar=="fourier" and conservative_fourier:
        c=np.asarray(segment["coeff"],float)
        left,right=phase(segment)
        affine=c[0]+(c[1]-c[0])*np.array([left,right])
        low=float(affine.min()-np.sum(c[3::2])); high=float(affine.max()-np.sum(c[3::2]))
        for k in range(1,(len(c)-2)//2+1):
            sine,cosine=float(c[2*k]),float(c[2*k+1]); omega=2*np.pi*k
            angle=float(np.arctan2(sine,cosine))
            first=int(np.ceil((omega*left-angle)/np.pi))
            last=int(np.floor((omega*right-angle)/np.pi))
            points=[left,right]+[(angle+j*np.pi)/omega for j in range(first,last+1)]
            values=sine*np.sin(omega*np.asarray(points))+cosine*np.cos(omega*np.asarray(points))
            low+=float(values.min()); high+=float(values.max())
        return low,high
    pts=np.array([0.,*segment_critical_points(segment,grammar),1.])
    values=segment_value(segment,grammar,pts)
    return float(np.min(values)),float(np.max(values))


def admissible_program(protocol, config):
    """Whether the unchanged command stays in the declared continuous domain."""
    try:
        validate_protocol(protocol,config)
        g=grammar_config(config); allowed=g.get("allowed_modes",["I","V"])
        horizon=float(config.get("experiment",{}).get("probe_duration_s",g["max_horizon_s"]))
        if not np.isclose(sum(s["duration_s"] for s in protocol["segments"]),horizon,atol=1e-6,rtol=0):
            return False
        for s in protocol["segments"]:
            if s["mode"] not in allowed: return False
            lo,hi=mode_bounds(s["mode"],config)
            actual_lo,actual_hi=segment_bounds(s,protocol["grammar"])
            if actual_lo<lo-1e-9 or actual_hi>hi+1e-9: return False
        return True
    except (ValueError,KeyError,TypeError,FloatingPointError):
        return False


def physical_program_key(protocol, until_s=None):
    """Analytic command identity, phase-aware and independent of segmentation.

    Canonical functions use each retained piece's own normalized time. This
    avoids ill-conditioned global high-degree coefficients for short readout
    fragments. Adjacent pieces are merged only after comparing their analytic
    polynomial/harmonic functions on every actual piece interval. No sampled
    grid, response, or four-feature matching defines physical identity.

    Function coefficients/frequencies use 8 decimal places; durations use 9.
    These are declared numerical identity tolerances, not bitwise identities.
    """
    return _physical_program_key(waveform_signature(protocol), None if until_s is None else float(until_s))


@lru_cache(maxsize=8192)
def _physical_program_key(signature, until_s):
    from numpy.polynomial import Polynomial
    protocol=_program_from_signature(signature)
    family=protocol["grammar"]
    if family not in GRAMMARS: raise ValueError("Unknown waveform grammar")
    lengths=[float(segment["duration_s"]) for segment in protocol["segments"]]
    if not lengths or any(not np.isfinite(value) or value<=0 for value in lengths):
        raise ValueError("Command identity requires finite positive durations")
    total=math.fsum(lengths); stop=total if until_s is None else float(until_s)
    tolerance=max(1e-9,32*np.finfo(float).eps*max(1.,abs(total)))
    if not np.isfinite(stop) or stop<=0 or stop>total+tolerance:
        raise ValueError("Identity prefix must lie within the physical command")
    stop=min(stop,total)

    def rounded(value,digits=8):
        value=round(float(value),digits)
        return 0. if value==0. else value

    def representation(piece,origin,width):
        segment=piece["segment"]; coefficients=np.asarray(segment["coeff"],float)
        if not np.isfinite(coefficients).all(): raise ValueError("Nonfinite command coefficients")
        near=np.round(coefficients,12)
        constant=(near[0]==near[1] and np.all(near[2:]==0.)) if family=="fourier" else np.all(near==near[0])
        offset=(origin-piece["start"])/float(segment["duration_s"])
        slope=width/float(segment["duration_s"])
        harmonics=[]
        if constant:
            polynomial=Polynomial([float(coefficients[0])])
        elif family!="fourier":
            polynomial=_segment_polynomial(segment,family)(Polynomial([offset,slope]))
        else:
            left,right=phase(segment); span=right-left
            offset=left+span*offset; slope*=span
            polynomial=Polynomial([coefficients[0]+(coefficients[1]-coefficients[0])*offset-float(np.sum(coefficients[3::2])),
                                   (coefficients[1]-coefficients[0])*slope])
            for k in range(1,(len(coefficients)-2)//2+1):
                sine,cosine=float(coefficients[2*k]),float(coefficients[2*k+1])
                if near[2*k]==0. and near[2*k+1]==0.: continue
                angle=2*np.pi*k*offset
                a=sine*np.cos(angle)-cosine*np.sin(angle)
                b=sine*np.sin(angle)+cosine*np.cos(angle)
                if abs(a)>1e-12 or abs(b)>1e-12:
                    harmonics.append((k*slope,a,b))
        return np.asarray(polynomial.coef,float),harmonics

    def equivalent(pieces,reference):
        for piece in pieces:
            a,ha=representation(piece,piece["start"],piece["used"])
            b,hb=representation(reference,piece["start"],piece["used"])
            size=max(len(a),len(b));a=np.pad(a,(0,size-len(a)));b=np.pad(b,(0,size-len(b)))
            if not np.allclose(a,b,rtol=0.,atol=1e-8) or len(ha)!=len(hb): return False
            if ha and not np.allclose(ha,hb,rtol=0.,atol=1e-8): return False
        return True

    rows=[]; elapsed=[]
    for segment,width in zip(protocol["segments"],lengths):
        start=math.fsum(elapsed);elapsed.append(width)
        if start>=stop or (rows and stop-start<=tolerance): break
        if family=="fourier": phase(segment)
        piece=dict(segment=segment,start=start,used=min(width,stop-start))
        if rows and rows[-1]["mode"]==segment["mode"]:
            candidates=rows[-1]["pieces"]+[piece]
            reference=max(candidates,key=lambda value:float(value["segment"]["duration_s"]))
            if equivalent(candidates,reference):
                rows[-1]["pieces"]=candidates;rows[-1]["reference"]=reference
                continue
        rows.append(dict(mode=segment["mode"],pieces=[piece],reference=piece))
    canonical=[]
    for row in rows:
        width=math.fsum(piece["used"] for piece in row["pieces"])
        coefficients,harmonics=representation(row["reference"],row["pieces"][0]["start"],width)
        coefficients=[rounded(value) for value in coefficients]
        while len(coefficients)>1 and coefficients[-1]==0.:coefficients.pop()
        harmonic_rows=[]
        for cycles,sine,cosine in harmonics:
            sine,cosine=rounded(sine),rounded(cosine)
            if sine!=0. or cosine!=0.:harmonic_rows.append([rounded(cycles),sine,cosine])
        canonical.append([row["mode"],rounded(width,9),coefficients,harmonic_rows])
    payload=dict(identity_schema="analytic_piecewise_local_v3_phase",function_decimals=8,
                 duration_decimals=9,segments=canonical)
    return hashlib.sha256(json.dumps(payload,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def command_segment_features(segment, grammar, config, start_s=0., executed_duration_s=None):
    """Known current-command functionals over a whole or partial segment.

    Polynomial integrals are analytic. Fourier integrals use high-accuracy
    quadrature split at extrema and threshold/zero crossings. This computes the
    prescribed current function, not a surrogate prediction of unknown voltage
    response. Global episode time is used throughout.
    """
    from scipy.integrate import quad
    from scipy.optimize import brentq
    if segment["mode"]!="I": raise ValueError("A voltage command does not prescribe current")
    e=config.get("experiment",{}); iref=float(e.get("current_ref_A",5.)); tref=float(e.get("time_ref_s",600.)); k=float(e.get("threshold",1.))
    if iref<=0 or tref<=0 or k<0: raise ValueError("Invalid stress references or threshold")
    duration=float(segment["duration_s"])
    observed=duration if executed_duration_s is None else min(duration,max(0.,float(executed_duration_s)))
    end=observed/duration
    if end==0: return np.zeros(4)
    critical=[p for p in segment_critical_points(segment,grammar) if 0<p<end]
    base=[0.,*critical,end]
    raw=lambda x:-float(segment_value(segment,grammar,x))/iref
    cuts=list(base)
    for level in (0.,k):
        for a,b in zip(base[:-1],base[1:]):
            fa,fb=raw(a)-level,raw(b)-level
            if fa*fb<0:
                cuts.append(float(brentq(lambda x:raw(x)-level,a,b,xtol=1e-14)))
    cuts=sorted(set(cuts)); poly=_segment_polynomial(segment,grammar)
    if poly is not None: poly=-poly/iref
    total=threshold=moment=0.
    for a,b in zip(cuts[:-1],cuts[1:]):
        middle=raw((a+b)/2)
        if middle>0:
            if poly is not None:
                total+=float(poly.integ()(b)-poly.integ()(a))
                weighted=poly*np.polynomial.Polynomial([float(start_s),duration])
                moment+=float(weighted.integ()(b)-weighted.integ()(a))
            else:
                total+=quad(raw,a,b,epsabs=1e-11,epsrel=1e-11)[0]
                moment+=quad(lambda x:(start_s+duration*x)*raw(x),a,b,epsabs=1e-9,epsrel=1e-11)[0]
        if middle>k:
            if poly is not None:
                threshold+=float(poly.integ()(b)-poly.integ()(a)-k*(b-a))
            else:
                threshold+=quad(lambda x:raw(x)-k,a,b,epsabs=1e-11,epsrel=1e-11)[0]
    peak=max(0.,max(raw(x) for x in base))
    return np.maximum(np.array([peak,duration*total/tref,duration*threshold/tref,duration*moment/(tref*tref)]),0.)


def exact_command_features(protocol,config):
    """Known-current features if every segment is I-controlled, else None.

    Completion is assumed here only for prospective scoring; actual truncated
    trajectories must be integrated over their executed interval by the evaluator.
    """
    if any(s["mode"]!="I" for s in protocol["segments"]): return None
    combined=np.zeros(4); start=0.
    for segment in protocol["segments"]:
        f=command_segment_features(segment,protocol["grammar"],config,start)
        combined[0]=max(combined[0],f[0]); combined[1:]+=f[1:]
        start+=float(segment["duration_s"])
    return combined
