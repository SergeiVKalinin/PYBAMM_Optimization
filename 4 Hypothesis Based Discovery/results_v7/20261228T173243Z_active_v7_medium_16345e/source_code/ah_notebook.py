# V7 implementation: grammar-01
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


# V7 implementation: grammar-02
from __future__ import annotations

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


# V7 implementation: grammar-03
from __future__ import annotations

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

    full=copy.deepcopy(protocol); full["observation_time_s"]=duration(protocol)
    return encode_action(full,config)


COMMAND_FEATURE_NAMES = ("peak", "linear", "threshold", "time")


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


# V7 implementation: grammar-04
from __future__ import annotations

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


# V7 implementation: grammar-05
from __future__ import annotations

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


# V7 implementation: actions-01
"""Planned readout actions, separate from deterministic physical waveform identity.

A waveform is evaluated at most once per campaign. Different readout times on
the same simulated trajectory never become independent evidence rows.
"""
from __future__ import annotations
import copy
import hashlib
import json
from functools import lru_cache
import numpy as np





def observation_time(program, config):
    horizon = float(config["experiment"]["probe_duration_s"])
    value = float(program.get("observation_time_s", horizon))
    total=duration(program)
    tolerance=max(1e-9,32*np.finfo(float).eps*max(1.,abs(horizon),abs(total)))
    if (not np.isfinite(value) or value <= 0 or value > horizon + tolerance
            or not np.isfinite(total) or total<=0 or value>total+tolerance):
        raise ValueError("Observation time must be positive and within the scheduled probe")
    return value


def with_readout(program, config, rng=None, value=None):
    result = copy.deepcopy(program)
    if value is None:
        value = result.get("observation_time_s")
    if value is None:
        choices = config["experiment"]["readout_times_s"]
        value = float(rng.choice(choices)) if rng is not None else float(choices[-1])
    result["observation_time_s"] = float(value)
    observation_time(result, config)
    return result


def action_key(program, config):
    payload = {"waveform": physical_program_key(program),
               "observation_time_s": round(observation_time(program, config), 9)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def observation_key(program, config):
    """Analytic identity of the causal command prefix, independent of its suffix."""
    return physical_program_key(program, until_s=observation_time(program, config))


def action_encoding_spec(config):
    """Fixed dimensions shared by all waveform families within one profile."""
    samples=int(config.get("search",{}).get("encoder_segment_samples",32))
    capacity=int(grammar_config(config)["max_segments"])
    if samples<2 or capacity<1:
        raise ValueError("Require at least two causal samples and one padded segment")
    return dict(segment_samples=samples,max_segments=capacity,
                segment_width=4+samples,input_dimension=capacity*(4+samples)+1,
                fields="presence,I-mode,V-mode,duration/probe_duration,normalized command samples",
                suffix_feature="prescheduled readout/probe_duration",
                scope="exact retained causal segments only; zero padding; no family one-hot")


def encode_action(program, config):
    """Sample each exact retained segment; an unobserved suffix never enters.

    Prefix restriction is not proposal repair: a short final prefix piece keeps
    its actual duration and Fourier phase. Continuous bounds/physical identity
    are separate analytic checks. Equal hold-shaped anchors have bitwise equal
    encodings across grammar families and coefficient orders.
    """
    stop=observation_time(program,config)
    settings=json.dumps({"grammar":grammar_config(config),
        "experiment":{"probe_duration_s":float(config["experiment"]["probe_duration_s"])},
        "search":{"encoder_segment_samples":int(config.get("search",{}).get("encoder_segment_samples",32))}},
        sort_keys=True,separators=(",",":"),allow_nan=False)
    # Callers receive independent writable arrays; they cannot poison the cache.
    return _encode_action_cached(waveform_signature(program),stop,settings).copy()


@lru_cache(maxsize=4096)
def _encode_action_cached(signature, stop, settings):
    program=_program_from_signature(signature)
    config=json.loads(settings)
    horizon=float(config["experiment"]["probe_duration_s"])
    specification=action_encoding_spec(config)
    samples=specification["segment_samples"]; capacity=specification["max_segments"]
    prefix=truncate_protocol(program,stop,config)
    rows=np.zeros((capacity,4+samples),float)
    tau=np.linspace(0.,1.,samples)
    for index,segment in enumerate(prefix["segments"]):
        lo,hi=mode_bounds(segment["mode"],config)
        if not np.isfinite([lo,hi]).all() or hi<=lo:
            raise ValueError("Control domains must have finite positive width")
        values=segment_value(segment,program["grammar"],tau)
        rows[index,:4]=[1.,float(segment["mode"]=="I"),float(segment["mode"]=="V"),
                       float(segment["duration_s"])/horizon]
        rows[index,4:]=(values-(lo+hi)/2)/(hi-lo)
    encoded=np.r_[rows.ravel(),stop/horizon]
    encoded.setflags(write=False)
    return encoded


# V7 implementation: features-01
"""Causal electrical features for prospective gross-deposition discrimination.

Only realized time, voltage and current enter these predictors. The internal
plating variables, when supplied, are response labels only. C042 and C008 are
the frozen manuscript rates. Charge-gated exposure and the positive memory
dose are structural candidates; neither silently promotes the manuscript's
calibrated endpoint regression to a dynamical law.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid, quad
from scipy.optimize import brentq

HYPOTHESIS_FEATURE_NAMES = ("c042", "c008", "charge_gated", "memory")
FEATURE_UNITS = ("mAh", "mAh", "normalized-current-squared hours", "normalized-voltage-squared hours")
LEGACY_FEATURE_NAMES = ("peak", "linear", "threshold", "time_weighted")
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(12)


# Preserve the command-duration function while segment durations are local values.
protocol_duration = duration


def known_current_gate(program, config):
    """Return the sole known feature for an admissible all-charging-current action.

    This is feature index 2 only; voltage-dependent C042, C008 and memory
    features remain unknown under current control. The result is conditional on
    faithful physical command tracking, not a forecast of probe completion.
    Mixed control, positive-current commands, invalid programs and unavailable
    readouts return None so the response surrogate remains responsible for them.

    Supplied charge uses the analytic polynomial/Fourier phase-aware primitive.
    Squared current is integrated by adaptive QUADPACK quadrature split at
    command extrema (epsabs=1e-10, epsrel=1e-9, limit=100). For monotone charge,
    a gate crossing is root-located with Brent's method (xtol=rtol=1e-12 in
    normalized segment time). This is independent of the sampled encoder grid.
    """



    if not admissible_program(program, config):
        return None
    family = program["grammar"]
    segments = program["segments"]
    for segment in segments:
        if segment["mode"] != "I" or segment_bounds(segment, family)[1] > 1e-12:
            return None
    e = config.get("experiment", {})
    current_ref = float(e.get("current_ref_A", 5.))
    gate = float(e.get("charge_gate_Ah", 1.5))
    if current_ref <= 0 or gate < 0:
        raise ValueError("Current scale must be positive and charge gate nonnegative")
    horizon = protocol_duration(program)
    stop = float(program.get("observation_time_s", horizon))
    tolerance=max(1e-9,32*np.finfo(float).eps*max(1.,abs(horizon)))
    if not np.isfinite(stop) or not 0 < stop <= horizon+tolerance:
        return None
    stop=min(stop,horizon)
    charge = dose = elapsed = 0.
    options = {"epsabs": 1e-10, "epsrel": 1e-9, "limit": 100}
    for segment in segments:
        duration = float(segment["duration_s"])
        width = min(duration, stop - elapsed)
        if width <= 0:
            break
        end = width / duration

        def charging_current(u):
            return max(0., -float(segment_value(segment, family, u)))

        def supplied_charge(u):
            return max(0.,-duration*segment_integral(segment,family,0.,u)/3600.)

        increment = supplied_charge(end)
        if charge + increment > gate:
            if charge >= gate:
                begin = 0.
            else:
                begin = brentq(lambda u: charge + supplied_charge(u) - gate,
                               0., end, xtol=1e-12, rtol=1e-12)
            cuts=[begin,*[point for point in segment_critical_points(segment,family) if begin<point<end],end]
            for left,right in zip(cuts[:-1],cuts[1:]):
                dose += duration * quad(lambda u: (charging_current(u) / current_ref) ** 2,
                                        left, right, **options)[0] / 3600.
        charge += increment
        elapsed += width
        if elapsed >= stop - 1e-10:
            break
    return float(max(0., dose))


def prefix_trace(trace, observation_time_s):
    """Return a causal prefix, inserting the declared readout by interpolation.

    Time is measured from the first trace sample. Duplicate times at physical
    command jumps are retained and contribute zero quadrature area. No sample
    after the immediate interpolation bracket enters any feature.
    """
    t = np.asarray(trace["t_s"], dtype=float)
    if t.ndim != 1 or len(t) == 0 or not np.isfinite(t).all():
        raise ValueError("A nonempty, finite one-dimensional time trace is required")
    if np.any(np.diff(t) < -1e-9):
        raise ValueError("Trace times must be nondecreasing")
    stop = float(observation_time_s)
    if not np.isfinite(stop) or stop < 0 or stop > t[-1] - t[0] + 1e-6:
        raise ValueError("Readout must lie within the recorded physical trajectory")
    end = min(float(t[0] + stop), float(t[-1]))
    n = int(np.searchsorted(t, end, side="right"))
    append = n > 0 and n < len(t) and end > t[n - 1] + 1e-10
    out = {}
    for key, values in trace.items():
        arr = np.asarray(values)
        if arr.ndim != 1 or len(arr) != len(t):
            continue
        out[key] = arr[:n].copy()
        if append:
            fraction = (end - t[n - 1]) / (t[n] - t[n - 1])
            value = arr[n - 1] + fraction * (arr[n] - arr[n - 1])
            out[key] = np.append(out[key], value)
    if append:
        out["t_s"][-1] = end
    out["t_s"] = np.asarray(out["t_s"], float) - t[0]
    return out


def manuscript_rates(voltage_V, current_A):
    """Frozen manuscript C042 and C008 depositing rates, in amperes.

    Numeric voltage/current units are V/A as in the dimensional fit. Both
    expressions are invariant to current-sign reversal; this is a prediction
    to test, not an assumed property of the battery model.
    """
    v, current = np.broadcast_arrays(np.asarray(voltage_V, float), np.asarray(current_A, float))
    if not np.isfinite(v).all() or not np.isfinite(current).all() or np.any(v <= 0):
        raise ValueError("Manuscript rates require finite current and strictly positive voltage")
    c042 = np.abs(current) * np.maximum(4.497970 - 17.922326 / v, 0.) * np.abs(4.2559376 - 17.958200 / v)
    j = -current
    c008 = (0.0602197 * j * (v - 6.0706974) * (2 * v - 6.6716771) * (v - 4.0286224)) ** 2
    return c042, c008


def charge_gated_dose(time_s, current_A, current_ref_A=5., charge_gate_Ah=1.5):
    """Integrate J^2 1[Q>gate] dh under piecewise-linear observed current.

    Net charge Q includes reverse current. All current zeroes and charge-gate
    crossings are inserted before integrating the square; coarse sample spacing
    therefore does not smear a threshold transition by a whole sample interval.
    """
    t, current = np.asarray(time_s, float), np.asarray(current_A, float)
    if current_ref_A <= 0:
        raise ValueError("Current reference must be positive")
    q = cumulative_trapezoid(-current, t, initial=0.) / 3600.
    dose = 0.
    for a, b, ia, ib, qa in zip(t[:-1], t[1:], current[:-1], current[1:], q[:-1]):
        dt = float(b - a)
        if dt <= 0:
            continue
        di = ib - ia
        cuts = [0., 1.]
        if abs(di) > 1e-14:
            zero = -ia / di
            if 0 < zero < 1:
                cuts.append(float(zero))
        coefficients = [-0.5 * di * dt / 3600., -ia * dt / 3600., qa - charge_gate_Ah]
        if abs(coefficients[0]) > 1e-14:
            roots = np.roots(coefficients)
        elif abs(coefficients[1]) > 1e-14:
            roots = [-coefficients[2] / coefficients[1]]
        else:
            roots = []
        for root in roots:
            if abs(np.imag(root)) < 1e-9 and 0 < float(np.real(root)) < 1:
                cuts.append(float(np.real(root)))
        cuts = sorted(set(cuts))
        for left, right in zip(cuts[:-1], cuts[1:]):
            mid = (left + right) / 2
            qm = qa - dt * (ia * mid + 0.5 * di * mid * mid) / 3600.
            im = ia + di * mid
            if qm <= charge_gate_Ah or im >= 0:
                continue
            integral = ia * ia * (right - left) + ia * di * (right ** 2 - left ** 2) + di * di * (right ** 3 - left ** 3) / 3
            dose += dt * integral / (current_ref_A ** 2 * 3600.)
    return float(max(0., dose)), q


# V7 implementation: features-02
from __future__ import annotations

def voltage_memory_doses(time_s, voltage_V, tau_s=240., voltage_origin_V=4., voltage_scale_V=.2):
    """Return F1, F2 and causal filter state on the observed grid.

    x=[(V-V0)/scale]+; tau M'=x-M; M(0)=0. F1=integral x^2 dh,
    F2=integral x M dh. The primary memory hypothesis uses F2 alone with
    a monotone calibrated link. The manuscript's signed F1/F2 endpoint fit
    is recorded separately. Filter state is never reset at segment boundaries.
    """
    t, voltage = np.asarray(time_s, float), np.asarray(voltage_V, float)
    if tau_s <= 0 or voltage_scale_V <= 0:
        raise ValueError("Memory and voltage scales must be positive")
    raw = (voltage - voltage_origin_V) / voltage_scale_V
    memory = np.zeros(len(t), float)
    f1 = f2 = 0.
    state = 0.
    for k, (a, b, va, vb) in enumerate(zip(t[:-1], t[1:], raw[:-1], raw[1:])):
        dt = float(b - a)
        if dt <= 0:
            memory[k + 1] = state
            continue
        cuts = [0., 1.]
        if va != vb:
            crossing = -va / (vb - va)
            if 0 < crossing < 1:
                cuts.append(float(crossing))
        cuts.sort()
        for left, right in zip(cuts[:-1], cuts[1:]):
            width = dt * (right - left)
            xa = max(0., float(va + (vb - va) * left))
            xb = max(0., float(va + (vb - va) * right))
            slope = (xb - xa) / width
            u = width * (_GAUSS_X + 1.) / 2
            decay = np.exp(-u / tau_s)
            one_minus_decay = -np.expm1(-u / tau_s)
            filt = state * decay + xa * one_minus_decay + slope * (u - tau_s * one_minus_decay)
            x = xa + slope * u
            f1 += width * (xa * xa + xa * xb + xb * xb) / (3. * 3600.)
            f2 += width * float(_GAUSS_W @ np.maximum(x * filt, 0.)) / (2. * 3600.)
            omd = -np.expm1(-width / tau_s)
            state = max(0., float(state * (1. - omd) + xa * omd + slope * (width - tau_s * omd)))
        memory[k + 1] = state
    return float(max(0., f1)), float(max(0., f2)), memory


def legacy_current_features(time_s, current_A, config=None):
    """Original four current summaries, retained as retrospective controls."""
    e = (config or {}).get("experiment", {})
    iref, tref, threshold = float(e.get("current_ref_A", 5.)), float(e.get("time_ref_s", 600.)), float(e.get("threshold", 1.))
    t, raw = np.asarray(time_s, float), -np.asarray(current_A, float) / iref
    if iref <= 0 or tref <= 0 or threshold < 0:
        raise ValueError("Invalid legacy feature references")
    result = np.array([max(0., float(np.max(raw))), 0., 0., 0.])
    for a, b, sa, sb in zip(t[:-1], t[1:], raw[:-1], raw[1:]):
        if b <= a:
            continue
        cuts = [0., 1.]
        if sa != sb:
            cuts += [(level - sa) / (sb - sa) for level in (0., threshold) if 0 < (level - sa) / (sb - sa) < 1]
        cuts = sorted(set(cuts))
        for u, v in zip(cuts[:-1], cuts[1:]):
            left, right = a + (b - a) * u, a + (b - a) * v
            dt = right - left
            x, y = max(0., sa + (sb - sa) * u), max(0., sa + (sb - sa) * v)
            dose = (x + y) * dt / 2
            result[1] += dose / tref
            result[2] += (max(x - threshold, 0.) + max(y - threshold, 0.)) * dt / (2 * tref)
            result[3] += (left * dose + dt * dt * (x / 2 + (y - x) / 3)) / (tref * tref)
    return result


def extract_hypothesis_features(trace, config=None, observation_time_s=None):
    """Compute four prospective scores and explicit diagnostic controls.

    `gross_observation_mAh` is a response interpolated from simulated cumulative
    gross deposition; it never enters an electrical predictor. Set the readout
    before evaluating the physical program. For a trace without response labels,
    this function is also suitable for electrical-feature validation.
    """
    config = config or {}
    e = config.get("experiment", {})
    t_raw = np.asarray(trace["t_s"], float)
    readout = float(t_raw[-1] - t_raw[0]) if observation_time_s is None else float(observation_time_s)
    prefix = prefix_trace(trace, readout)
    t, current, voltage = [np.asarray(prefix[key], float) for key in ("t_s", "I_A", "V_V")]
    if len(t) == 0 or not np.isfinite(current).all() or not np.isfinite(voltage).all():
        raise ValueError("Electrical prefix must be finite and nonempty")
    r042, r008 = manuscript_rates(voltage, current)
    d042, d008 = float(trapezoid(r042, t) / 3.6), float(trapezoid(r008, t) / 3.6)
    gate, q = charge_gated_dose(t, current, float(e.get("current_ref_A", 5.)), float(e.get("charge_gate_Ah", 1.5)))
    tau = float(e.get("memory_tau_s", 240.))
    f1, f2, memory = voltage_memory_doses(t, voltage, tau_s=tau)
    features = np.array([d042, d008, gate, f2], float)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite electrical hypothesis functional")
    frozen = {
        "c042": d042,
        "c008": d008,
        "charge_gated": float(max(0., np.expm1(2.42109 + 4.95816 * np.log1p(gate)))),
        "memory": float(max(0., np.expm1(3.01425 + 6.04330 * np.log1p(f1) - 3.86767 * np.log1p(f2)))),
        "net_charge": float(990.9703 * max(float(q[-1]) - 3.058364, 0.)),
    }
    out = {
        "feature_names": list(HYPOTHESIS_FEATURE_NAMES), "features": features.tolist(),
        "feature_units": list(FEATURE_UNITS), "observation_time_s": readout,
        "feature_interval": "realized electrical trajectory from 0 to prescheduled observation time",
        "feature_method": "observed voltage/current; numerical rate quadrature, exact piecewise-linear charge-gate integration, causal exponential memory",
        "gross_observation_mAh": float(prefix["gross_mAh"][-1] - prefix["gross_mAh"][0]) if "gross_mAh" in prefix else float("nan"),
        "baseline_feature_names": list(LEGACY_FEATURE_NAMES),
        "baseline_features": legacy_current_features(t, current, config).tolist(),
        "instantaneous_voltage_dose": f1, "memory_voltage_dose": f2,
        "memory_state_at_observation": float(memory[-1]), "memory_tau_s": tau,
        "net_charge_Ah": float(q[-1]), "frozen_predictions_mAh": frozen,
        "frozen_endpoint_scope": "Printed charge-gate, memory and net-charge endpoint equations are transfer diagnostics, not the primary causal models; nonzero zero-exposure intercepts are retained intentionally.",
    }
    return out


def diagnostic_prefixes(trace, config=None, readout_times_s=(150., 300., 450., 600.)):
    """Saved prefix checks, never automatically independent likelihood rows."""
    duration = float(np.asarray(trace["t_s"])[-1] - np.asarray(trace["t_s"])[0])
    records = []
    for at in sorted(set(float(v) for v in readout_times_s)):
        if 0 <= at <= duration + 1e-6:
            row = extract_hypothesis_features(trace, config, at)
            row["role"] = "diagnostic_only_not_an_independent_evidence_update"
            records.append(row)
    return records


# V7 implementation: hypotheses-01
"""Prospective comparison of four electrical deposition functionals.

The primary response is log1p(gross_mAh / 1 mAh), observed once per
predeclared probe. Every hypothesis has the same zero-intercept working model
    y = beta * log1p(F_h / scale_h) + discrepancy, beta > 0.
A normal--inverse-gamma prior is conditioned on the positive coefficient;
evidence, predictive densities and hypothesis information integrate beta and
variance analytically. The structural mean starts at zero and is monotone in a
causal cumulative feature. The Gaussian discrepancy remains an approximation:
it is not measured cell-to-cell variation and may assign mass below zero.

C042/C008 descriptors integrate the manuscript's frozen nonnegative rate laws.
Calibration does NOT validate their printed coefficients. Charge-gated J^2 and
F2=integral x*M_240[x] dh are declared causal dose hypotheses. In particular the
memory hypothesis is NOT the manuscript's signed two-term endpoint regression.
Frozen printed equations and an instantaneous-F1 ablation are reported separately.

Design attention q=(1-epsilon)*p+epsilon/K is separate from scientific posterior
p. It enters information acquisition only; every actual eligible observation
updates all four scientific likelihoods and conditional parameter posteriors.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import t as student_t


HYPOTHESIS_NAMES = ("c042", "c008", "charge_gated", "memory")


def stable_log_normalize(log_scores):
    """Normalize logs while retaining a near-unit leader's small tail."""
    values = np.asarray(log_scores, dtype=float)
    if values.ndim != 1 or not len(values) or np.any(np.isnan(values)) or np.any(values == np.inf):
        raise ValueError("Expected finite or minus-infinite log scores.")
    lead = int(np.argmax(values))
    if not np.isfinite(values[lead]):
        raise ValueError("At least one log score must be finite.")
    shifted = values - values[lead]
    other = np.arange(len(values)) != lead
    correction = math.log1p(math.fsum(np.exp(shifted[other]).tolist()))
    return shifted - correction


def _probability_vector(weights, size=None):
    value = np.asarray(weights, dtype=float)
    if (value.ndim != 1 or (size is not None and value.shape != (size,))
            or not len(value) or np.any(~np.isfinite(value)) or np.any(value < 0)
            or not float(value.sum()) > 0):
        raise ValueError("Probability weights must be finite, nonnegative, and have positive sum.")
    return value / float(value.sum())


def categorical_entropy(weights):
    """Entropy in nats, retaining the small normalization correction near one."""
    value = _probability_vector(weights)
    logs = np.full(len(value), -np.inf)
    positive = value > 0
    logs[positive] = np.log(value[positive])
    logs = stable_log_normalize(logs)
    return -math.fsum((np.exp(logs[positive]) * logs[positive]).tolist())


def _stratified_sample_counts(weights, total):
    """Allocate an exact total budget and retain every positive design weight."""
    weights = _probability_vector(weights)
    total = int(total)
    active = np.flatnonzero(weights > 0)
    if total < len(active):
        raise ValueError("The total predictive sample budget must cover each positive design weight.")
    counts = np.zeros(len(weights), dtype=int)
    minimum = min(4, total // len(active))
    counts[active] = minimum
    remaining = total - int(counts.sum())
    allocation = remaining * weights
    extra = np.floor(allocation).astype(int)
    counts += extra
    remainder = total - int(counts.sum())
    order = active[np.argsort(-(allocation[active] - extra[active]), kind="stable")]
    counts[order[:remainder]] += 1
    if int(counts.sum()) != total:
        raise RuntimeError("Predictive sample allocation did not preserve its declared total.")
    return counts


def default_inference_config() -> dict:
    """Return a fresh, explicit specification of common inference assumptions."""
    return {
        "damage_scale_mAh": 1.0,
        "feature_scales": [1.0, 1.0, 0.1, 0.1],
        "feature_transform": "log1p",
        "zero_intercept": True,
        "model_prior": [0.25, 0.25, 0.25, 0.25],
        "prior_mean": [0.0],
        "prior_covariance": [[4.0]],
        "prior_shape": 2.5,
        "prior_scale": 0.25,
        "information_samples": 64,
        "likelihood": "Gaussian working discrepancy on log1p(gross_mAh / damage_scale_mAh)",
        "positive_slope": True,
    }


def _fixed_feature_scales(config: dict, inference: dict) -> np.ndarray:
    """Fixed, declared scales; never estimated from outcome data.

    The first two dimensions are mAh, the last two are numerical-hour doses.
    Equal scales for the first two and the outcome mean beta=1 recovers their
    frozen integrated predictions exactly. Dose scales are calibration choices,
    not empirical physical constants.
    """
    supplied = inference.get("feature_scales")
    scales = np.asarray([1.0, 1.0, 0.1, 0.1] if supplied is None else supplied,
                        dtype=float)
    if scales.shape != (4,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("feature_scales must contain four finite positive constants.")
    return scales


def transform_damage(damage_mAh, config: dict) -> np.ndarray:
    """Transform measured nonnegative damage without inventing observations."""
    inference = default_inference_config()
    inference.update(config.get("inference", config if "damage_scale_mAh" in config else {}))
    scale = float(inference["damage_scale_mAh"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("damage_scale_mAh must be finite and positive.")
    values = np.asarray(damage_mAh, dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < -1e-12):
        raise ValueError("Only finite nonnegative observed gross deposition may enter the likelihood.")
    return np.log1p(np.maximum(values, 0.0) / scale)


def _feature_array(F) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim == 1 and F.size == 4:
        F = F.reshape(1, 4)
    if F.ndim != 2 or F.shape[1] != 4 or np.any(~np.isfinite(F)):
        raise ValueError("Expected a finite feature matrix with shape (N, 4).")
    if np.any(F < -1e-12):
        raise ValueError("Cumulative hypothesis features must be nonnegative.")
    return np.maximum(F, 0.0)


class HypothesisBank:
    """Bayesian comparison of four zero-origin, increasing deposition models.

    ``fit`` uses all UNIQUE eligible observations. Repeated calls recompute the
    posterior from the same fixed prior, so checkpoint reconstruction does not
    double-count evidence. Cache hits and failed/incomplete experiments must be
    filtered by the caller before fitting.

    ``information_gain`` estimates single-observation model-label information in
    nats. It uses stratified predictive Monte Carlo with common random draws
    across candidate waveforms. Small Monte Carlo excursions are clipped to the
    mathematically possible entropy interval; the estimate is not exact.
    """

    names = list(HYPOTHESIS_NAMES)

    def __init__(self, config: dict | None = None):
        self.config = copy.deepcopy(config or {})
        self.inference = default_inference_config()
        supplied = self.config.get("inference", {})
        # Also accept the inference sub-dictionary on its own for small tests.
        if not supplied and any(k in self.config for k in self.inference):
            supplied = self.config
        self.inference.update(copy.deepcopy(supplied))
        if self.inference.get("positive_slope", True) is not True:
            raise ValueError("This bank implements the selected increasing-damage hypotheses.")
        if self.inference.get("zero_intercept", True) is not True:
            raise ValueError("The v2 cumulative models have a fixed zero intercept.")
        if self.inference.get("feature_transform", "log1p") != "log1p":
            raise ValueError("The v2 bank uses the declared log1p feature transform.")
        self.feature_scales = _fixed_feature_scales(self.config, self.inference)
        self.m0 = np.asarray(self.inference["prior_mean"], dtype=float)
        self.V0 = np.asarray(self.inference["prior_covariance"], dtype=float)
        self.a0 = float(self.inference["prior_shape"])
        self.b0 = float(self.inference["prior_scale"])
        if self.m0.shape != (1,) or self.V0.shape != (1, 1):
            raise ValueError("The zero-intercept prior needs one coefficient and a 1x1 covariance.")
        if not np.all(np.isfinite(self.m0)) or not np.all(np.isfinite(self.V0)):
            raise ValueError("Prior parameters must be finite.")
        if not np.allclose(self.V0, self.V0.T):
            raise ValueError("prior_covariance must be symmetric positive definite.")
        np.linalg.cholesky(self.V0)
        if self.a0 <= 1 or self.b0 <= 0:
            raise ValueError("prior_shape must exceed 1 and prior_scale must be positive.")
        self.P0 = np.linalg.inv(self.V0)
        self.prior = np.asarray(self.inference["model_prior"], dtype=float)
        if self.prior.shape != (4,) or not np.all(np.isfinite(self.prior)) or np.any(self.prior <= 0):
            raise ValueError("All four model prior weights must be finite and positive.")
        self.prior /= self.prior.sum()
        self._log_prior_sign = float(student_t.logcdf(
            self.m0[0] / np.sqrt(self.b0 / self.a0 * self.V0[0, 0]), 2 * self.a0))
        self.fit(np.empty((0, 4)), np.empty(0))

    def fit(self, F, y):
        F = _feature_array(F)
        y = np.asarray(y, dtype=float).reshape(-1)
        if y.size != len(F) or np.any(~np.isfinite(y)):
            raise ValueError("One finite transformed damage observation is required per feature row.")
        self.F = F.copy()
        self.y = y.copy()
        self.n_observations = len(y)
        self.models: list[dict[str, Any]] = []
        self.log_evidence = np.empty(4)
        _, logdetV0 = np.linalg.slogdet(self.V0)
        for h in range(4):
            x = np.log1p(F[:, h] / self.feature_scales[h])
            X = x[:, None]
            precision = self.P0 + X.T @ X
            V = np.linalg.inv(precision)
            m = np.linalg.solve(precision, self.P0 @ self.m0 + X.T @ y)
            a = self.a0 + len(y) / 2
            residual = y - X @ m
            prior_delta = m - self.m0
            b = self.b0 + 0.5 * (residual @ residual + prior_delta @ self.P0 @ prior_delta)
            b = max(float(b), np.finfo(float).tiny)
            nu = 2 * a
            slope_scale = np.sqrt(b / a * V[0, 0])
            log_sign = float(student_t.logcdf(m[0] / slope_scale, nu))
            _, logdetV = np.linalg.slogdet(V)
            logz = (-0.5 * len(y) * np.log(2 * np.pi)
                    + 0.5 * (logdetV - logdetV0)
                    + self.a0 * np.log(self.b0) - a * np.log(b)
                    + gammaln(a) - gammaln(self.a0)
                    + log_sign - self._log_prior_sign)
            model = dict(m=m, V=V, a=float(a), b=b, nu=float(nu),
                         slope_scale=float(slope_scale), log_sign=log_sign)
            self.models.append(model)
            self.log_evidence[h] = logz
        logposterior = np.log(self.prior) + self.log_evidence
        self.log_weights = stable_log_normalize(logposterior)
        self.weights = np.exp(self.log_weights)
        return self

    def design_weights(self, epsilon=None):
        """Return (1-epsilon)*p + epsilon/K without modifying scientific p."""
        if epsilon is None:
            epsilon = self.config.get("search", {}).get("design_epsilon", 0.2)
        epsilon = float(epsilon)
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("design_epsilon must lie in [0,1].")
        scientific = _probability_vector(self.weights, len(self.names))
        return (1.0 - epsilon) * scientific + epsilon / len(self.names)

    def _predictive_parts(self, F: np.ndarray, h: int):
        model = self.models[h]
        X = np.log1p(F[:, h] / self.feature_scales[h])[:, None]
        mu = X @ model["m"]
        scale2 = model["b"] / model["a"] * (
            1 + np.einsum("ij,jk,ik->i", X, model["V"], X))
        covariance = model["b"] / model["a"] * (X @ model["V"][:, 0])
        slope_scale2 = model["slope_scale"] ** 2
        return model, mu, scale2, covariance, slope_scale2

    @staticmethod
    def _truncated_standard_moments(model):
        nu = model["nu"]
        lower = -model["m"][0] / model["slope_scale"]
        ratio = np.exp(student_t.logpdf(lower, nu) - model["log_sign"])
        ez = (nu + lower * lower) / (nu - 1) * ratio
        ez2 = (nu + lower * (nu + lower * lower) * ratio) / (nu - 2)
        # Floating-point cancellation only; no scientific variance floor.
        return float(ez), float(max(ez2, ez * ez))

    def predict(self, F):
        """Exact mean/std of the noise-inclusive positive-slope predictive law."""
        F = _feature_array(F)
        means, variances = np.empty((len(F), 4)), np.empty((len(F), 4))
        for h in range(4):
            model, mu, scale2, covariance, slope_scale2 = self._predictive_parts(F, h)
            ez, ez2 = self._truncated_standard_moments(model)
            rho = covariance / slope_scale2
            residual_scale2 = np.maximum(scale2 - covariance * covariance / slope_scale2, 0.0)
            means[:, h] = mu + rho * model["slope_scale"] * ez
            variances[:, h] = (rho * rho * slope_scale2 * max(ez2 - ez * ez, 0.0)
                              + residual_scale2 * (model["nu"] + ez2) / (model["nu"] - 1))
        return means, np.sqrt(np.maximum(variances, 0.0))

    def _log_predictive_many(self, F: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Return N x 4 x S integrated log densities for N x S outcomes."""
        if values.ndim != 2 or values.shape[0] != len(F):
            raise ValueError("Outcome grid must have shape (N,S).")
        result = np.empty((len(F), 4, values.shape[1]))
        for h in range(4):
            model, mu, scale2, covariance, slope_scale2 = self._predictive_parts(F, h)
            residual = values - mu[:, None]
            normalized2 = residual * residual / scale2[:, None]
            conditional_mean = (model["m"][0]
                                + covariance[:, None] / scale2[:, None] * residual)
            remaining = np.maximum(slope_scale2 - covariance * covariance / scale2,
                                   np.finfo(float).tiny)
            conditional_scale = np.sqrt(
                remaining[:, None] * (model["nu"] + normalized2) / (model["nu"] + 1))
            log_sign_given_y = student_t.logcdf(
                conditional_mean / conditional_scale, model["nu"] + 1)
            base = student_t.logpdf(
                residual / np.sqrt(scale2[:, None]), model["nu"]) - 0.5 * np.log(scale2[:, None])
            result[:, h, :] = base + log_sign_given_y - model["log_sign"]
        return result

    def log_predictive(self, F, y):
        """Integrated log density for every observation under every hypothesis."""
        F = _feature_array(F)
        y = np.asarray(y, dtype=float)
        if y.ndim == 0:
            y = np.full(len(F), float(y))
        y = y.reshape(-1)
        if len(y) != len(F) or np.any(~np.isfinite(y)):
            raise ValueError("Expected one finite outcome per candidate.")
        return self._log_predictive_many(F, y[:, None])[:, :, 0]

    def _sample_one_model(self, F: np.ndarray, h: int, n_samples: int, rng):
        """Exact predictive draws, with common random quantiles across candidates."""
        model, mu, scale2, covariance, slope_scale2 = self._predictive_parts(F, h)
        u = np.maximum(rng.random(n_samples), np.finfo(float).eps)
        # Tail parameterization avoids loss of precision when Pr(beta>0) is tiny.
        survival = np.exp(np.maximum(np.log(u) + model["log_sign"],
                                     np.log(np.finfo(float).tiny)))
        z = student_t.isf(survival, model["nu"])
        slope_delta = model["slope_scale"] * z
        conditional_mean = mu[:, None] + covariance[:, None] / slope_scale2 * slope_delta[None, :]
        remaining = np.maximum(scale2 - covariance * covariance / slope_scale2, 0.0)
        conditional_scale = np.sqrt(
            remaining[:, None] * (model["nu"] + z[None, :] ** 2) / (model["nu"] + 1))
        noise = rng.standard_t(model["nu"] + 1, size=n_samples)
        return conditional_mean + conditional_scale * noise[None, :]

    def predictive_samples(self, F, n_samples=256, rng=None):
        """Return N x 4 x S exact marginal predictive draws (not new evidence)."""
        F = _feature_array(F)
        rng = np.random.default_rng(0) if rng is None else rng
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError("n_samples must be positive.")
        return np.stack([self._sample_one_model(F, h, n_samples, rng)
                         for h in range(4)], axis=1)

    def information_gain(self, F, rng=None, n_samples=None, focus=None,
                         design_weights=None, return_details=False):
        """Estimate global design-weighted information, conditional on measured F.

        The design vector weights BOTH source expectations and the predictive
        mixture. A hypothetical outcome updates q by Bayes' rule, never by
        updating scientific p and smoothing it again. Actual evidence enters
        only fit() with unique measured F and y.

        n_samples is an exact TOTAL budget, not a per-model budget. Positive
        design weights retain at least min(4, floor(S/K_active)) source draws,
        even when their scientific posterior is tiny. Weighted stratification
        remains valid when counts differ from S*q. Common draws across candidate
        rows reduce ranking noise; neural/feature uncertainty is handled outside.

        Omitted design_weights means scientific p for backwards compatibility.
        Search explicitly supplies design_weights(epsilon). Optional details
        preserve raw weighted model terms, including Monte Carlo negatives.
        """
        F = _feature_array(F)
        if focus not in (None, "global"):
            raise ValueError("Only global epsilon-mixture design is supported; no hypothesis/pair focus.")
        rng = np.random.default_rng(0) if rng is None else rng
        n_samples = int(self.inference["information_samples"] if n_samples is None else n_samples)
        if n_samples < len(self.names):
            raise ValueError("Use at least four predictive samples.")
        weights = _probability_vector(
            self.weights if design_weights is None else design_weights, len(self.names))
        logweights = np.full(len(weights), -np.inf)
        positive = weights > 0
        logweights[positive] = np.log(weights[positive])
        logweights = stable_log_normalize(logweights)
        weights = np.exp(logweights)
        upper = categorical_entropy(weights)
        counts = _stratified_sample_counts(weights, n_samples)
        contributions = np.zeros((len(F), len(self.names)))
        used = 0
        if len(F) and upper > 1e-14:
            source_seeds = rng.integers(0, np.iinfo(np.int64).max, size=len(self.names))
            for source, count in enumerate(counts):
                if count == 0:
                    continue
                values = self._sample_one_model(
                    F, source, int(count), np.random.default_rng(int(source_seeds[source])))
                logp = self._log_predictive_many(F, values)
                logmixture = logsumexp(logp + logweights[None, :, None], axis=1)
                contributions[:, source] = weights[source] * np.mean(
                    logp[:, source, :] - logmixture, axis=1)
            used = int(counts.sum())
        raw = contributions.sum(axis=1)
        result = np.clip(raw, 0.0, upper)
        result[np.abs(result) < 1e-12] = 0.0
        if not np.all(np.isfinite(result)) or not np.all(np.isfinite(contributions)):
            raise FloatingPointError("Nonfinite information estimate; inspect inference inputs.")
        if not return_details:
            return result
        return {
            "information_nats": result,
            "raw_information_nats": raw,
            "per_hypothesis_contributions_nats": contributions,
            "clipping_delta_nats": result - raw,
            "design_weights": weights.tolist(),
            "scientific_weights": self.weights.tolist(),
            "design_entropy_nats": float(upper),
            "scientific_entropy_nats": categorical_entropy(self.weights),
            "sample_counts": (counts if used else np.zeros_like(counts)).tolist(),
            "n_samples_requested": int(n_samples),
            "n_samples_used": used,
            "objective": "Expected KL of hypothetical design posterior q+ from q; scientific p unchanged",
            "conditioning": "Conditional on measured electrical F; average over feature forecasts outside",
        }

    def predictive_check(self, F, y, *, n_samples=512, rng=None, level=0.90):
        """Held-out descriptive checks; never turn these rows into training data."""
        F = _feature_array(F)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(F):
            raise ValueError("Held-out features/outcomes must align.")
        mean, std = self.predict(F)
        draws = self.predictive_samples(F, n_samples=n_samples, rng=rng)
        lower, upper = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=2)
        scores = self.log_predictive(F, y)
        out = {}
        for h, name in enumerate(self.names):
            out[name] = {
                "n": len(y),
                "mean_log_predictive_density": float(np.mean(scores[:, h])) if len(y) else None,
                "rmse_transformed_damage": float(np.sqrt(np.mean((y - mean[:, h]) ** 2))) if len(y) else None,
                "predictive_interval_level": level,
                "predictive_interval_coverage": float(np.mean((y >= lower[:, h]) & (y <= upper[:, h]))) if len(y) else None,
                "mean_predictive_probability_below_zero": float(np.mean(draws[:, h, :] < 0)) if len(y) else None,
                "interpretation": "Descriptive predictive checks, not proof that a model is physically true.",
            }
        return out

    def snapshot(self, design_epsilon=None):
        summaries = []
        for h, model in enumerate(self.models):
            ez, ez2 = self._truncated_standard_moments(model)
            mean_slope = model["m"][0] + model["slope_scale"] * ez
            mean_intercept = 0.0
            tail = np.exp(model["log_sign"]) * np.asarray([0.975, 0.025])
            slope_interval = (model["m"][0]
                              + model["slope_scale"] * student_t.isf(tail, model["nu"]))
            summaries.append({
                "hypothesis": self.names[h],
                "untruncated_location": model["m"].tolist(),
                "untruncated_covariance_factor": model["V"].tolist(),
                "inverse_gamma_shape": model["a"],
                "inverse_gamma_scale": model["b"],
                "log_positive_slope_probability_untruncated": model["log_sign"],
                "mean_intercept": float(mean_intercept),
                "mean_positive_slope": float(max(mean_slope, 0.0)),
                "positive_slope_95pct_interval": np.maximum(slope_interval, 0.0).tolist(),
            })
        no_variation = self.n_observations < 2 or float(np.ptp(self.y)) <= 1e-8
        if design_epsilon is None:
            design_epsilon = self.config.get("search", {}).get("design_epsilon", 0.2)
        design = self.design_weights(design_epsilon)
        scientific_entropy = categorical_entropy(self.weights)
        return {
            "names": list(self.names),
            "n_observations": self.n_observations,
            "weights": self.weights.tolist(),
            "scientific_weights": self.weights.tolist(),
            "design_weights": design.tolist(),
            "design_epsilon": float(design_epsilon),
            "design_weight_formula": "(1-epsilon)*scientific_weights + epsilon/K",
            "design_weights_role": "Acquisition attention only; never scientific evidence or parameter weighting",
            "log_evidence": self.log_evidence.tolist(),
            "model_prior": self.prior.tolist(),
            "feature_scales": self.feature_scales.tolist(),
            "entropy_nats": scientific_entropy,
            "scientific_entropy_nats": scientific_entropy,
            "design_entropy_nats": categorical_entropy(design),
            "positive_slope": True,
            "zero_intercept": True,
            "feature_transform": "log1p",
            "response": "gross_observation_mAh",
            "calibration": "Recalibrated structural laws; frozen manuscript predictions are separate diagnostics",
            "likelihood": self.inference["likelihood"],
            "inference": "Exact NIG evidence and predictive densities conditioned on positive slope",
            "models": summaries,
            "outcome_variation_resolved": not no_variation,
            "scientific_conclusion": (
                "Unresolved: insufficient observed outcome variation." if no_variation else
                "Relative support within four causal cumulative candidates; assess held-out adequacy and the separate memory ablation."),
        }


# V7 implementation: hypotheses-02
from __future__ import annotations

def memory_ablation_check(training_records, heldout_records, config=None, *, n_samples=256,
                          instantaneous_feature_key="instantaneous_voltage_dose"):
    """Compare F2 memory dose with instantaneous F1 on fresh held-out programs.

    This is a separate diagnostic, never an additional primary hypothesis and
    never used by acquisition. Supply one campaign's records. Both alternatives
    use the same unique eligible training observations, zero-intercept prior,
    numerical-hour scale, response and discrepancy. Held-out records are used
    only for scoring; neither their outcomes nor features affect calibration.

    Replacing F2 by F1 tests these two scalar dose explanations. It does not
    establish memory beyond all possible instantaneous V--I descriptions, and
    it does not validate the manuscript's signed two-term endpoint regression.
    """
    training_records, heldout_records = list(training_records), list(heldout_records)
    campaigns = {row["campaign"] for row in training_records + heldout_records
                 if row.get("campaign") is not None}
    if len(campaigns) > 1:
        raise ValueError("Run the memory ablation separately for each campaign; do not pool repeated physical programs across policies/seeds.")
    if not isinstance(instantaneous_feature_key, str) or not instantaneous_feature_key:
        raise ValueError("instantaneous_feature_key must name the recorded F1 dose.")

    def usable_unique(rows, *, training):
        result, seen_waveforms, seen_prefixes = [], set(), set()
        excluded = {"ineligible_or_nonfinite": 0, "duplicate": 0, "wrong_stage": 0}
        for i, row in enumerate(rows):
            if training and (row.get("stage") == "heldout"
                             or row.get("used_for_learning") is False):
                excluded["wrong_stage"] += 1
                continue
            if not training and row.get("stage") not in (None, "heldout"):
                excluded["wrong_stage"] += 1
                continue
            try:
                feature = np.asarray(row["features"], dtype=float)
                f1 = float(row[instantaneous_feature_key])
                outcome = float(row["outcome_y"])
                valid = (row.get("eligible_damage", False)
                         and feature.shape == (4,) and np.isfinite(feature).all()
                         and (feature >= 0).all() and np.isfinite(f1) and f1 >= 0
                         and np.isfinite(outcome))
            except (KeyError, TypeError, ValueError):
                valid = False
            if not valid:
                excluded["ineligible_or_nonfinite"] += 1
                continue
            key = row.get("physical_program_key", row.get("candidate_id", f"row_{i}"))
            prefix = row.get("observation_key", key)
            if key in seen_waveforms or prefix in seen_prefixes:
                excluded["duplicate"] += 1
                continue
            seen_waveforms.add(key)
            seen_prefixes.add(prefix)
            result.append((key, row))
        return result, excluded

    train, excluded_train = usable_unique(training_records, training=True)
    heldout, excluded_holdout = usable_unique(heldout_records, training=False)
    train_keys = {key for key, _ in train}
    train_prefixes = {row.get("observation_key", key) for key, row in train}
    overlap = sum(key in train_keys or row.get("observation_key", key) in train_prefixes
                  for key, row in heldout)
    heldout = [(key, row) for key, row in heldout if key not in train_keys
               and row.get("observation_key", key) not in train_prefixes]
    result = {
        "scope": "Separate F2-memory versus F1-instantaneous scalar-dose diagnostic; not part of acquisition or the four-model posterior",
        "calibration": "Identical zero-intercept positive-slope NIG law and feature scale for both alternatives",
        "n_unique_training_programs": len(train),
        "n_unique_eligible_heldout_programs": len(heldout),
        "excluded_training": excluded_train,
        "excluded_heldout": excluded_holdout,
        "excluded_training_overlap": overlap,
        "mean_log_predictive_density_memory_minus_instantaneous": None,
        "model_checks": {},
        "paired_heldout_log_predictive_differences": [],
        "interpretation": "No independent memory-effect claim follows from the primary four-model winner alone.",
    }
    if not train or not heldout:
        result["status"] = "insufficient_training_or_heldout_observations"
        return result

    def arrays(rows, instantaneous):
        F = np.asarray([row["features"] for _, row in rows], dtype=float)
        if instantaneous:
            F[:, 3] = [row[instantaneous_feature_key] for _, row in rows]
        y = np.asarray([row["outcome_y"] for _, row in rows], dtype=float)
        return F, y

    scores = {}
    for label, instantaneous in [("memory_F2", False), ("instantaneous_F1", True)]:
        F_train, y_train = arrays(train, instantaneous)
        F_test, y_test = arrays(heldout, instantaneous)
        bank = HypothesisBank(config).fit(F_train, y_train)
        scores[label] = bank.log_predictive(F_test, y_test)[:, 3]
        check = bank.predictive_check(
            F_test, y_test, n_samples=int(n_samples), rng=np.random.default_rng(85123))
        result["model_checks"][label] = check["memory"]
        result["model_checks"][label]["coefficient"] = bank.snapshot()["models"][3]
    differences = scores["memory_F2"] - scores["instantaneous_F1"]
    result["mean_log_predictive_density_memory_minus_instantaneous"] = float(differences.mean())
    result["paired_heldout_log_predictive_differences"] = [
        {"physical_program_key": key, "memory_minus_instantaneous": float(delta)}
        for (key, _), delta in zip(heldout, differences)]
    both = train + heldout
    f1 = np.asarray([row[instantaneous_feature_key] for _, row in both], float)
    f2 = np.asarray([row["features"][3] for _, row in both], float)
    if np.ptp(f1) > 1e-12 and np.ptp(f2) > 1e-12:
        result["F1_F2_correlation_all_scored_programs"] = float(np.corrcoef(f1, f2)[0, 1])
    else:
        result["F1_F2_correlation_all_scored_programs"] = None
    result["status"] = ("indistinguishable_or_constant_doses" if
                        (np.allclose(f1, f2, atol=1e-12, rtol=1e-9)
                         or max(np.ptp(f1), np.ptp(f2)) <= 1e-12)
                        else "scored_on_heldout_programs")
    return result


# V7 implementation: parameters-01
"""Declared priors and causal waveform functionals with learnable parameters.

Every node is drawn from a predeclared scrambled Sobol prior quadrature. No
outcome is used to choose the grid. The scientific posterior learns weights on
these nodes; fixed physical units and normalizations are not fitted parameters.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.stats import qmc



PARAMETER_HYPOTHESES = ("c042", "c008", "charge_gated", "memory")
C042_AMPLITUDE = 4.497970 * 4.2559376
C008_AMPLITUDE = (2 * .0602197) ** 2


def _prior(name, bounds, distribution, unit):
    return dict(name=name, bounds=list(map(float, bounds)), distribution=distribution, unit=unit)


def default_parameter_config(profile="LIGHT"):
    return {
        "enabled": True,
        "method": "fixed_scrambled_Sobol_prior_quadrature",
        "nodes_per_hypothesis": 1024,
        "design_nodes_per_hypothesis": 8,
        "prior_seed": 730241,
        "minimum_ess_fraction": .02,
        "boundary_fraction": .05,
        "prior_semantics": "Independent bounded priors declared before any outcomes; loguniform uses uniform log coordinates",
        "priors": {
            "c042": [
                _prior("amplitude", [C042_AMPLITUDE*.1, C042_AMPLITUDE*10], "loguniform", "rate scale; V/A numerical convention"),
                _prior("onset_voltage_V", [3.4, 4.2], "uniform", "V"),
                _prior("zero_voltage_V", [3.9, 4.6], "uniform", "V"),
            ],
            "c008": [
                _prior("amplitude", [C008_AMPLITUDE*.1, C008_AMPLITUDE*10], "loguniform", "rate scale; V/A numerical convention"),
                _prior("root_low_V", [2.8, 3.6], "uniform", "V"),
                _prior("root_mid_V", [3.6, 4.4], "uniform", "V"),
                _prior("root_high_V", [4.5, 7.5], "uniform", "V"),
            ],
            "charge_gated": [_prior("charge_gate_Ah", [0., 2.5], "uniform", "Ah")],
            "memory": [
                _prior("onset_voltage_V", [3.4, 4.2], "uniform", "V"),
                _prior("memory_tau_s", [15., 1200.], "loguniform", "s"),
            ],
        },
        "fixed_normalizations": {"current_ref_A": 5., "memory_voltage_scale_V": .2,
                                  "memory_initial_state": 0., "current_exponent": 2},
    }


def parameter_config(config):
    cfg = default_parameter_config(config.get("profile", "LIGHT"))
    supplied = copy.deepcopy(config.get("functional_parameters", {}))
    cfg.update(supplied)
    if cfg.get("method") != "fixed_scrambled_Sobol_prior_quadrature":
        raise ValueError("Unknown functional-parameter inference method")
    p = int(cfg["nodes_per_hypothesis"])
    if p < 2 or p & (p-1):
        raise ValueError("nodes_per_hypothesis must be a power of two >=2")
    if int(cfg["design_nodes_per_hypothesis"]) < 1:
        raise ValueError("design_nodes_per_hypothesis must be positive")
    if not 0 < float(cfg["minimum_ess_fraction"]) <= 1:
        raise ValueError("minimum_ess_fraction must lie in (0,1]")
    if not 0 < float(cfg["boundary_fraction"]) < .5:
        raise ValueError("boundary_fraction must lie in (0,.5)")
    default = default_parameter_config(config.get("profile", "LIGHT"))["priors"]
    if set(cfg["priors"]) != set(PARAMETER_HYPOTHESES):
        raise ValueError("Declare priors for exactly the four functional families")
    for h in PARAMETER_HYPOTHESES:
        expected = [p["name"] for p in default[h]]
        specs = cfg["priors"][h]
        if [p["name"] for p in specs] != expected:
            raise ValueError(f"Prior parameter names/order for {h} must be {expected}")
        for spec in specs:
            bounds = np.asarray(spec["bounds"], float)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or not bounds[0] < bounds[1]:
                raise ValueError("Prior bounds must be two finite increasing values")
            if spec["distribution"] not in {"uniform", "loguniform"}:
                raise ValueError("Use uniform or loguniform parameter priors")
            if spec["distribution"] == "loguniform" and bounds[0] <= 0:
                raise ValueError("Loguniform bounds must be positive")
            if spec["name"] in {"amplitude", "memory_tau_s"} and bounds[0] <= 0:
                raise ValueError("Amplitudes and memory times must be positive")
            if spec["name"] == "charge_gate_Ah" and bounds[0] < 0:
                raise ValueError("Charge-gate prior must be nonnegative")
            if "voltage" in spec["name"] or "root_" in spec["name"]:
                if bounds[0] <= 0:
                    raise ValueError("Voltage locations must be positive")
    roots = cfg["priors"]["c008"][1:]
    if any(roots[j]["bounds"][1] > roots[j+1]["bounds"][0] for j in range(2)):
        raise ValueError("C008 root prior intervals must be ordered and nonoverlapping")
    fixed = cfg["fixed_normalizations"]
    if fixed.get("memory_initial_state") != 0 or fixed.get("current_exponent") != 2:
        raise ValueError("V7 preserves zero initial memory and squared current structure")
    if min(float(fixed["current_ref_A"]), float(fixed["memory_voltage_scale_V"])) <= 0:
        raise ValueError("Reference normalizations must be positive")
    return cfg


@lru_cache(maxsize=32)
def _parameter_grid_cached(serialized):
    cfg = json.loads(serialized)
    p = int(cfg["nodes_per_hypothesis"])
    parameters = {}
    digest = hashlib.sha256(serialized.encode())
    for hindex, name in enumerate(PARAMETER_HYPOTHESES):
        specs = cfg["priors"][name]
        unit = qmc.Sobol(d=len(specs), scramble=True, seed=int(cfg["prior_seed"])+hindex*1009).random_base2(int(math.log2(p)))
        values = np.empty_like(unit)
        for j, spec in enumerate(specs):
            lo, hi = map(float, spec["bounds"])
            values[:, j] = (np.exp(np.log(lo)+unit[:, j]*np.log(hi/lo))
                            if spec["distribution"] == "loguniform" else lo+unit[:, j]*(hi-lo))
        digest.update(name.encode()); digest.update(values.astype("<f8").tobytes())
        values.setflags(write=False); unit.setflags(write=False)
        parameters[name] = {"parameter_names": [s["name"] for s in specs], "values": values,
                            "prior_specs": copy.deepcopy(specs), "unit_coordinates": unit,
                            "arrays_by_name": {s["name"]: values[:,j] for j,s in enumerate(specs)}}
    return {"grid_id": digest.hexdigest(), "nodes_per_hypothesis": p,
            "names": list(PARAMETER_HYPOTHESES), "parameters": parameters,
            "config": cfg, "prior_weights": np.full(p, 1./p)}


def parameter_grid(config):
    """Return immutable numerical nodes and explicit prior metadata."""
    cfg = parameter_config(config)
    return _parameter_grid_cached(json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False))


def parameter_grid_manifest(config):
    grid = parameter_grid(config)
    return {"grid_id": grid["grid_id"], "nodes_per_hypothesis": grid["nodes_per_hypothesis"],
            "names": grid["names"], "config": copy.deepcopy(grid["config"]),
            "fixed_normalizations": copy.deepcopy(grid["config"]["fixed_normalizations"]),
            "parameters": {h: {"parameter_names": p["parameter_names"],
                                "prior_specs": p["prior_specs"], "values": p["values"].tolist()}
                           for h,p in grid["parameters"].items()},
            "interpretation": "Fixed prior integration support; posterior node weights are learned separately for every family and round"}


def _charge_gates(t, current, gates, iref):
    """Exact J² integration with every gate crossing on a linear-I trace."""
    j = -np.asarray(current, float)
    q = cumulative_trapezoid(j, t, initial=0.)/3600.
    dose = np.zeros(len(gates))
    for dt, ja, jb, qa in zip(np.diff(t), j[:-1], j[1:], q[:-1]):
        if dt <= 0 or max(ja, jb) <= 0:
            continue
        dj = jb-ja
        left, right = 0., 1.
        if ja < 0 and dj > 0:
            left = -ja/dj
        if jb < 0 and dj < 0:
            right = -ja/dj
        def charge(u):
            return qa+dt*(ja*u+.5*dj*u*u)/3600.
        qleft, qright = charge(left), charge(right)
        begin = np.full(len(gates), left)
        crossing = (gates > qleft) & (gates < qright)
        if np.any(crossing):
            target = (gates[crossing]-qa)*3600./dt
            if abs(dj) < 1e-14:
                root = target/ja
            else:
                discr = np.sqrt(np.maximum(ja*ja+2*dj*target, 0.))
                root = ((-ja+discr)/dj if ja < 0 else 2*target/(ja+discr))
            begin[crossing] = np.clip(root, left, right)
        begin[gates >= qright] = right
        integral = (ja*ja*(right-begin)+ja*dj*(right*right-begin*begin)
                    +dj*dj/3*(right**3-begin**3))
        dose += np.maximum(integral, 0.)*dt/(3600.*iref*iref)
    return dose


# V7 implementation: parameters-02
from __future__ import annotations

def _memory_integrals(z):
    """Stable dimensionless integrals of the exponential response to a ramp."""
    z = np.asarray(z, float)
    e = np.exp(-z); one = -np.expm1(-z)
    a0 = np.divide(one, z, out=np.ones_like(z), where=z>0)
    a1 = np.divide(one-z*e, z*z, out=np.full_like(z,.5), where=z>0)
    A = 1-a0; B = .5-a1
    C = .5-np.divide(A,z,out=np.full_like(z,.5),where=z>0)
    D = 1/3-np.divide(B,z,out=np.full_like(z,1/3),where=z>0)
    small = z < .1
    if np.any(small):
        zz=z[small]
        aa=np.zeros_like(zz); bb=aa.copy(); cc=aa.copy(); dd=aa.copy()
        for n in range(1,11):
            term = (-1.)**(n+1)*zz**n
            aa += term/math.factorial(n+1)
            bb += term/(math.factorial(n)*(n+2))
            cc += term/math.factorial(n+2)
            dd += term/(math.factorial(n+1)*(n+3))
        A[small]=aa; B[small]=bb; C[small]=cc; D[small]=dd
        a0[small]=1-aa; a1[small]=.5-bb
    return e,one,a0,a1,A,B,C,D


def _memory_doses(t, voltage, onsets, taus, vscale):
    """Exact exponential-filter integral for piecewise-linear observed voltage.

    Each threshold crossing is split analytically. The internal state continues
    through below-onset intervals and command boundaries. Small z series avoid
    subtractive cancellation for fine traces and long relaxation times.
    """
    state=np.zeros(len(onsets)); dose=state.copy()
    for dt, va, vb in zip(np.diff(t), voltage[:-1], voltage[1:]):
        if dt <= 0:
            continue
        if va == vb:
            begin=np.zeros(len(onsets)); end=np.ones(len(onsets))
            x0=np.maximum((va-onsets)/vscale,0.); x1=x0.copy()
        else:
            crossing=np.clip((onsets-va)/(vb-va),0.,1.)
            begin=crossing if vb>va else np.zeros(len(onsets))
            end=np.ones(len(onsets)) if vb>va else crossing
            x0=np.maximum((va+(vb-va)*begin-onsets)/vscale,0.)
            x1=np.maximum((va+(vb-va)*end-onsets)/vscale,0.)
        state *= np.exp(-dt*begin/taus)
        width=dt*(end-begin)
        z=width/taus
        e,one,a0,a1,A,B,C,D=_memory_integrals(z)
        delta=x1-x0
        integral=width*(state*(x0*a0+delta*a1)+x0*(x0*A+delta*B)+delta*(x0*C+delta*D))
        dose += np.maximum(integral,0.)/3600.
        state=state*e+x0*one+delta*A
        state=np.maximum(state,0.)*np.exp(-dt*(1-end)/taus)
    return dose


def functional_parameter_features(trace, config, observation_time_s=None):
    """Return (hypothesis, prior-node) features from realized electrical data."""
    grid=parameter_grid(config)
    times=np.asarray(trace["t_s"],float)
    stop=float(times[-1]-times[0]) if observation_time_s is None else float(observation_time_s)
    p=prefix_trace(trace,stop)
    t=np.asarray(p["t_s"],float); v=np.asarray(p["V_V"],float); current=np.asarray(p["I_A"],float)
    if not len(t) or not np.isfinite(t).all() or not np.isfinite(v).all() or not np.isfinite(current).all() or np.any(v<=0):
        raise ValueError("Parameter features require finite realized time/current and strictly positive voltage")
    arrays=grid["parameters"]
    a=arrays["c042"]["arrays_by_name"]
    rate=(np.abs(current[:,None])*a["amplitude"][None,:]
          *np.maximum(1-a["onset_voltage_V"][None,:]/v[:,None],0.)
          *np.abs(1-a["zero_voltage_V"][None,:]/v[:,None]))
    c042=trapezoid(rate,t,axis=0)/3.6
    a=arrays["c008"]["arrays_by_name"]
    rate=(current[:,None]**2*a["amplitude"][None,:]
          *((v[:,None]-a["root_low_V"][None,:])*(v[:,None]-a["root_mid_V"][None,:])
            *(v[:,None]-a["root_high_V"][None,:]))**2)
    c008=trapezoid(rate,t,axis=0)/3.6
    fixed=grid["config"]["fixed_normalizations"]
    gate=_charge_gates(t,current,arrays["charge_gated"]["arrays_by_name"]["charge_gate_Ah"],float(fixed["current_ref_A"]))
    a=arrays["memory"]["arrays_by_name"]
    memory=_memory_doses(t,v,a["onset_voltage_V"],a["memory_tau_s"],float(fixed["memory_voltage_scale_V"]))
    out=np.maximum(np.stack([c042,c008,gate,memory]),0.)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite parameterized electrical functional")
    return out


# V7 implementation: parametric-01
"""Sequential Bayesian family comparison with learned functional parameters.

Numerical integration over a declared Sobol prior grid approximates the
continuous structural-parameter posterior. At each node, positive-slope NIG
calibration evidence and predictive densities are integrated analytically.
The complete grid is always used for observed evidence. A deterministic
posterior quadrature view may compress candidate-design predictions only.
"""
from __future__ import annotations

import copy
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, stdtr, stdtrit







PARAMETER_DESIGN_PERMUTATION_SALT = 170731
PARAMETER_DESIGN_METHOD = "fixed_seed_permuted_systematic_posterior_quantiles"


def _logcdf(df, x):
    return np.log(np.maximum(stdtr(df, x), np.finfo(float).tiny))


def _t_logpdf(x, df):
    return (gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi)
            -(df+1)/2*np.log1p(np.square(x)/df))


def _weighted_quantile(values, weights, probabilities):
    order=np.argsort(values)
    vv=np.asarray(values)[order]; ww=np.asarray(weights)[order]
    cumulative=np.cumsum(ww); cumulative[-1]=1.
    return vv[np.minimum(np.searchsorted(cumulative, probabilities, side="left"),len(vv)-1)]


class ParametricHypothesisBank(HypothesisBank):
    """Joint posterior of four families, their shape parameters, β and σ²."""

    def __init__(self, config=None):
        base=HypothesisBank(config)
        self.__dict__.update(base.__dict__)
        self.grid=parameter_grid(self.config)
        self.grid_id=self.grid["grid_id"]
        self.n_nodes=int(self.grid["nodes_per_hypothesis"])
        self.full_node_count=self.n_nodes
        self.design_indices=None
        self.is_design_view=False
        self.fit(np.empty((0,4,self.n_nodes)),np.empty(0))

    def _features(self,F):
        F=np.asarray(F,float)
        if F.ndim==2 and F.shape==(4,self.n_nodes):
            F=F[None,:,:]
        if F.ndim!=3 or F.shape[1:]!=(4,self.n_nodes):
            raise ValueError(f"Expected parameterized features (N,4,{self.n_nodes}); frozen four-feature input is not sufficient")
        if not np.isfinite(F).all() or np.any(F < -1e-12):
            raise ValueError("Parameterized features must be finite and nonnegative")
        return np.maximum(F,0.)

    def fit(self,F,y):
        if getattr(self,"is_design_view",False):
            raise RuntimeError("A compressed design view cannot update scientific evidence")
        F=self._features(F)
        y=np.asarray(y,float).reshape(-1)
        if len(y)!=len(F) or not np.isfinite(y).all():
            raise ValueError("One finite transformed outcome per observed feature tensor is required")
        self.F=F.copy(); self.y=y.copy(); self.n_observations=len(y)
        self.models=[]; self.log_evidence=np.zeros(4)
        self.parameter_log_weights=np.empty((4,self.n_nodes))
        self.parameter_weights=np.empty_like(self.parameter_log_weights)
        for h in range(4):
            x=np.log1p(F[:,h,:]/self.feature_scales[h])
            precision=float(self.P0[0,0])+np.sum(x*x,axis=0)
            V=1./precision
            m=V*(float(self.P0[0,0]*self.m0[0])+np.sum(x*y[:,None],axis=0))
            a=self.a0+len(y)/2
            residual=y[:,None]-x*m[None,:]
            b=self.b0+.5*(np.sum(residual*residual,axis=0)+float(self.P0[0,0])*(m-self.m0[0])**2)
            b=np.maximum(b,np.finfo(float).tiny)
            nu=2*a; slope_scale=np.sqrt(b/a*V)
            log_sign=_logcdf(nu,m/slope_scale)
            logz=(-.5*len(y)*math.log(2*math.pi)+.5*(np.log(V)-math.log(self.V0[0,0]))
                  +self.a0*math.log(self.b0)-a*np.log(b)+gammaln(a)-gammaln(self.a0)
                  +log_sign-self._log_prior_sign)
            self.log_evidence[h]=float(logsumexp(logz)-math.log(self.n_nodes))
            self.parameter_log_weights[h]=logz-logsumexp(logz)
            self.parameter_weights[h]=np.exp(self.parameter_log_weights[h])
            model=dict(m=m,V=V,a=float(a),b=b,nu=float(nu),slope_scale=slope_scale,
                       log_sign=log_sign,log_evidence=logz)
            self._cache_moments(model)
            self.models.append(model)
        self.log_weights=stable_log_normalize(np.log(self.prior)+self.log_evidence)
        self.weights=np.exp(self.log_weights)
        return self

    @staticmethod
    def _cache_moments(model):
        m,s,nu=model["m"],model["slope_scale"],model["nu"]
        lower=-m/s
        ratio=np.exp(_t_logpdf(lower,nu)-model["log_sign"])
        ez=(nu+lower*lower)/(nu-1)*ratio
        ez2=(nu+lower*(nu+lower*lower)*ratio)/(nu-2)
        model["mean_beta"]=m+s*ez
        model["var_beta"]=s*s*np.maximum(ez2-ez*ez,0.)
        a,b,V=model["a"],model["b"],model["V"]
        log_ratio=_logcdf(2*(a-1),m*np.sqrt((a-1)/(b*V)))-model["log_sign"]
        model["mean_sigma2"]=b/(a-1)*np.exp(log_ratio)

    def design_view(self,n_nodes=None):
        """Permuted systematic posterior quadrature; scientific weights stay fixed.

        Only expected-information calculation uses this approximation. Actual
        data updates, prequential scores and held-out checks use the full bank.
        Original Sobol row order has low-bit structure: equally spaced CDF
        midpoints can select a narrow strip of the parameter domain. A fixed,
        outcome-independent per-family permutation breaks that alias before
        forming the posterior CDF. Returned indices always refer to original
        full-bank nodes, so DKL channels and calibration arrays remain aligned.
        """
        if self.is_design_view:
            raise RuntimeError("Construct a design view from the full posterior only")
        M=int(self.grid["config"]["design_nodes_per_hypothesis"] if n_nodes is None else n_nodes)
        if M<1:
            raise ValueError("At least one design node is required")
        view=object.__new__(ParametricHypothesisBank)
        view.__dict__=self.__dict__.copy()
        view.n_nodes=M;view.is_design_view=True
        quantiles=(np.arange(M)+.5)/M
        indices=[];models=[]
        for h,model in enumerate(self.models):
            seed=np.random.SeedSequence([int(self.grid["config"]["prior_seed"]),
                PARAMETER_DESIGN_PERMUTATION_SALT,h])
            permutation=np.random.default_rng(seed).permutation(self.n_nodes)
            cdf=np.cumsum(self.parameter_weights[h,permutation]);cdf[-1]=1.
            positions=np.minimum(np.searchsorted(cdf,quantiles,side="left"),self.n_nodes-1)
            ind=permutation[positions]
            indices.append(ind)
            models.append({key:(val[ind].copy() if isinstance(val,np.ndarray) and val.shape==(self.n_nodes,) else val)
                           for key,val in model.items()})
        view.design_indices=np.stack(indices)
        view.design_method=PARAMETER_DESIGN_METHOD
        view.design_permutation_salt=PARAMETER_DESIGN_PERMUTATION_SALT
        view.models=models
        view.parameter_weights=np.full((4,M),1./M)
        view.parameter_log_weights=np.full((4,M),-math.log(M))
        view.F=None
        view.full_parameter_ess=1./np.sum(self.parameter_weights**2,axis=1)
        return view

    def predict(self,F):
        F=self._features(F)
        means=np.zeros((len(F),4)); variances=means.copy()
        for h,model in enumerate(self.models):
            x=np.log1p(F[:,h,:]/self.feature_scales[h])
            mu=x*model["mean_beta"][None,:]
            var=x*x*model["var_beta"][None,:]+model["mean_sigma2"][None,:]
            w=self.parameter_weights[h]
            means[:,h]=mu@w
            variances[:,h]=np.maximum((var+mu*mu)@w-means[:,h]**2,0.)
        return means,np.sqrt(variances)

    def _log_predictive_many(self,F,values,*,sampled_h=None,sampled_node_indices=None):
        """Integrated family densities, optionally retaining generating-node densities.

        A node density conditions only on structural theta. Positive calibration
        slope and discrepancy variance remain analytically marginalized. Keeping
        the generating-node entries while forming the family mixtures avoids a
        second predictive-density pass for structural-parameter information.
        """
        F=self._features(F);values=np.asarray(values,float)
        if values.ndim!=2 or values.shape[0]!=len(F) or not np.isfinite(values).all():
            raise ValueError("Predictive outcome grid must have shape(N,S) and finite values")
        retain_nodes=sampled_h is not None or sampled_node_indices is not None
        node_logp=None
        if retain_nodes:
            if (not isinstance(sampled_h,(int,np.integer)) or not 0<=sampled_h<4
                    or sampled_node_indices is None):
                raise ValueError("Specify one generating hypothesis and its structural-node indices")
            sampled_node_indices=np.asarray(sampled_node_indices)
            if (sampled_node_indices.shape!=(values.shape[1],)
                    or sampled_node_indices.dtype.kind not in "iu"
                    or np.any(sampled_node_indices<0) or np.any(sampled_node_indices>=self.n_nodes)):
                raise ValueError("One valid integer structural-node index is required per predictive sample")
            node_logp=np.empty_like(values)
        result=np.empty((len(F),4,values.shape[1]))
        block=max(1,250000//max(1,self.n_nodes*values.shape[1]))
        for h,model in enumerate(self.models):
            m,V,b,a,nu=(model[k] for k in ["m","V","b","a","nu"])
            slope_var=b/a*V
            for start in range(0,len(F),block):
                end=min(start+block,len(F))
                x=np.log1p(F[start:end,h,:]/self.feature_scales[h])
                mu=x*m[None,:]
                scale2=b[None,:]/a*(1+x*x*V[None,:])
                covariance=b[None,:]/a*x*V[None,:]
                residual=values[start:end,None,:]-mu[:,:,None]
                normalized2=residual*residual/scale2[:,:,None]
                conditional_mean=m[None,:,None]+covariance[:,:,None]/scale2[:,:,None]*residual
                remaining=np.maximum(slope_var[None,:]-covariance*covariance/scale2,np.finfo(float).tiny)
                conditional_scale=np.sqrt(remaining[:,:,None]*(nu+normalized2)/(nu+1))
                log_sign_y=_logcdf(nu+1,conditional_mean/conditional_scale)
                base=_t_logpdf(residual/np.sqrt(scale2[:,:,None]),nu)-.5*np.log(scale2[:,:,None])
                logp=base+log_sign_y-model["log_sign"][None,:,None]
                result[start:end,h,:]=logsumexp(logp+self.parameter_log_weights[h][None,:,None],axis=1)
                if retain_nodes and h==sampled_h:
                    node_logp[start:end,:]=logp[:,sampled_node_indices,np.arange(values.shape[1])]
        return (result,node_logp) if retain_nodes else result

    def log_predictive(self,F,y):
        F=self._features(F);y=np.asarray(y,float)
        if y.ndim==0:
            y=np.full(len(F),float(y))
        y=y.reshape(-1)
        if len(y)!=len(F):
            raise ValueError("One outcome per candidate is required")
        return self._log_predictive_many(F,y[:,None])[:,:,0]

    def _sample_one_model(self,F,h,n_samples,rng,*,return_nodes=False):
        F=self._features(F);model=self.models[h]
        ind=rng.choice(self.n_nodes,size=int(n_samples),p=self.parameter_weights[h])
        m=model["m"][ind];s=model["slope_scale"][ind]
        survival=np.maximum(rng.random(n_samples),np.finfo(float).eps)*np.exp(model["log_sign"][ind])
        z=-stdtrit(model["nu"],np.maximum(survival,np.finfo(float).tiny))
        beta=m+s*z
        noise=np.sqrt(model["b"][ind]/model["a"]*(model["nu"]+z*z)/(model["nu"]+1))*rng.standard_t(model["nu"]+1,size=n_samples)
        x=np.log1p(F[:,h,ind]/self.feature_scales[h])
        values=x*beta[None,:]+noise[None,:]
        return (values,ind) if return_nodes else values

    def predictive_samples(self,F,n_samples=256,rng=None):
        F=self._features(F)
        rng=np.random.default_rng(0) if rng is None else rng
        if int(n_samples)<1:
            raise ValueError("n_samples must be positive")
        return np.stack([self._sample_one_model(F,h,int(n_samples),rng) for h in range(4)],axis=1)

    def _parameter_entropies(self):
        """Finite structural support entropy; repeated representatives are one state."""
        result=[]
        for h in range(4):
            weights=self.parameter_weights[h]
            if self.is_design_view and self.design_indices is not None:
                _,inverse=np.unique(self.design_indices[h],return_inverse=True)
                weights=np.bincount(inverse,weights=weights)
            result.append(categorical_entropy(weights))
        return np.asarray(result,float)

    def information_gain(self,F,rng=None,n_samples=None,focus=None,design_weights=None,
                         return_details=False,parameter_information_weight=None):
        """Estimate identity information plus weighted structural-parameter information.

        The V7 design criterion is I_q(H;Y) + lambda sum_h q_h I(theta_h;Y|H=h).
        Structural uncertainty is a finite posterior quadrature approximation;
        beta and sigma-squared are nuisance quantities integrated in every node
        density, not counted as additional targets of information gain.

        Existing information_nats/contribution fields remain hypothesis-only.
        New combined fields carry the criterion used for V7 acquisition. Raw
        per-hypothesis terms can be negative from Monte Carlo error; each summed
        information component is clipped to its own entropy bound and the
        clipping adjustments are reported. With lambda=0, structural components
        are zero and the V6 random stream and hypothesis-only score are retained.
        """
        F=self._features(F)
        if focus not in (None,"global"):
            raise ValueError("Only global epsilon-mixture hypothesis information is supported")
        if parameter_information_weight is None:
            parameter_information_weight=self.config.get("search",{}).get("parameter_information_weight",0.)
        try:
            parameter_information_weight=float(parameter_information_weight)
        except (TypeError,ValueError,OverflowError) as exc:
            raise ValueError("parameter_information_weight must be finite and nonnegative") from exc
        if not np.isfinite(parameter_information_weight) or parameter_information_weight<0:
            raise ValueError("parameter_information_weight must be finite and nonnegative")
        learn_parameters=parameter_information_weight>0
        rng=np.random.default_rng(0) if rng is None else rng
        samples=int(self.inference["information_samples"] if n_samples is None else n_samples)
        if samples<4:
            raise ValueError("Use at least four predictive samples")
        weights=_probability_vector(self.weights if design_weights is None else design_weights,4)
        logweights=np.full(4,-np.inf);positive=weights>0
        logweights[positive]=np.log(weights[positive]);logweights=stable_log_normalize(logweights)
        weights=np.exp(logweights);upper=categorical_entropy(weights)
        parameter_entropies=self._parameter_entropies()
        parameter_upper=float(weights@parameter_entropies)
        counts=_stratified_sample_counts(weights,samples)
        contributions=np.zeros((len(F),4));used=0
        parameter_information_by_h=np.zeros((len(F),4))
        if len(F) and (upper>1e-14 or (learn_parameters and parameter_upper>1e-14)):
            seeds=rng.integers(0,np.iinfo(np.int64).max,size=4)
            for h,count in enumerate(counts):
                if count==0:
                    continue
                local_rng=np.random.default_rng(int(seeds[h]))
                if learn_parameters:
                    values,node_indices=self._sample_one_model(F,h,int(count),local_rng,return_nodes=True)
                    logp,node_logp=self._log_predictive_many(
                        F,values,sampled_h=h,sampled_node_indices=node_indices)
                    if parameter_entropies[h]>1e-14:
                        parameter_information_by_h[:,h]=np.mean(node_logp-logp[:,h,:],axis=1)
                else:
                    values=self._sample_one_model(F,h,int(count),local_rng)
                    logp=self._log_predictive_many(F,values)
                mixture=logsumexp(logp+logweights[None,:,None],axis=1)
                contributions[:,h]=weights[h]*np.mean(logp[:,h,:]-mixture,axis=1)
            used=int(counts.sum())
        raw=contributions.sum(1);result=np.clip(raw,0.,upper)
        result[np.abs(result)<1e-12]=0.
        parameter_contributions=parameter_information_by_h*weights[None,:]
        parameter_raw=parameter_contributions.sum(1)
        parameter_result=np.clip(parameter_raw,0.,parameter_upper)
        parameter_result[np.abs(parameter_result)<1e-12]=0.
        combined=result+parameter_information_weight*parameter_result
        combined_raw=raw+parameter_information_weight*parameter_raw
        combined_upper=upper+parameter_information_weight*parameter_upper
        if (not np.isfinite(result).all() or not np.isfinite(contributions).all()
                or not np.isfinite(parameter_information_by_h).all()
                or not np.isfinite(combined).all() or not np.isfinite(combined_raw).all()
                or not np.isfinite(combined_upper)):
            raise FloatingPointError("Nonfinite parameter-marginal information estimate")
        if not return_details:
            return combined
        return {"information_nats":result,"raw_information_nats":raw,
                "per_hypothesis_contributions_nats":contributions,"clipping_delta_nats":result-raw,
                "parameter_information_nats":parameter_result,
                "raw_parameter_information_nats":parameter_raw,
                "per_hypothesis_parameter_information_nats":parameter_information_by_h,
                "per_hypothesis_parameter_contributions_nats":parameter_contributions,
                "parameter_clipping_delta_nats":parameter_result-parameter_raw,
                "combined_information_nats":combined,"raw_combined_information_nats":combined_raw,
                "per_hypothesis_combined_contributions_nats":contributions+parameter_information_weight*parameter_contributions,
                "combined_clipping_delta_nats":combined-combined_raw,
                "parameter_information_weight":parameter_information_weight,
                "parameter_information_evaluated":bool(learn_parameters),
                "per_hypothesis_parameter_entropy_nats":parameter_entropies.tolist(),
                "parameter_entropy_nats":parameter_upper,
                "joint_entropy_nats":float(upper+parameter_upper),
                "combined_information_upper_bound_nats":float(combined_upper),
                "parameter_information_target":"Structural theta only; positive calibration slope and discrepancy variance analytically integrated",
                "parameter_contribution_note":"Raw q-weighted Monte Carlo terms; sum plus parameter_clipping_delta_nats equals parameter_information_nats",
                "design_weights":weights.tolist(),"scientific_weights":self.weights.tolist(),
                "design_entropy_nats":float(upper),"scientific_entropy_nats":categorical_entropy(self.weights),
                "sample_counts":(counts if used else np.zeros_like(counts)).tolist(),
                "n_samples_requested":samples,"n_samples_used":used,
                "objective":"Hypothesis identity information plus lambda times q-weighted within-hypothesis structural-parameter information; scientific p unchanged",
                "conditioning":"Conditional on electrical functionals at parameter nodes; average over DKL forecasts outside",
                "parameter_grid_id":self.grid_id,"parameter_nodes_used":self.n_nodes,
                "parameter_nodes_full":self.full_node_count,"parameter_design_compression":self.is_design_view,
                "parameter_integration":"Fixed-seed permuted systematic equal-weight posterior representatives" if self.is_design_view else "Complete prior-grid posterior mixture",
                "parameter_design_method":self.design_method if self.is_design_view else "full_prior_grid",
                "parameter_design_permutation_salt":self.design_permutation_salt if self.is_design_view else None,
                "parameter_design_indices":self.design_indices.tolist() if self.is_design_view else None}

    def predictive_check(self,F,y,*,n_samples=512,rng=None,level=.90):
        F=self._features(F);y=np.asarray(y,float).reshape(-1)
        if len(y)!=len(F):
            raise ValueError("Held-out features/outcomes must align")
        mean,std=self.predict(F);draws=self.predictive_samples(F,n_samples=n_samples,rng=rng)
        lower,upper=np.quantile(draws,[(1-level)/2,(1+level)/2],axis=2)
        scores=self.log_predictive(F,y)
        return {name:{"n":len(y),"mean_log_predictive_density":float(np.mean(scores[:,h])) if len(y) else None,
                      "rmse_transformed_damage":float(np.sqrt(np.mean((y-mean[:,h])**2))) if len(y) else None,
                      "predictive_interval_level":level,
                      "predictive_interval_coverage":float(np.mean((y>=lower[:,h])&(y<=upper[:,h]))) if len(y) else None,
                      "mean_predictive_probability_below_zero":float(np.mean(draws[:,h,:]<0)) if len(y) else None,
                      "interpretation":"Theta-marginal held-out checks; no held-out outcome updates the posterior"}
                for h,name in enumerate(self.names)}

    def _slope_quantile(self,h,q):
        model=self.models[h];w=self.parameter_weights[h]
        def cdf(value):
            survival=np.exp(_logcdf(model["nu"],(model["m"]-value)/model["slope_scale"])-model["log_sign"])
            return float(np.clip(1-w@survival,0.,1.))
        upper=float(np.max(model["m"]+model["slope_scale"]*(-stdtrit(model["nu"],.001*np.exp(model["log_sign"])))))
        upper=max(upper,1.)
        while cdf(upper)<q:
            upper*=2
        return float(brentq(lambda value:cdf(value)-q,0.,upper,xtol=1e-10))

    def _variance_interval(self,h,n_samples=8192):
        """Reproducible MC quantiles of the exact theta-mixture variance law.

        Draw positive beta from its truncated Student marginal, then variance
        from its inverse-gamma conditional on beta. A plain IG(a,b) quantile
        would incorrectly ignore the positive-slope conditioning.
        """
        rng=np.random.default_rng(872340+h)
        model=self.models[h]
        ind=rng.choice(self.n_nodes,size=int(n_samples),p=self.parameter_weights[h])
        survival=np.maximum(rng.random(n_samples),np.finfo(float).eps)*np.exp(model["log_sign"][ind])
        z=-stdtrit(model["nu"],np.maximum(survival,np.finfo(float).tiny))
        delta=model["slope_scale"][ind]*z
        scale=model["b"][ind]+delta*delta/(2*model["V"][ind])
        draws=scale/rng.gamma(model["a"]+.5,size=n_samples)
        return np.quantile(draws,[.025,.975]).tolist()

    def snapshot(self,design_epsilon=None):
        if self.is_design_view:
            raise RuntimeError("Save scientific snapshots from the full bank, not a compressed design view")
        summaries=[];any_warning=False
        boundary=float(self.grid["config"]["boundary_fraction"])
        for h,name in enumerate(self.names):
            model=self.models[h];w=self.parameter_weights[h];p=self.grid["parameters"][name]
            ess=float(1/np.sum(w*w));warning=ess/max(1,self.n_nodes)<float(self.grid["config"]["minimum_ess_fraction"])
            any_warning|=warning;parameters=[]
            for j,spec in enumerate(p["prior_specs"]):
                vals=p["values"][:,j];lo,median,hi=_weighted_quantile(vals,w,[.025,.5,.975])
                unit=p["unit_coordinates"][:,j]
                parameters.append({"name":spec["name"],"mean":float(w@vals),"median":float(median),
                                   "credible_interval_95":[float(lo),float(hi)],"prior_bounds":spec["bounds"],
                                   "unit":spec["unit"],"prior_distribution":spec["distribution"],
                                   "boundary_mass":float(w[(unit<boundary)|(unit>1-boundary)].sum())})
            centered=p["values"]-w@p["values"]
            covariance=(centered*w[:,None]).T@centered
            summaries.append({"hypothesis":name,"mean_intercept":0.,
                              "mean_positive_slope":float(w@model["mean_beta"]),
                              "positive_slope_95pct_interval":[self._slope_quantile(h,.025),self._slope_quantile(h,.975)],
                              "mean_discrepancy_variance":float(w@model["mean_sigma2"]),
                              "discrepancy_variance_95pct_interval":self._variance_interval(h),
                              "discrepancy_variance_interval_method":"8192 deterministic-seed conditional posterior mixture draws; Monte Carlo quantiles",
                              "calibration_summary":"Mixture over structural parameters; not a single NIG distribution",
                              "functional_parameters":parameters,"parameter_covariance":covariance.tolist(),
                              "parameter_ess":ess,"parameter_ess_fraction":ess/self.n_nodes,
                              "parameter_max_weight":float(w.max()),"grid_resolution_warning":bool(warning)})
        if design_epsilon is None:
            design_epsilon=self.config.get("search",{}).get("design_epsilon",.2)
        design=self.design_weights(design_epsilon);entropy=categorical_entropy(self.weights)
        resolved=self.n_observations>=2 and float(np.ptp(self.y))>1e-8
        return {"names":list(self.names),"n_observations":self.n_observations,"weights":self.weights.tolist(),
                "scientific_weights":self.weights.tolist(),"design_weights":design.tolist(),
                "design_epsilon":float(design_epsilon),"design_weight_formula":"(1-epsilon)*scientific_weights + epsilon/K",
                "design_weights_role":"Acquisition attention only; never scientific evidence or parameter weighting",
                "log_evidence":self.log_evidence.tolist(),"model_prior":self.prior.tolist(),
                "feature_scales":self.feature_scales.tolist(),"entropy_nats":entropy,"scientific_entropy_nats":entropy,
                "design_entropy_nats":categorical_entropy(design),"positive_slope":True,"zero_intercept":True,
                "feature_transform":"log1p","response":"gross_observation_mAh",
                "calibration":"Structural parameter posterior plus positive log-space slope and discrepancy variance",
                "likelihood":self.inference["likelihood"],
                "inference":"Sobol prior quadrature of exact positive-slope NIG conditional evidence and predictive densities",
                "parameter_grid_id":self.grid_id,"parameter_nodes_per_hypothesis":self.n_nodes,
                "parameter_design_method":PARAMETER_DESIGN_METHOD,
                "parameter_design_permutation_salt":PARAMETER_DESIGN_PERMUTATION_SALT,
                "parameter_inference_method":"Finite prior quadrature approximation; no continuous-parameter exactness claimed",
                "parameter_grid_resolution_warning":bool(any_warning),"models":summaries,
                "outcome_variation_resolved":resolved,
                "scientific_conclusion":"Relative support within parameterized functional families; inspect held-out adequacy and parameter-grid diagnostics" if resolved else "Unresolved: insufficient observed outcome variation"}


# V7 implementation: parametric-02
from __future__ import annotations

def joint_information_checks(config):
    """Small synthetic V7 acquisition checks; no simulator or network calls.

    Every family has the same calibrated predictive mixture. A collapsed
    design distribution therefore has no hypothesis identity to resolve, but
    a candidate can still distinguish structural nodes within its one family.
    Identical node predictions and a singleton design view provide zero-gain
    controls despite their nonzero calibration/noise uncertainty.
    """
    cfg=copy.deepcopy(config)
    cfg.setdefault("functional_parameters",{})["nodes_per_hypothesis"]=8
    bank=ParametricHypothesisBank(cfg)
    scales=bank.feature_scales[None,:,None]
    x=np.linspace(.05,1.1,32)
    training=np.broadcast_to(np.expm1(x[:,None,None])*scales,(len(x),4,8)).copy()
    bank.fit(training,1.2*x)
    candidate=np.broadcast_to(np.expm1(np.linspace(.1,1.2,8)[None,None,:])*scales,(1,4,8)).copy()
    original_family=bank.weights.copy();original_nodes=bank.parameter_weights.copy()
    collapsed=np.array([0.,0.,0.,1.])
    separate=bank.information_gain(candidate,rng=np.random.default_rng(72461),n_samples=256,
        design_weights=collapsed,parameter_information_weight=.25,return_details=True)
    identical=np.broadcast_to(np.expm1(.6)*scales,(1,4,8)).copy()
    zero=bank.information_gain(identical,rng=np.random.default_rng(72462),n_samples=128,
        design_weights=collapsed,parameter_information_weight=.25,return_details=True)
    singleton=bank.design_view(1)
    single_features=np.stack([candidate[:,h,singleton.design_indices[h]] for h in range(4)],axis=1)
    one=singleton.information_gain(single_features,rng=np.random.default_rng(72463),n_samples=64,
        design_weights=collapsed,parameter_information_weight=.25,return_details=True)
    checks={
        "collapsed_hypothesis_retains_parameter_information":bool(
            separate["information_nats"][0]==0 and separate["parameter_information_nats"][0]>.01),
        "identical_nodes_have_zero_parameter_information":bool(zero["parameter_information_nats"][0]==0),
        "singleton_theta_has_zero_parameter_information":bool(one["parameter_information_nats"][0]==0),
        "scientific_family_and_parameter_weights_unchanged":bool(
            np.array_equal(bank.weights,original_family) and np.array_equal(bank.parameter_weights,original_nodes)),
    }
    return {"synthetic_only":True,"physical_solver_calls":0,"checks":checks,
            "hypothesis_information_nats":float(separate["information_nats"][0]),
            "parameter_information_nats":float(separate["parameter_information_nats"][0]),
            "combined_information_nats":float(separate["combined_information_nats"][0]),
            "identical_node_parameter_information_nats":float(zero["parameter_information_nats"][0]),
            "singleton_parameter_information_nats":float(one["parameter_information_nats"][0]),
            "passed":bool(all(checks.values()))}


def parameter_learning_checks(config):
    """Fast, deterministic planted-law checks using electrical traces only.

    These establish that thresholds and relaxation parameters actually update
    and recover a declared neighborhood. They are not physical battery data.
    """
    cfg=copy.deepcopy(config)
    cfg.setdefault("functional_parameters",{})["nodes_per_hypothesis"]=128
    bank=ParametricHypothesisBank(cfg);grid=bank.grid
    features=[]
    for voltage in (3.55,3.75,3.95,4.15):
        for width in (30.,90.,240.,540.):
            t=np.array([0.,width,width,600.])
            trace={"t_s":t,"V_V":np.array([voltage,voltage,3.5,3.5]),
                   "I_A":np.array([-12.,-12.,-2.,-2.])}
            features.append(functional_parameter_features(trace,cfg,600.))
    # Add varied charge exposures to distinguish a gate from simple amplitude.
    for current in (2.,4.,6.,8.,10.,12.,14.):
        trace={"t_s":np.array([0.,600.]),"V_V":np.array([3.9,3.9]),"I_A":np.array([-current,-current])}
        features.append(functional_parameter_features(trace,cfg,600.))
    F=np.asarray(features)
    result={"synthetic_only":True,"physical_solver_calls":0,"nodes":128,"checks":{}}
    for h,name,target in [(2,"charge_gated",np.array([.65])),(3,"memory",np.array([3.75,90.]))]:
        values=grid["parameters"][name]["values"]
        distance=((values[:,0]-target[0])/.4)**2
        if h==3:
            distance+=np.log(values[:,1]/target[1])**2
        truth=int(np.argmin(distance))
        y=1.2*np.log1p(F[:,h,truth]/bank.feature_scales[h])
        fitted=ParametricHypothesisBank(cfg).fit(F,y)
        w=fitted.parameter_weights[h]
        change=float(np.sum(np.abs(w-1/len(w))))
        # A broad, stated neighborhood; this is a wiring/recovery check, not a precision benchmark.
        neighborhood=np.abs(values[:,0]-values[truth,0])<(.3 if h==2 else .15)
        if h==3:
            neighborhood &= np.abs(np.log(values[:,1]/values[truth,1]))<np.log(4.)
        prior_mass=float(np.mean(neighborhood));posterior_mass=float(w[neighborhood].sum())
        mean=np.sum(values*w[:,None],axis=0)
        passed=change>.1 and posterior_mass>prior_mass
        result["checks"][name]={"passed":bool(passed),"truth":values[truth].tolist(),"posterior_mean":mean.tolist(),
                                 "posterior_L1_change":change,"prior_neighborhood_mass":prior_mass,
                                 "posterior_neighborhood_mass":posterior_mass,
                                 "criterion":"Posterior L1 change >0.1 and greater mass in declared truth neighborhood than prior"}
        if not passed:
            raise AssertionError(f"Parameter-learning synthetic check failed for {name}: {result['checks'][name]}")
    result["passed"]=True
    return result


# V7 implementation: parameter_io-01
"""Compressed, hash-verified parameter features and posterior node weights."""
from __future__ import annotations
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import numpy as np



def parameters_enabled(config):
    return bool(config.get("functional_parameters", {}).get("enabled", False))


def _inside(run_dir, relative):
    root = Path(run_dir).resolve()
    path = (root / str(relative)).resolve()
    if path == root or root not in path.parents:
        raise ValueError("Parameter sidecar must stay within its run directory")
    return path


@lru_cache(maxsize=512)
def _read_tensor(path, expected_sha, grid_id, node_count, stat_signature):
    p = Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Parameter feature checksum mismatch: " + p.name)
    with np.load(p, allow_pickle=False) as data:
        if str(data["grid_id"].item()) != grid_id:
            raise ValueError("Parameter features belong to another prior grid")
        tensor = np.asarray(data["features"], dtype=float)
    if tensor.shape != (4, int(node_count)) or np.any(~np.isfinite(tensor)) or np.any(tensor < 0):
        raise ValueError("Invalid parameter-dependent electrical feature tensor")
    tensor.setflags(write=False)
    return tensor


def load_parameter_features(record, run_dir, config):
    """Load observed functionals for all prior nodes, without damage labels."""
    grid = parameter_grid(config)
    if record.get("functional_parameter_grid_id") != grid["grid_id"]:
        raise ValueError("Observed functional parameters do not match this prior grid")
    if "parameter_features" in record:
        tensor = np.asarray(record["parameter_features"], float)
        if tensor.shape != (4, grid["nodes_per_hypothesis"]) or np.any(~np.isfinite(tensor)) or np.any(tensor < 0):
            raise ValueError("Invalid in-memory functional parameter tensor")
        return tensor
    relative, checksum = record.get("parameter_feature_path"), record.get("parameter_feature_sha256")
    if not relative or not checksum:
        raise ValueError("Eligible V7 observation lacks its parameter-feature sidecar")
    path = _inside(run_dir, relative)
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _read_tensor(str(path), checksum, grid["grid_id"], grid["nodes_per_hypothesis"], signature)


def persist_parameter_features(record, trace, run_dir, config):
    """Write one physical observation's tensor before appending its JSON row."""
    if not parameters_enabled(config) or not record.get("eligible_damage"):
        return
    if record.get("parameter_feature_path"):
        load_parameter_features(record, run_dir, config)
        return
    if not trace:
        relative = record.get("trace_path")
        if not relative:
            raise ValueError("Parameter inference requires the realized voltage/current trace")
        with np.load(_inside(run_dir, relative), allow_pickle=False) as data:
            trace = {key: data[key] for key in data.files}
    grid = parameter_grid(config)
    tensor = functional_parameter_features(trace, config, observation_time_s=record["observation_time_s"])
    if tensor.shape != (4, grid["nodes_per_hypothesis"]) or np.any(~np.isfinite(tensor)) or np.any(tensor < 0):
        raise ValueError("Invalid functional parameter tensor")
    physical_id = str(record.get("physical_observation_id", record["candidate_id"]))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", physical_id):
        physical_id = hashlib.sha256(physical_id.encode()).hexdigest()
    relative = "parameter_features/" + physical_id + ".npz"
    path = _inside(run_dir, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, features=tensor, grid_id=np.asarray(grid["grid_id"]),
                            observation_time_s=float(record["observation_time_s"]))
    temp.replace(path)
    record.update(parameter_feature_path=relative,
                  parameter_feature_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  functional_parameter_grid_id=grid["grid_id"], parameter_feature_shape=list(tensor.shape),
                  parameter_feature_source="realized prescheduled electrical prefix; full prior grid")


def training_records_with_parameters(records, run_dir, config):
    """Temporary DKL input copies; tensors are never serialized in JSON rows."""
    if not parameters_enabled(config):
        return records
    out = []
    for record in records:
        value = dict(record)
        if value.get("eligible_damage"):
            value["parameter_features"] = load_parameter_features(value, run_dir, config)
            value["parameter_grid_id"] = value["functional_parameter_grid_id"]
        out.append(value)
    return out


def persist_posterior_weights(snapshot, run_dir):
    raw = snapshot.pop("_parameter_weights", None)
    if raw is None:
        return snapshot
    weights = np.asarray(raw, float)
    if weights.ndim != 2 or weights.shape[0] != 4 or np.any(weights < 0) or not np.allclose(weights.sum(1), 1):
        raise ValueError("Invalid parameter posterior weights")
    campaign = str(snapshot["campaign"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", campaign):
        raise ValueError("Unsafe campaign identity")
    suffix = "prior" if int(snapshot["round"]) < 0 else f"round{int(snapshot['round']):04d}"
    relative = f"parameter_posteriors/{campaign}_{suffix}.npz"
    path = _inside(run_dir, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, weights=weights, grid_id=np.asarray(snapshot["functional_parameter_grid_id"]))
    temp.replace(path)
    snapshot["parameter_posterior_path"] = relative
    snapshot["parameter_posterior_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def verify_parameter_sidecars(run_dir, records, history, config):
    if not parameters_enabled(config):
        return
    # A same-process resume must re-read durable bytes, even if a previous
    # fitting step populated the cache. Stat signatures also protect live fits.
    _read_tensor.cache_clear()
    seen = set()
    for record in records:
        if record.get("eligible_damage") and record.get("parameter_feature_path") not in seen:
            load_parameter_features(record, run_dir, config)
            seen.add(record.get("parameter_feature_path"))
    grid = parameter_grid(config)
    for snapshot in history:
        relative = snapshot.get("parameter_posterior_path")
        if not relative:
            raise ValueError("V7 parameter history lacks its saved posterior weights")
        path = _inside(run_dir, relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot.get("parameter_posterior_sha256"):
            raise ValueError("Parameter posterior checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            if str(data["grid_id"].item()) != grid["grid_id"]:
                raise ValueError("Parameter posterior belongs to a different prior grid")
            weights = np.asarray(data["weights"], float)
        if weights.shape != (4, grid["nodes_per_hypothesis"]) or np.any(weights < 0) or not np.allclose(weights.sum(1), 1):
            raise ValueError("Invalid resumed parameter posterior weights")


# V7 implementation: physics-01
"""State-continuous PyBaMM evaluator for fixed mixed-control grammar searches.

Current commands follow PyBaMM's convention: negative current charges the cell.
SOC here is an explicitly calibrated negative-electrode stored-charge proxy.
The default physics profile measures plating; it does not simulate every ageing
mechanism. A solver failure is retained as a status, never invented damage.
Every candidate is a prescribed diagnostic probe: target SOC is recorded but is
not a stopping event. Only a completed, admissible observation enters inference.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid





PHYSICS_DEFAULTS = {
    "model": "DFN",
    "parameter_set": "OKane2022",
    "initial_soc": 0.2,
    "target_soc": 0.8,
    "temperature_K": 298.15,
    "period_s": 5.0,
    "rtol": 1e-6,
    "atol": 1e-8,
    "mesh_points": 16,
    "upper_voltage_cutoff_V": 4.21,
    "lower_voltage_cutoff_V": 2.5,
    "diagnostic_current_A": 30.0,
    "diagnostic_voltage_V": [3.4, 4.2],
}
_CONCENTRATION = "Negative electrode volume-averaged concentration [mol.m-3]"
_TARGET_EVENT = "Target stored SOC"


def _scalar_series(solution, name):
    values = np.asarray(solution[name].entries, dtype=float).squeeze()
    if values.ndim == 0:
        return np.repeat(float(values), len(solution.t))
    if values.shape != (len(solution.t),):
        raise ValueError(f"Unexpected shape for {name}: {values.shape}")
    return values


def _resolve_variable(model, names, required=True):
    for name in names:
        if name in model.variables:
            return name
    if required:
        raise KeyError(f"PyBaMM model lacks required variable from {names}")
    return None


def _command_value(segment, grammar, tau, pybamm_module=None):
    """Evaluate the exact grammar; accepts numerical or PyBaMM symbolic time."""
    a = [float(x) for x in segment["coeff"]]
    symbolic = pybamm_module is not None and isinstance(tau, pybamm_module.Symbol)
    constant=(a[0]==a[1] and all(value==0. for value in a[2:])) if grammar=="fourier" else all(value==a[0] for value in a)
    if constant:
        return a[0]+0*tau
    if grammar == "hold":
        return a[0] + 0 * tau
    if grammar == "ramp":
        return a[0] + (a[1] - a[0]) * tau
    if grammar == "lagrange":
        degree = len(a) - 1
        nodes = (1 - np.cos(np.arange(degree + 1) * np.pi / degree)) / 2
        out = 0 * tau
        for j, value in enumerate(a):
            basis = 1.0
            for k, node in enumerate(nodes):
                if k != j:
                    basis *= (tau - float(node)) / float(nodes[j] - node)
            out += value * basis
        return out
    if grammar == "fourier":
        phase_start,phase_end=phase(segment)
        tau=phase_start+(phase_end-phase_start)*tau
        sin = pybamm_module.sin if symbolic else np.sin
        cos = pybamm_module.cos if symbolic else np.cos
        out = a[0] + (a[1] - a[0]) * tau
        for k in range(1, (len(a) - 2) // 2 + 1):
            out += a[2 * k] * sin(2 * np.pi * k * tau)
            out += a[2 * k + 1] * (cos(2 * np.pi * k * tau) - 1)
        return out
    raise ValueError(f"Unknown fixed grammar: {grammar}")


def build_physics(config):
    """Create physical metadata and calibrate the initial and target SOC states.

    The returned context contains only reusable settings/calibration; each new
    candidate starts from the same fresh-cell state. Within a candidate,
    `starting_solution` transfers the complete model state between segments.
    """
    os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    import pybamm

    pybamm.set_logging_level("ERROR")
    settings = dict(PHYSICS_DEFAULTS)
    settings.update(config.get("physics", config))
    if not 0 <= settings["initial_soc"] < settings["target_soc"] <= 1:
        raise ValueError("Require 0 <= initial_soc < target_soc <= 1.")
    if settings["model"] != "DFN":
        raise ValueError("This notebook's validated physics profile is DFN.")
    options = {
        "thermal": "isothermal",
        "lithium plating": "partially reversible",
        "SEI": "constant",
        "SEI on cracks": "false",
        "particle mechanics": "none",
        "loss of active material": "none",
        "SEI porosity change": "false",
        "lithium plating porosity change": "false",
    }
    model = pybamm.lithium_ion.DFN(options=options)
    parameters = pybamm.ParameterValues(settings["parameter_set"])
    parameters.update({
        "Ambient temperature [K]": settings["temperature_K"],
        "Initial temperature [K]": settings["temperature_K"],
        "Upper voltage cut-off [V]": settings["upper_voltage_cutoff_V"],
        "Lower voltage cut-off [V]": settings["lower_voltage_cutoff_V"],
    })
    n = int(settings["mesh_points"])
    sv = pybamm.standard_spatial_vars
    var_pts = {sv.x_n: n, sv.x_s: n, sv.x_p: n, sv.r_n: n, sv.r_p: n}

    def make_model():
        return pybamm.lithium_ion.DFN(options=options)

    def make_solver():
        return pybamm.IDAKLUSolver(rtol=settings["rtol"], atol=settings["atol"])

    def simulation(experiment):
        return pybamm.Simulation(
            make_model(), parameter_values=parameters.copy(), experiment=experiment,
            solver=make_solver(), var_pts=var_pts,
        )

    start = time.perf_counter()
    calibration = {}
    for label, soc in (("initial", settings["initial_soc"]), ("target", settings["target_soc"])):
        experiment = pybamm.Experiment([pybamm.step.current(0.0, duration=1.0, period=1.0)])
        sol = simulation(experiment).solve(initial_soc=soc, calc_esoh=False)
        calibration[label + "_concentration_mol_m3"] = float(_scalar_series(sol, _CONCENTRATION)[0])
        calibration[label + "_ocv_V"] = float(_scalar_series(sol, "Voltage [V]")[0])
    c0 = calibration["initial_concentration_mol_m3"]
    ct = calibration["target_concentration_mol_m3"]
    if ct <= c0:
        raise RuntimeError("Stored-charge calibration is not increasing.")
    calibration.update({
        "initial_soc": settings["initial_soc"], "target_soc": settings["target_soc"],
        "soc_definition": "Linear calibrated negative-electrode volume-average concentration; fresh-cell references at initial_soc and target_soc.",
        "wall_s": time.perf_counter() - start, "simulator_calls": 2,
    })
    names = {
        "metal": _resolve_variable(model, ["Negative lithium plating concentration [mol.m-3]", "Negative electrode lithium plating concentration [mol.m-3]", "Lithium plating concentration [mol.m-3]"]),
        "dead": _resolve_variable(model, ["Negative dead lithium concentration [mol.m-3]", "Negative electrode dead lithium concentration [mol.m-3]", "Dead lithium concentration [mol.m-3]"]),
        "flux": _resolve_variable(model, ["Negative electrode lithium plating volumetric interfacial current density [A.m-3]", "Lithium plating volumetric interfacial current density [A.m-3]"]),
    }
    optional = {
        "negative_surface_potential_V": ["Negative electrode surface potential difference [V]"],
        "temperature_K": ["Volume-averaged cell temperature [K]", "X-averaged cell temperature [K]"],
        "sei_capacity_loss_Ah": ["Loss of capacity to negative SEI [A.h]"],
        "total_lithium_lost_mol": ["Total lithium lost [mol]"],
    }
    optional = {key: _resolve_variable(model, candidates, False) for key, candidates in optional.items()}
    mechanisms = {
        "plating": "partially reversible; local net deposition, active metallic inventory, and dead lithium retained",
        "SEI": "constant initial SEI; growth disabled",
        "particle_cracking": "disabled", "loss_of_active_material": "disabled",
        "porosity_change": "disabled", "thermal": "isothermal; fixed temperature, no thermal control",
        "optional_variables": optional, "pybamm_options": dict(model.options),
        "damage_scope": "Plating-related simulation metrics; no cycle-life prediction or universal abuse/damage model.",
    }
    return SimpleNamespace(
        pybamm=pybamm, settings=settings, calibration=calibration, mechanisms=mechanisms,
        config=copy.deepcopy(config), experiment=copy.deepcopy(config.get("experiment",{})),
        parameters=parameters, names=names, optional_names=optional,
        area=float(parameters.evaluate(model.param.L_y * model.param.L_z)),
        faraday=float(parameters.evaluate(model.param.F)),
        c0=c0, ct=ct, make_simulation=simulation,
    )


# V7 implementation: physics-02
from __future__ import annotations

def _extract_chunk(sol, sim, segment, grammar, index, context):
    t = np.asarray(sol.t, dtype=float)
    concentration = _scalar_series(sol, _CONCENTRATION)
    current = _scalar_series(sol, "Current [A]")
    voltage = _scalar_series(sol, "Voltage [V]")
    dx = np.diff(sim.mesh["negative electrode"].edges)

    def spatial(name):
        arr = np.asarray(sol[name].entries, dtype=float)
        if arr.shape != (len(dx), len(t)):
            raise ValueError(f"Unexpected spatial variable shape {name}: {arr.shape}")
        return arr

    metal, dead, flux = [spatial(context.names[key]) for key in ("metal", "dead", "flux")]
    q = context.area * context.faraday / 3.6 * (dx @ metal)
    d = context.area * context.faraday / 3.6 * (dx @ dead)
    gross_rate = context.area / 3.6 * (dx @ np.maximum(-flux, 0.0))
    net_rate = context.area / 3.6 * (dx @ (-flux))
    # Keep the actual event endpoint, not the nearest requested output sample.
    soc = context.settings["initial_soc"] + (
        context.settings["target_soc"] - context.settings["initial_soc"]
    ) * (concentration - context.c0) / (context.ct - context.c0)
    if not np.isfinite(np.stack([t, concentration, current, voltage, q, d, gross_rate, net_rate])).all():
        raise ValueError("Nonfinite physical trace values.")
    local_t = np.maximum(0.0, t - t[0])
    command = np.asarray(_command_value(segment, grammar, local_t / segment["duration_s"]), dtype=float)
    chunk = {
        "t_s": t, "I_A": current, "V_V": voltage, "soc": soc,
        "concentration_mol_m3": concentration, "command": command,
        "mode": np.full(len(t), 0 if segment["mode"] == "I" else 1, dtype=np.int8),
        "segment_index": np.full(len(t), index, dtype=np.int16),
        "plated_mAh": q, "dead_mAh": d,
        "gross_rate_mAh_s": gross_rate, "net_rate_mAh_s": net_rate,
        "local_plating_peak_mol_m3": np.max(metal, axis=0),
    }
    for key, name in context.optional_names.items():
        if name is None:
            continue
        values = np.asarray(sol[name].entries, dtype=float)
        if values.ndim == 1 and len(values) == len(t):
            chunk[key] = values
        elif values.size == 1:
            chunk[key] = np.repeat(float(values.ravel()[0]), len(t))
        elif values.shape[-1] == len(t):
            # Minimum spatial potential is the conservative diagnostic.
            chunk[key] = np.min(values.reshape(-1, len(t)), axis=0)
    return chunk


def _readout_tolerance_s(duration):
    """Numerical endpoint tolerance; never a physical extension of a probe."""
    return max(1e-9, 32 * np.finfo(float).eps * max(1., abs(float(duration))))


def evaluate_protocol(protocol, context, candidate_id=""):
    """Simulate one candidate and return (outcome record, full/partial traces)."""
    began = time.perf_counter()
    pybamm = context.pybamm
    grammar = protocol["grammar"]
    chunks, step_records = [], []
    previous = None
    status, error, termination = "completed_probe", "", "planned diagnostic duration exhausted"
    reached = False
    completed=False
    admissible=admissible_program(protocol,context.config)
    observation_rest=float(context.experiment.get("observation_rest_s",0.))
    if observation_rest<0: raise ValueError("observation_rest_s must be nonnegative")
    probe_duration = float(sum(s["duration_s"] for s in protocol["segments"]))
    observation_time = float(protocol.get("observation_time_s", probe_duration))
    readout_tolerance = _readout_tolerance_s(probe_duration)
    if (not np.isfinite(probe_duration) or probe_duration <= 0
            or not np.isfinite(observation_time) or observation_time <= 0
            or observation_time > probe_duration + readout_tolerance):
        raise ValueError("A prescheduled observation_time_s must lie in (0, probe duration].")
    diagnostic_times = context.experiment.get(
        "diagnostic_readout_times_s",
        context.experiment.get("readout_times_s", [150., 300., 450., 600.]),
    )
    requested_readouts = sorted(set(float(value) for value in [
        observation_time,
        *context.experiment.get("readout_times_s", []),
        *diagnostic_times,
    ] if np.isfinite(value) and 0 <= float(value) <= probe_duration + readout_tolerance))
    segments=copy.deepcopy(protocol["segments"])
    if observation_rest>0:
        segments.append(constant_segment("I",observation_rest,0.,grammar,context.config))
    if not admissible:
        status,error,termination="invalid_program","Program outside declared command domain","invalid_program"
        segments=[]
    for index, segment in enumerate(segments):
        sim = None
        try:
            duration = float(segment["duration_s"])
            if duration <= 0 or not np.isfinite(duration):
                raise ValueError("Segment duration must be finite and positive.")
            if segment["mode"] not in ("I", "V"):
                raise ValueError("A segment control mode must be I or V.")
            # PyBaMM calls this with numerical t for validation and symbolic
            # *local step time* for the actual model expression.
            def command(t, _segment=segment, _grammar=grammar, _duration=duration):
                return _command_value(_segment, _grammar, t / _duration, pybamm)

            # PyBaMM Experiment steps override some model events. Therefore the
            # diagnostic contract installs explicit physical termination guards;
            # no post-hoc clipping of command or response is performed.
            low=float(context.settings["lower_voltage_cutoff_V"])
            high=float(context.settings["upper_voltage_cutoff_V"])
            enforce=context.experiment.get("enforce_response_limits",True)
            if enforce:
                low=max(low,float(context.settings["diagnostic_voltage_V"][0]))
                high=min(high,float(context.settings["diagnostic_voltage_V"][1]))
            event_epsilon=1e-6
            limits=[
                pybamm.step.CustomTermination("Diagnostic upper voltage",lambda variables,_hi=high:_hi+event_epsilon-variables["Voltage [V]"]),
                pybamm.step.CustomTermination("Diagnostic lower voltage",lambda variables,_lo=low:variables["Voltage [V]"]-_lo+event_epsilon),
            ]
            if enforce:
                current_limit=float(context.settings["diagnostic_current_A"])
                limits.append(pybamm.step.CustomTermination("Diagnostic current magnitude",lambda variables,_cap=current_limit:_cap+event_epsilon-abs(variables["Current [A]"])))
            constructor = pybamm.step.current if segment["mode"] == "I" else pybamm.step.voltage
            step = constructor(command, duration=duration, period=context.settings["period_s"],
                               termination=limits,skip_ok=False)
            sim = context.make_simulation(pybamm.Experiment([step]))
            kwargs = {"initial_soc": context.settings["initial_soc"]} if previous is None else {"starting_solution": previous}
            # Explicitly request every planned readout from IDAKLU's intra-solve
            # interpolation. Arbitrary evolved segment lengths otherwise leave
            # these times between saved samples, requiring a later electrical
            # observation to interpolate a nominally causal readout. PyBaMM
            # interprets t_interp as local step time and adds the carried clock.
            step_start = 0. if previous is None else float(previous.t[-1])
            local_readouts = np.asarray(requested_readouts, float) - step_start
            local_readouts = local_readouts[(local_readouts >= -readout_tolerance)
                                           & (local_readouts <= duration + readout_tolerance)]
            # A 600 s plan can sum to 599.9999999999999 s in binary arithmetic.
            # Map only that numerical endpoint onto the solver interval; keep
            # the original waveform, readout and prospective action unchanged.
            local_readouts = np.clip(local_readouts, 0., duration)
            output_times = np.unique(np.concatenate([
                step.default_time_vector(sim.solver, duration), local_readouts,
            ]))
            result = sim.solve(calc_esoh=False, t_interp=output_times, **kwargs)
            sol = result.cycles[-1].steps[-1]
            if isinstance(sol, pybamm.EmptySolution):
                raise RuntimeError("Simulator skipped an execution segment.")
            chunk = _extract_chunk(sol, sim, segment, grammar, index, context)
            chunk["phase"]=np.full(len(chunk["t_s"]),int(index>=len(protocol["segments"])),dtype=np.int8)
            chunks.append(chunk)
            previous = result
            termination = str(sol.termination)
            observed_duration = float(chunk["t_s"][-1] - chunk["t_s"][0])
            step_records.append({"segment_index": index, "mode": segment["mode"],
                                 "planned_duration_s": duration, "observed_duration_s": observed_duration,
                                 "termination": termination})
            reached = reached or bool(np.max(chunk["concentration_mol_m3"]) >= context.ct - 1e-7 * (context.ct - context.c0))
            if observed_duration < duration - max(1e-3, 1e-7 * duration):
                status = "physical_event"
                break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            initial_event = ("non-positive at initial conditions" in error or
                             ("infeasible" in error and "initial conditions" in error))
            status = (("segment_initial_model_event" if chunks else "initial_model_event")
                      if initial_event else "numerical_failure")
            termination = error
            # Successful earlier segments are already retained. If PyBaMM has
            # exposed additional partial output from the failed solve, retain it.
            partial = getattr(sim, "solution", None) if sim is not None else None
            if partial is not None:
                try:
                    sol = partial.cycles[-1].steps[-1]
                    chunk = _extract_chunk(sol, sim, segment, grammar, index, context)
                    chunk["phase"]=np.full(len(chunk["t_s"]),int(index>=len(protocol["segments"])),dtype=np.int8)
                    if len(chunk["t_s"]) and (not chunks or chunk["t_s"][-1] > chunks[-1]["t_s"][-1] + 1e-8):
                        chunks.append(chunk)
                        step_records.append({"segment_index": index, "mode": segment["mode"],
                                             "planned_duration_s": float(segment["duration_s"]),
                                             "observed_duration_s": float(chunk["t_s"][-1] - chunk["t_s"][0]),
                                             "termination": "partial output before " + error})
                except Exception:
                    pass
            break

    if admissible and len(chunks)==len(segments) and status=="completed_probe":
        expected=sum(s["duration_s"] for s in segments)
        elapsed=float(chunks[-1]["t_s"][-1]-chunks[0]["t_s"][0])
        completed=bool(abs(elapsed-expected)<=max(1e-3,1e-6*expected))
        if not completed: status="incomplete_probe"

    record = {
        "candidate_id": str(candidate_id), "grammar": grammar, "status": status,
        "completed": completed, "target_reached": reached, "error": error,
        "eligible_damage":False,"validity":False,"command_admissible":admissible,
        "feature_names":list(HYPOTHESIS_FEATURE_NAMES),"features":[np.nan]*4,
        "feature_interval":"realized electrical trajectory through the prescheduled observation time",
        "feature_method":"causal voltage-current functionals; sampled realized response",
        "observation_time_s":observation_time,
        "readout_boundary_tolerance_s":readout_tolerance,
        "requested_solver_readout_times_s":requested_readouts,
        "readout_sampling":"explicit IDAKLU output times added to each segment's regular grid",
        "gross_observation_mAh":np.nan,
        "response_name":"gross_observation_mAh",
        "observation_rest_s":observation_rest,
        "observation_duration_s":float(sum(s["duration_s"] for s in protocol["segments"]))+observation_rest,
        "termination": termination, "segments_planned": len(protocol["segments"]),
        "segments_used": len(chunks), "planned_duration_s": float(sum(s["duration_s"] for s in protocol["segments"])),
        "step_records": step_records,
        "initial_soc": context.settings["initial_soc"], "target_soc": context.settings["target_soc"],
        "t_target_s": np.nan, "time_to_target_s": np.nan, "time_min": np.nan,
        "elapsed_s": 0.0, "final_soc": context.settings["initial_soc"], "progress": 0.0,
        "gross_mAh": np.nan, "peak_mAh": np.nan, "dead_mAh": np.nan,
        "exposure_mAh_min": np.nan, "final_plated_mAh": np.nan,
        "balance_residual_mAh": np.nan, "max_A": np.nan, "min_V": np.nan, "max_V": np.nan,
        "within_diagnostic_window": None, "window_flags": [], "partial_metrics": not completed,
        "model_profile": "DFN_OKane2022_isothermal_partially_reversible_plating",
    }
    trace = {}
    if chunks:
        gross_offset, net_offset = 0.0, 0.0
        for chunk in chunks:
            t = chunk["t_s"]
            chunk["gross_mAh"] = gross_offset + cumulative_trapezoid(chunk["gross_rate_mAh_s"], t, initial=0)
            chunk["net_plating_mAh"] = net_offset + cumulative_trapezoid(chunk["net_rate_mAh_s"], t, initial=0)
            gross_offset = float(chunk["gross_mAh"][-1])
            net_offset = float(chunk["net_plating_mAh"][-1])
        shared_keys = set.intersection(*(set(chunk) for chunk in chunks))
        trace = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in sorted(shared_keys)}
        elapsed = float(trace["t_s"][-1] - trace["t_s"][0])
        q, d = trace["plated_mAh"], trace["dead_mAh"]
        flags = []
        vmax, vmin = float(trace["V_V"].max()), float(trace["V_V"].min())
        imax = float(np.abs(trace["I_A"]).max())
        diagnostic_low, diagnostic_high = context.settings["diagnostic_voltage_V"]
        if imax > context.settings["diagnostic_current_A"] + 1e-5:
            flags.append("current_above_diagnostic_limit")
        if vmax > diagnostic_high + 1e-5:
            flags.append("voltage_above_diagnostic_limit")
        if vmin < diagnostic_low - 1e-5:
            flags.append("voltage_below_diagnostic_limit")
        exposure = sum(trapezoid(np.maximum(c["plated_mAh"], 0), c["t_s"]) / 60 for c in chunks)
        record.update({
            "elapsed_s": elapsed, "final_soc": float(trace["soc"][-1]),
            "progress": float((trace["concentration_mol_m3"][-1] - context.c0) / (context.ct - context.c0)),
            "gross_mAh": gross_offset, "peak_mAh": float(max(0, q.max())),
            "dead_mAh": float(max(0, d[-1] - d[0])), "dead_delta_raw_mAh":float(d[-1]-d[0]),
            "exposure_mAh_min": float(exposure),
            "final_plated_mAh": float(q[-1]),
            "balance_residual_mAh": float(net_offset - (q[-1] + d[-1] - q[0] - d[0])),
            "max_A": imax, "min_V": vmin, "max_V": vmax,
            "within_diagnostic_window": not flags, "window_flags": flags,
            "max_soc_boundary_jump": float(max((abs(b["soc"][0] - a["soc"][-1]) for a, b in zip(chunks[:-1], chunks[1:])), default=0.0)),
            "max_plated_boundary_jump_mAh": float(max((abs(b["plated_mAh"][0] - a["plated_mAh"][-1]) for a, b in zip(chunks[:-1], chunks[1:])), default=0.0)),
            "max_dead_boundary_jump_mAh": float(max((abs(b["dead_mAh"][0] - a["dead_mAh"][-1]) for a, b in zip(chunks[:-1], chunks[1:])), default=0.0)),
            "max_current_command_error_A": float(max((np.max(np.abs(c["command"] - c["I_A"])) for c in chunks if c["mode"][0] == 0), default=np.nan)),
            "max_voltage_command_error_V": float(max((np.max(np.abs(c["command"] - c["V_V"])) for c in chunks if c["mode"][0] == 1), default=np.nan)),
            "local_plating_peak_mol_m3": float(trace["local_plating_peak_mol_m3"].max()),
            "charge_in_Ah": float(sum(trapezoid(np.maximum(-c["I_A"], 0), c["t_s"]) / 3600 for c in chunks)),
            "charge_out_Ah": float(sum(trapezoid(np.maximum(c["I_A"], 0), c["t_s"]) / 3600 for c in chunks)),
            "energy_in_Wh": float(sum(trapezoid(np.maximum(-c["I_A"] * c["V_V"], 0), c["t_s"]) / 3600 for c in chunks)),
            "voltage_control_fraction": float(sum(c["t_s"][-1] - c["t_s"][0] for c in chunks if c["mode"][0] == 1) / max(elapsed, 1e-12)),
        })
        combined=np.zeros(4); probe_start=float(chunks[0]["t_s"][0])
        for index,chunk in enumerate(chunks):
            if index>=len(protocol["segments"]): break
            seg=protocol["segments"][index]
            if seg["mode"]=="I":
                f=command_segment_features(seg,grammar,context.config,
                    start_s=float(chunk["t_s"][0]-probe_start),
                    executed_duration_s=float(chunk["t_s"][-1]-chunk["t_s"][0]))
            else:
                f=observed_current_features(chunk["t_s"]-probe_start,chunk["I_A"],context.config)
            combined[0]=max(combined[0],f[0]); combined[1:]+=f[1:]
        # Retain the original current-only summaries as descriptive controls.
        # They are not the primary hypothesis features in the manuscript follow-up.
        record["full_probe_legacy_current_features"] = combined.tolist()
        if elapsed + 1e-6 >= observation_time:
            record.update(extract_hypothesis_features(trace, context.config, observation_time))
        record["prefix_diagnostics"] = diagnostic_prefixes(
            trace, context.config, diagnostic_times,
        )
        record.update({"current_margin_A":float(context.settings["diagnostic_current_A"]-imax),
                       "voltage_lower_margin_V":float(vmin-diagnostic_low),
                       "voltage_upper_margin_V":float(diagnostic_high-vmax)})
        enforced=context.experiment.get("enforce_response_limits",True)
        tracking_ok=all(not np.isfinite(record[key]) or record[key]<1e-4
                        for key in ("max_current_command_error_A","max_voltage_command_error_V"))
        physical_metrics_ok=bool(record["dead_delta_raw_mAh"]>=-1e-7)
        record["validity"]=bool(completed and admissible and tracking_ok and physical_metrics_ok and (not enforced or not flags))
        record["eligible_damage"]=bool(
            record["validity"] and np.isfinite(record["gross_observation_mAh"])
            and record["gross_observation_mAh"] >= -1e-10
            and np.isfinite(record["features"]).all())
        if completed and not record["validity"]:
            record["status"]=("response_constraint_violation" if flags else
                              "command_tracking_failure" if not tracking_ok else "invalid_physical_metric")
        if reached:
            crossed=np.flatnonzero(trace["soc"]>=context.settings["target_soc"])
            if len(crossed):
                # Diagnostic sample-based first crossing; no target event stops
                # execution. It is not advertised as root-located charge time.
                target_time=float(trace["t_s"][crossed[0]]-trace["t_s"][0])
                record.update(t_target_s=target_time,time_to_target_s=target_time,time_min=target_time/60)
                record["target_time_method"]="first recorded sample; diagnostic only"
        if "negative_surface_potential_V" in trace:
            record["min_negative_surface_potential_V"] = float(trace["negative_surface_potential_V"].min())
        if "sei_capacity_loss_Ah" in trace:
            record["delta_sei_capacity_loss_mAh"] = float(1000 * (trace["sei_capacity_loss_Ah"][-1] - trace["sei_capacity_loss_Ah"][0]))
    # Exact replay objects remain separate from proposed commands and never
    # pass through minimum-dwell repair, even when a physical event stops early.
    executed_time=min(max(0.,float(record["elapsed_s"])),probe_duration)
    record["executed_protocol"]=truncate_protocol(protocol,executed_time,context.config)
    record["executed_duration_s"]=executed_time
    record["segments_discarded"]=len(protocol["segments"])-len(record["executed_protocol"]["segments"])
    if executed_time+readout_tolerance>=observation_time:
        record["observation_prefix_protocol"]=truncate_protocol(protocol,observation_time,context.config)
    record["wall_s"] = float(time.perf_counter() - began)
    return record, trace


# V7 implementation: physics-03
from __future__ import annotations

def observed_current_features(time_s,current_A,config):
    """Integrate a sampled current response exactly under linear interpolation.

    Duplicate-time jump endpoints contribute zero area. Positive-part and hinge
    crossings are inserted into every interval before integration. The observed
    peak is the largest sampled current stress; no unobserved spike is invented.
    """
    t=np.asarray(time_s,float); current=np.asarray(current_A,float)
    e=config.get("experiment",{}); iref=float(e.get("current_ref_A",5.)); tref=float(e.get("time_ref_s",600.)); threshold=float(e.get("threshold",1.))
    if iref<=0 or tref<=0 or threshold<0: raise ValueError("Invalid feature references")
    if len(t)!=len(current) or len(t)==0: raise ValueError("Empty or mismatched current trace")
    if not np.isfinite(t).all() or not np.isfinite(current).all() or (np.diff(t)<-1e-8).any():
        raise ValueError("Current trace must be finite and ordered")
    raw=-current/iref
    result=np.array([max(0.,float(np.max(raw))),0.,0.,0.])
    for a,b,sa,sb in zip(t[:-1],t[1:],raw[:-1],raw[1:]):
        if b<=a: continue
        cuts=[0.,1.]
        if sa!=sb:
            for level in (0.,threshold):
                f=(level-sa)/(sb-sa)
                if 0<f<1: cuts.append(float(f))
        cuts=sorted(set(cuts))
        for u,v in zip(cuts[:-1],cuts[1:]):
            left=a+(b-a)*u; right=a+(b-a)*v; dt=right-left
            x=max(0.,float(sa+(sb-sa)*u)); y=max(0.,float(sa+(sb-sa)*v))
            dose=(x+y)*dt/2
            result[1]+=dose/tref
            result[2]+=(max(x-threshold,0.)+max(y-threshold,0.))*dt/(2*tref)
            result[3]+=(left*dose+dt*dt*(x/2+(y-x)/3))/(tref*tref)
    return result


# V7 implementation: search-01
"""Information-guided evolution with a shared, jointly trained deep-kernel GP.

The GP models causal electrical response functionals at a planned readout,
not damage utility or stale information rewards. Four frozen-reference channels
remain available for diagnostics. V7 uses channels evaluated at representative
nodes from each functional-parameter posterior. Its matrix-normal covariance
preserves within-candidate feature correlations. Repeated parameter nodes share
one output channel and therefore one forecast draw. Voltage response remains
unknown under current control; only current-only charge-gate doses are exact.

Validity uses a regularized Bayesian logistic head on command summaries and
the shared learned representation, with a Laplace predictive approximation. It
uses actual completed/failed records; it is not a claim of calibrated physical
safety. Continuous grammar bounds are enforced independently. Conditional GP uncertainty does not integrate neural
network/hyperparameter uncertainty. Check forecast calibration in held-out data.
"""
from __future__ import annotations

import copy
import json
import math
import time
from functools import lru_cache
import numpy as np













SEARCH_DEFAULTS = dict(
    population_size=32, ga_generations=2, batch_size=1,
    dkl_min_train=4, dkl_steps=40, dkl_lr=.025, dkl_hidden=32,
    dkl_latent=4, response_draws=4, info_samples=32,
    immigrant_fraction=.15, crossover_probability=.35,
    mutation_probability=.9, tournament_size=3, focus="global",
    validity_prior_std=1.5, validity_intercept_std=2.5, validity_quadrature_points=24,
    information_tie_tolerance=1e-7, response_moment_samples=128,
    design_epsilon=.2, parameter_information_weight=0., archive_seed_fraction=.25,
    finalist_count=3, finalist_info_samples=96, finalist_response_draws=None,
)


def search_config(config):
    out = {**SEARCH_DEFAULTS, **config.get("search", {})}
    if out.get("focus") not in (None, "global"):
        raise ValueError("The study uses global design weights; hypothesis/pair focus is disabled.")
    if not np.isfinite(float(out["design_epsilon"])) or not 0 <= float(out["design_epsilon"]) <= 1:
        raise ValueError("design_epsilon must lie in [0,1].")
    if not 0 <= float(out["archive_seed_fraction"]) <= 1:
        raise ValueError("archive_seed_fraction must lie in [0,1].")
    if not np.isfinite(float(out["parameter_information_weight"])) or float(out["parameter_information_weight"]) < 0:
        raise ValueError("parameter_information_weight must be finite and nonnegative.")
    return out


def _record_key(record):
    return record.get("observation_key") or record.get("physical_program_key") or physical_program_key(record["protocol"])


def _unique_records(records):
    """An exact deterministic rerun/cache hit is never an independent label."""
    seen_waveforms, seen_prefixes = set(), set()
    out = []
    for r in records:
        if "protocol" not in r:
            continue
        waveform = r.get("physical_program_key") or physical_program_key(r["protocol"])
        readout = r.get("observation_time_s", r["protocol"].get("observation_time_s"))
        prefix = r.get("observation_key") or physical_program_key(r["protocol"], until_s=readout)
        # A different campaign may reuse this deterministic outcome once. The
        # caller supplies that campaign's records; canonical deduplication,
        # rather than the transport/cache flag, determines independent labels.
        if waveform in seen_waveforms or prefix in seen_prefixes:
            continue
        seen_waveforms.add(waveform)
        seen_prefixes.add(prefix)
        out.append(r)
    return out


def _project_features(values, config):
    """Nonnegative cumulative scores; no obsolete current-moment inequalities.

Correlated forecast draws are an approximation, not proof of trajectory
realizability. Physical execution supplies the actual four functionals.
"""
    return np.maximum(np.asarray(values, float), 0.)


def _command_summary(program, config):
    """Cheap fixed-scale control summaries for completed-vs-failed forecasting.

    Only prescribed current is integrated; voltage does not pretend to be a
    known current. Contiguous current-block summaries are invariant to splitting
    a segment into equal-command current subsegments. These are validity inputs,
    not extra scientific damage hypotheses or acquisition rewards.
    """
    settings=json.dumps({"experiment":config.get("experiment",{}),"grammar":config.get("grammar",{})},
                        sort_keys=True,separators=(",",":"),allow_nan=False)
    return np.asarray(_command_summary_cached(waveform_signature(program),settings),float)


@lru_cache(maxsize=4096)
def _command_summary_cached(signature, settings):
    program=_program_from_signature(signature)
    config=json.loads(settings)
    e, g = config.get("experiment", {}), config.get("grammar", {})
    horizon = float(e.get("probe_duration_s", 600.))
    tref = float(e.get("time_ref_s", 600.)); iref = float(e.get("current_ref_A", 5.))
    ratio = horizon/tref
    imax = max(abs(float(g.get("current_bounds_A", [-15., 0.])[0]))/iref, 1e-9)
    kappa = float(e.get("threshold", 1.))
    vlo, vhi = map(float, g.get("voltage_bounds_V", [3.4,4.2]))
    vc, vh = (vlo+vhi)/2, max((vhi-vlo)/2, 1e-9)
    features = np.zeros(4); start=0.; block=block_time=max_block=max_block_time=0.
    vfrac=vsum=vtime=0.; vminimum=np.inf; vmaximum=-np.inf
    vfirst=0.
    for j, segment in enumerate(program["segments"]):
        duration=float(segment["duration_s"])
        fraction=duration/horizon
        if segment["mode"]=="I":
            f=command_segment_features(segment,program["grammar"],config,start)
            features[0]=max(features[0],f[0]);features[1:]+=f[1:]
            if f[0] > 1e-12:
                block+=f[1];block_time+=fraction
                max_block=max(max_block,block);max_block_time=max(max_block_time,block_time)
            else:
                block=block_time=0.
        else:
            block=block_time=0.
            # Quadrature is used for bounded command summaries, never to certify
            # admissibility. The grammar validator supplies continuous bounds.
            x,w=np.polynomial.legendre.leggauss(12)
            tau=(x+1)/2;w=w/2
            v=(segment_value(segment,program["grammar"],tau)-vc)/vh
            vfrac+=fraction;vsum+=fraction*float(w@v)
            vtime+=fraction*float(w@(v*(start+duration*tau)/horizon))
            lo,hi=segment_bounds(segment,program["grammar"])
            vminimum=min(vminimum,(lo-vc)/vh);vmaximum=max(vmaximum,(hi-vc)/vh)
            if j==0:
                vfirst=(float(segment_value(segment,program["grammar"],0.))-vc)/vh
        start+=duration
    scales=np.array([imax,imax*ratio,max(imax-kappa,.25)*ratio,imax*ratio*ratio/2])
    normalized=features/np.maximum(scales,1e-9)
    return tuple([*normalized, max_block/max(imax*ratio,1e-9),max_block_time,
                     vfrac,vsum,vtime,
                     0. if not np.isfinite(vminimum) else vminimum,
                     0. if not np.isfinite(vmaximum) else vmaximum,vfirst])


class ResponseDKL:
    """Conditional multioutput GP response forecast and validity proxy."""

    def __init__(self, model, train_x, train_y, center, scale, status_x,
                 statuses, config, diagnostics, status_programs,
                 parameter_design=None, parameter_channels=None,
                 parameter_output_map=None):
        import torch
        self.model = model
        self.config = copy.deepcopy(config)
        self.center = np.asarray(center, float)
        self.scale = np.asarray(scale, float)
        self.diagnostics = diagnostics
        self._train_x = train_x
        self._status_x = status_x
        self._statuses = np.asarray(statuses, float)
        self.parameter_design_indices = (None if parameter_design is None else
                                         np.asarray(parameter_design, dtype=int).copy())
        self.parameter_channels = list(parameter_channels or [])
        self._parameter_output_map = (None if parameter_output_map is None else
                                      np.asarray(parameter_output_map, dtype=int).copy())
        self.parameter_grid_id = None
        self._parameter_charge_gates = None
        self._parameter_current_ref_A = None
        if self.parameter_design_indices is not None:

            grid = parameter_grid(self.config)
            self.parameter_grid_id = grid["grid_id"]
            gates = grid["parameters"]["charge_gated"]["arrays_by_name"]["charge_gate_Ah"]
            self._parameter_charge_gates = np.asarray(gates, float)[self.parameter_design_indices[2]]
            self._parameter_current_ref_A = float(grid.get("config", {}).get("fixed_normalizations", {}).get(
                "current_ref_A", self.config.get("experiment", {}).get("current_ref_A", 5.)))
        self.model.eval()
        with torch.no_grad():
            self._train_z = model.encoder(train_x).numpy()
            self._status_z = model.encoder(status_x).numpy()
            z = torch.as_tensor(self._train_z, dtype=torch.float64)
            self._L = model.factor(z).numpy()
            self._alpha = torch.cholesky_solve(train_y, torch.as_tensor(self._L)).numpy()
            self._B = model.output_covariance().numpy()
            self._length = float(torch.exp(model.log_length.clamp(-5, 4)))
            self._signal = float(model.signal_variance())
            self._noise = float(torch.exp(2 * model.log_noise.clamp(-7, 1)))
        self.output_dimension = int(len(self.center))
        self._B_chol = np.linalg.cholesky(self._B + np.eye(self.output_dimension)*1e-10)
        self._last_projection_fraction = 0.
        self._summary_cache={}
        self._exact_reference_cache = {}
        self._exact_parameter_cache = {}
        self._distribution_cache = None
        self._fit_validity(status_programs)

    def _summaries(self, programs):
        result=[]
        for p in programs:
            key=physical_program_key(p)
            if key not in self._summary_cache:
                self._summary_cache[key]=_command_summary(p,self.config)
            result.append(self._summary_cache[key])
        return np.asarray(result,float).reshape(len(programs),12)

    def _fit_validity(self, programs):
        """Regularized logistic MAP and Laplace posterior from actual statuses."""
        from scipy.optimize import minimize
        from scipy.special import expit
        s=search_config(self.config)
        raw=np.column_stack([self._summaries(programs),self._validity_latent(programs)])
        self._valid_center=raw.mean(0)
        self._valid_scale=np.maximum(raw.std(0),.25)
        x=np.column_stack([np.ones(len(raw)),(raw-self._valid_center)/self._valid_scale])
        self._valid_prior_precision=np.repeat(1./float(s["validity_prior_std"])**2,x.shape[1])
        self._valid_prior_precision[0]=1./float(s["validity_intercept_std"])**2
        if np.any(~np.isfinite(self._valid_prior_precision)) or np.any(self._valid_prior_precision<=0):
            raise ValueError("Validity prior standard deviations must be positive")
        y=self._statuses
        def objective(beta):
            eta=x@beta
            value=float(np.sum(np.logaddexp(0.,eta)-y*eta)+.5*np.sum(self._valid_prior_precision*beta**2))
            grad=x.T@(expit(eta)-y)+self._valid_prior_precision*beta
            return value,grad
        result=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                        options={"maxiter":500,"ftol":1e-12,"gtol":1e-8})
        if not result.success and np.linalg.norm(result.jac)>1e-4:
            raise RuntimeError("Validity logistic fitting failed: "+str(result.message))
        self._valid_beta=result.x
        p=expit(x@self._valid_beta)
        hessian=x.T@((p*(1-p))[:,None]*x)+np.diag(self._valid_prior_precision)
        self._valid_cov=np.linalg.inv(hessian)
        nodes,weights=np.polynomial.hermite.hermgauss(int(s["validity_quadrature_points"]))
        self._valid_nodes=nodes;self._valid_weights=weights/np.sqrt(np.pi)
        self.diagnostics.update(
            validity_method="Bayesian_logistic_command_summaries_plus_DKL_latent_Laplace",
            validity_feature_names=["CC_peak","CC_dose","CC_threshold","CC_time_moment",
                "max_contiguous_CC_dose","max_contiguous_CC_duration","V_fraction","V_integral",
                "V_time_moment","V_min","V_max","V_first",*[f"latent_{j}" for j in range(self._status_z.shape[1])]],
            validity_map_objective=float(result.fun),validity_map_converged=bool(result.success),
            validity_predictive_approximation="Gaussian Laplace coefficient posterior, Gauss-Hermite sigmoid integral",
            validity_calibrated=False,
        )
        pred=self.valid_probability(programs)
        self.diagnostics["validity_training_brier"]=float(np.mean((pred-y)**2))
        self.diagnostics["validity_training_mean_success"]=float(pred[y==1].mean()) if np.any(y==1) else None
        self.diagnostics["validity_training_mean_failure"]=float(pred[y==0].mean()) if np.any(y==0) else None

    def _encoded(self, programs):
        if not programs:
            return np.empty((0, self._train_x.shape[1]))
        return np.stack([encode_action(p, self.config) for p in programs]).astype(float)

    def _validity_latent(self, programs):
        # Eligibility is complete scheduled-probe validity. Canonicalizing the
        # readout prevents different predicted completion for the same waveform
        # merely because a different earlier label was requested.
        full = [with_readout(p, self.config, value=self.config["experiment"]["probe_duration_s"])
                for p in programs]
        return self.latent(full)

    def latent(self, programs):
        import torch
        x = self._encoded(programs)
        if len(x) == 0:
            return np.empty((0, self._train_z.shape[1]))
        with torch.no_grad():
            return self.model.encoder(torch.as_tensor(x, dtype=torch.float64)).numpy()

    def _kernel(self, a, b):
        d2 = np.maximum((a*a).sum(1)[:, None] + (b*b).sum(1)[None, :] - 2*a@b.T, 0.)
        return self._signal * np.exp(-.5*d2/self._length**2)

    def _distribution(self, programs):
        from scipy.linalg import solve_triangular
        cache_key = tuple(action_key(p, self.config) for p in programs)
        if self._distribution_cache is not None and self._distribution_cache[0] == cache_key:
            return self._distribution_cache[1]
        z = self.latent(programs)
        k = self._kernel(self._train_z, z)
        mu = k.T @ self._alpha
        vv = solve_triangular(self._L, k, lower=True, check_finite=False)
        # Include the fitted response nugget, so this is a response forecast,
        # not merely the latent-function standard deviation.
        variance = np.maximum(self._signal - (vv*vv).sum(0), 0.) + self._noise
        result = (mu, variance, z)
        self._distribution_cache = (cache_key, result)
        return result

    def _exact(self, programs):
        # The old current-only descriptors are not the v2 scientific scores.
        # Joint V/I and memory scores must never be replaced by those values.
        result = []
        for p in programs:
            key = action_key(p, self.config)
            if key not in self._exact_reference_cache:
                self._exact_reference_cache[key] = known_current_gate(p, self.config)
            result.append(self._exact_reference_cache[key])
        return result

    def _exact_parameter_gates(self, programs):
        """Exact command-only gate integrals at every representative threshold.

        This override is conditional on successful command tracking, exactly as
        the reference override. It never supplies voltage-dependent functionals.
        """
        if self.parameter_design_indices is None:
            raise ValueError("This response model has no functional-parameter channels.")
        result = []
        for p, reference in zip(programs, self._exact(programs)):
            if reference is None:
                result.append(None)
                continue
            key = action_key(p, self.config)
            if key not in self._exact_parameter_cache:
                unique_gates, inverse = np.unique(self._parameter_charge_gates, return_inverse=True)
                values = []
                for gate in unique_gates:
                    cfg = copy.deepcopy(self.config)
                    cfg.setdefault("experiment", {})["charge_gate_Ah"] = float(gate)
                    cfg["experiment"]["current_ref_A"] = self._parameter_current_ref_A
                    value = known_current_gate(p, cfg)
                    if value is None or not np.isfinite(value):
                        raise RuntimeError("An exact all-current parameter gate unexpectedly failed.")
                    values.append(value)
                self._exact_parameter_cache[key] = np.asarray(values, float)[inverse]
            result.append(self._exact_parameter_cache[key])
        return result

    def predict(self, programs):
        """Return Monte Carlo moments of the constrained forecast (N,4).

        A fixed local random stream makes display/validation summaries
        reproducible. These four channels are the fixed reference definitions;
        parameter-marginal acquisition uses sample_parameter_features instead.
        """
        if not programs:
            return np.empty((0, 4)), np.empty((0, 4))
        draws = self.sample_features(programs, int(search_config(self.config)["response_moment_samples"]),
                                     np.random.default_rng(271828))
        mean, std = draws.mean(1), draws.std(1)
        for i, exact in enumerate(self._exact(programs)):
            if exact is not None:
                mean[i, 2] = float(exact)
                std[i, 2] = 0.
        return mean, std

    def _sample_all_features(self, programs, n_draws, rng):
        """Draw the joint reference/unique-parameter response channel vector.

        Common Monte Carlo normals reduce candidate-ranking noise. They do not
        represent the full GP covariance *between* different programs; default
        acquisition is one experiment at a time. Return shape (N,R,D).
        """
        if int(n_draws) < 1:
            raise ValueError("At least one response draw is required.")
        if not programs:
            return np.empty((0, int(n_draws), self.output_dimension))
        mu, variance, _ = self._distribution(programs)
        common = rng.standard_normal((int(n_draws), self.output_dimension)) @ self._B_chol.T
        normal = mu[:, None, :] + np.sqrt(variance)[:, None, None]*common[None, :, :]
        transformed = self.center[None, None, :] + self.scale[None, None, :]*normal
        raw = np.expm1(np.clip(transformed, -30, 30))
        out = _project_features(raw.copy(), self.config)
        self._last_projection_fraction = float(np.mean(np.any(np.abs(out-raw)>1e-10, axis=-1)))
        for i, exact in enumerate(self._exact(programs)):
            if exact is not None:
                out[i, :, 2] = float(exact)
        if self.parameter_design_indices is not None:
            for i, exact in enumerate(self._exact_parameter_gates(programs)):
                if exact is not None:
                    for k, value in enumerate(exact):
                        out[i, :, self._parameter_output_map[2, k]] = float(value)
        return out

    def sample_features(self, programs, n_draws, rng):
        """Return the original four reference-feature draws, shape (N,R,4)."""
        return self._sample_all_features(programs, n_draws, rng)[..., :4]

    def sample_parameter_features(self, programs, n_draws, rng):
        """Return parameter-node features (N,R,4,M) for the frozen design view.

        The same repeated node is indexed from the same joint random channel.
        Thus posterior representative compression does not invent independent draws
        for identical functionals.
        """
        if self.parameter_design_indices is None:
            raise ValueError("Parameter-marginal acquisition needs a parameter-aware DKL fit.")
        draws = self._sample_all_features(programs, n_draws, rng)
        return draws[..., self._parameter_output_map]

    def predict_parameter_features(self, programs):
        """Posterior-node forecast moments (N,4,M), primarily for diagnostics."""
        draws = self.sample_parameter_features(
            programs, int(search_config(self.config)["response_moment_samples"]),
            np.random.default_rng(271828))
        return draws.mean(1), draws.std(1)

    def valid_probability(self, programs):
        """Approximate posterior predictive validity from observed statuses.

        Command summaries preserve information relevant to completion that a
        response-only embedding may discard. Parameter uncertainty is integrated
        by one-dimensional Gaussian quadrature in each candidate's logit.
        """
        from scipy.special import expit
        if not programs:
            return np.empty(0)
        raw=np.column_stack([self._summaries(programs),self._validity_latent(programs)])
        x=np.column_stack([np.ones(len(raw)),(raw-self._valid_center)/self._valid_scale])
        mean=x@self._valid_beta
        variance=np.maximum(np.einsum("ni,ij,nj->n",x,self._valid_cov,x),0.)
        logits=mean[:,None]+np.sqrt(2*variance)[:,None]*self._valid_nodes[None,:]
        return expit(logits)@self._valid_weights

    def novelty(self, programs):
        """Nearest observed-program distance in the learned latent space."""
        if not programs:
            return np.empty(0)
        z = self.latent(programs)
        d2 = ((z[:, None, :]-self._status_z[None, :, :])/self._length)**2
        return np.sqrt(np.maximum(d2.sum(-1).min(1), 0.))


# V7 implementation: search-02
from __future__ import annotations

def fit_response_dkl(records, config, seed, parameter_design=None):
    """Fit a neural embedding and correlated exact GP jointly by likelihood.

    Only complete response trajectories train the conditional response GP. All
    unique executed statuses train the validity proxy. Missing outcomes are not
    fabricated. An insufficient sample causes an explicit error, not a silent
    switch to random search.
    """
    import torch
    from torch import nn
    s = search_config(config)
    if (parameter_design is None and
            config.get("functional_parameters", {}).get("enabled", False)):
        raise ValueError("V7 DKL requires the current bank.design_view(...).design_indices; "
                         "fixed-reference features cannot substitute for learned functionals.")
    records = _unique_records(records)
    complete = [r for r in records
                if bool(r.get("completed", False)) and bool(r.get("eligible_damage", False))
                and np.asarray(r.get("features", [])).shape == (4,)
                and np.all(np.isfinite(r["features"]))]
    if len(complete) < int(s["dkl_min_train"]):
        raise ValueError(f"DKL requires at least {int(s['dkl_min_train'])} valid completed responses; "
                         f"received {len(complete)}. Extend/revise the initial bank explicitly.")
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    xx = torch.as_tensor(np.stack([encode_action(r["protocol"], config) for r in complete]), dtype=torch.float64)
    sx = torch.as_tensor(np.stack([encode_action(r["protocol"], config) for r in records]), dtype=torch.float64)
    statuses = np.array([bool(r.get("completed", False)) and bool(r.get("eligible_damage", False)) for r in records], float)
    response = np.array([r["features"] for r in complete], float)
    parameter_channels, parameter_output_map = [], None
    parameter_grid_id = None
    if parameter_design is not None:

        grid = parameter_grid(config)
        parameter_grid_id = grid["grid_id"]
        raw_indices = np.asarray(parameter_design)
        if (raw_indices.ndim != 2 or raw_indices.shape[0] != 4 or raw_indices.shape[1] < 1
                or np.any(~np.isfinite(raw_indices)) or np.any(raw_indices != np.floor(raw_indices))):
            raise ValueError("parameter_design must contain integer node indices with shape (4,M).")
        parameter_design = raw_indices.astype(int)
        if np.any(parameter_design < 0) or np.any(parameter_design >= grid["nodes_per_hypothesis"]):
            raise ValueError("A parameter-design node index is outside the declared prior grid.")
        parameter_output_map = np.empty(parameter_design.shape, dtype=int)
        channel_index = {}
        for h in range(4):
            for m, node in enumerate(parameter_design[h]):
                pair = (h, int(node))
                if pair not in channel_index:
                    channel_index[pair] = 4 + len(parameter_channels)
                    parameter_channels.append(pair)
                parameter_output_map[h, m] = channel_index[pair]
        tensors = []
        for record in complete:
            if record.get("parameter_grid_id", parameter_grid_id) != parameter_grid_id:
                raise ValueError("A V7 DKL training tensor belongs to a different parameter grid.")
            values = np.asarray(record.get("parameter_features", []), float)
            if (values.shape != (4, grid["nodes_per_hypothesis"])
                    or np.any(~np.isfinite(values)) or np.any(values < -1e-10)):
                raise ValueError("Every eligible V7 DKL training observation needs a finite "
                                 "nonnegative parameter-feature tensor (4,P).")
            tensors.append(values)
        tensor = np.stack(tensors)
        extra = np.stack([tensor[:, h, node] for h, node in parameter_channels], axis=1)
        response = np.column_stack([response, extra])
    output_dimension = int(response.shape[1])
    if np.any(response < -1e-10):
        raise ValueError("Response features must be nonnegative")
    logged = np.log1p(np.maximum(response, 0.))
    center = logged.mean(0)
    scale = np.maximum(logged.std(0), .05)
    yy = torch.as_tensor((logged-center)/scale, dtype=torch.float64)

    class DeepKernel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(xx.shape[1], int(s["dkl_hidden"])), nn.Tanh(),
                nn.Linear(int(s["dkl_hidden"]), int(s["dkl_latent"])), nn.Tanh(),
            ).double()
            self.log_length = nn.Parameter(torch.tensor(0., dtype=torch.float64))
            self.log_signal = nn.Parameter(torch.tensor(0., dtype=torch.float64))
            self.log_noise = nn.Parameter(torch.tensor(-2., dtype=torch.float64))
            self.raw_output_factor = nn.Parameter(torch.eye(output_dimension, dtype=torch.float64))

        def signal_variance(self):
            return torch.exp(2*self.log_signal.clamp(-5, 4))

        def kernel(self, a, b):
            length = torch.exp(self.log_length.clamp(-5, 4))
            return self.signal_variance()*torch.exp(-.5*torch.cdist(a/length, b/length).square())

        def output_covariance(self):
            lower = torch.tril(self.raw_output_factor, diagonal=-1)
            diagonal = torch.nn.functional.softplus(torch.diagonal(self.raw_output_factor))+.05
            lower = lower+torch.diag(diagonal)
            raw = lower@lower.T + torch.eye(output_dimension, dtype=torch.float64)*.02
            d = torch.sqrt(torch.diagonal(raw))
            return raw/(d[:, None]*d[None, :])

        def factor(self, z):
            kernel = self.kernel(z, z)
            noise = torch.exp(2*self.log_noise.clamp(-7, 1))
            eye = torch.eye(len(z), dtype=torch.float64)
            jitter = 1e-7
            for _ in range(7):
                chol, info = torch.linalg.cholesky_ex(kernel+(noise+jitter)*eye)
                if int(info.max()) == 0:
                    return chol
                jitter *= 10
            raise RuntimeError("DKL input covariance factorization failed")

        def loss(self):
            z = self.encoder(xx)
            lk = self.factor(z)
            lb = torch.linalg.cholesky(self.output_covariance())
            white_rows = torch.linalg.solve_triangular(lk, yy, upper=False)
            white_both = torch.linalg.solve_triangular(lb, white_rows.T, upper=False).T
            n, d = yy.shape
            return (.5*(white_both**2).sum()
                    + d*torch.log(torch.diagonal(lk)).sum()
                    + n*torch.log(torch.diagonal(lb)).sum()
                    + .5*n*d*math.log(2*math.pi))

    started = time.perf_counter()
    model = DeepKernel()
    initial_encoder = torch.cat([p.detach().reshape(-1) for p in model.encoder.parameters()]).clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(s["dkl_lr"]), weight_decay=1e-5)
    losses, best_state, best_loss = [], None, math.inf
    for _ in range(int(s["dkl_steps"])):
        optimizer.zero_grad()
        loss = model.loss()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite joint DKL response likelihood")
        value = float(loss.item())
        losses.append(value)
        if value < best_loss:
            best_loss, best_state = value, copy.deepcopy(model.state_dict())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20.)
        optimizer.step()
    with torch.no_grad():
        final_value = float(model.loss())
    if final_value < best_loss:
        best_loss, best_state = final_value, copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("dkl_steps must be positive")
    model.load_state_dict(best_state)
    final_encoder = torch.cat([p.detach().reshape(-1) for p in model.encoder.parameters()])
    diagnostics = dict(
        method="joint_neural_matrix_normal_exact_RBF_GP",
        response_targets=(["reference_"+h for h in HYPOTHESIS_NAMES]
                          + [f"{HYPOTHESIS_NAMES[h]}_parameter_node_{node}" for h, node in parameter_channels]
                          if parameter_design is not None else list(HYPOTHESIS_NAMES)),
        feature_transform="log1p, then training-set standardization",
        training_count=len(complete), status_training_count=len(records),
        completed_count=int(statuses.sum()), invalid_count=int((1-statuses).sum()),
        input_dimension=int(xx.shape[1]), latent_dimension=int(s["dkl_latent"]),
        output_dimension=output_dimension,
        nll=losses, best_nll=best_loss,
        encoder_parameter_change_l2=float(torch.linalg.vector_norm(final_encoder-initial_encoder)),
        fit_s=time.perf_counter()-started,
        response_center=center.tolist(), response_scale=scale.tolist(),
        validity_method="Bayesian_logistic_command_summaries_plus_DKL_latent_Laplace",
        validity_calibrated=False,
        uncertainty_scope="conditional GP response+nugget; fitted neural/kernel parameters",
        feature_projection="nonnegative scores only; not a trajectory realizability proof",
        readout_input="planned observation time divided by scheduled probe duration",
        exact_current_override="only charge_gated for admissible all-current nonpositive commands",
        seed=int(seed),
    )
    if parameter_design is not None:
        diagnostics.update(
            functional_parameter_learning=True,
            parameter_grid_id=parameter_grid_id,
            parameter_design_indices=parameter_design.tolist(),
            parameter_design_nodes_per_hypothesis=int(parameter_design.shape[1]),
            unique_parameter_output_channels=len(parameter_channels),
            parameter_output_map=parameter_output_map.tolist(),
            parameter_design_scope="Posterior representatives for acquisition; full prior grid for scientific evidence",
            reference_feature_scope="Original fixed-parameter functionals retained only for response diagnostics",
            exact_current_override="Reference charge gate and each representative charge threshold for admissible all-current charging commands",
        )
    predictor = ResponseDKL(model, xx, yy, center, scale, sx, statuses, config, diagnostics,
                            [r["protocol"] for r in records],
                            parameter_design=parameter_design,
                            parameter_channels=parameter_channels,
                            parameter_output_map=parameter_output_map)
    diagnostics["output_correlation"] = predictor._B.tolist()
    diagnostics["response_noise_normalized_std"] = float(np.sqrt(predictor._noise))
    # Report un-overridden model fit so exact current formulas cannot hide a bad GP.
    raw_mu, _, _ = predictor._distribution([r["protocol"] for r in complete])
    raw_mean = np.expm1(np.clip(center+raw_mu*scale, -30, 30))
    diagnostics["raw_response_training_rmse"] = np.sqrt(np.mean((raw_mean-response)**2, axis=0)).tolist()
    return predictor


# V7 implementation: search-03
from __future__ import annotations

def _design_scores(programs, response_model, bank, config, *,
                   information_seed, response_seed,
                   information_samples=None, response_draws=None):
    """Score the active epsilon-mixture objective once per candidate pool."""
    s = search_config(config)
    epsilon = float(s["design_epsilon"])
    parameter_weight = float(s["parameter_information_weight"])
    samples = int(s["info_samples"] if information_samples is None else information_samples)
    n_draws = int(s["response_draws"] if response_draws is None else response_draws)
    if n_draws < 1:
        raise ValueError("At least one response-feature draw is required.")
    mean, std = response_model.predict(programs)
    valid = np.asarray(response_model.valid_probability(programs), float)
    novelty = np.asarray(response_model.novelty(programs), float)
    if (valid.shape != (len(programs),) or not np.isfinite(valid).all()
            or np.any(valid < 0) or np.any(valid > 1)):
        raise ValueError("Eligibility forecasts must be probabilities in [0,1].")
    parameter_indices = getattr(bank, "design_indices", None)
    parameter_marginal = parameter_indices is not None
    if parameter_weight > 0 and not parameter_marginal:
        raise ValueError("Parameter-information acquisition requires a posterior parameter design view.")
    parameter_mean = parameter_std = None
    grid_id = None
    if parameter_marginal:
        parameter_indices = np.asarray(parameter_indices, int)
        response_indices = getattr(response_model, "parameter_design_indices", None)
        if (response_indices is None or
                not np.array_equal(parameter_indices, np.asarray(response_indices, int))):
            raise ValueError("Acquisition bank and DKL must use exactly the same parameter nodes.")
        grid_id = getattr(bank, "grid_id", None)
        if (grid_id is not None and
                grid_id != getattr(response_model, "parameter_grid_id", None)):
            raise ValueError("Acquisition bank and DKL use different functional-parameter grids.")
        draws = np.asarray(response_model.sample_parameter_features(
            programs, n_draws, np.random.default_rng(int(response_seed))), float)
        expected_shape = (len(programs), n_draws, len(HYPOTHESIS_NAMES), parameter_indices.shape[1])
        if draws.shape != expected_shape:
            raise ValueError("Expected parameter feature draws with shape (programs,draws,hypotheses,nodes).")
        # These four summaries are display-only. Information uses every joint
        # parameter-node draw and the full within-hypothesis mixture below.
        parameter_mean = draws.mean(axis=(1, 3))
        parameter_std = draws.std(axis=(1, 3))
        information_features = draws.reshape(-1, len(HYPOTHESIS_NAMES), parameter_indices.shape[1])
    else:
        if (getattr(response_model, "parameter_design_indices", None) is not None or
                config.get("functional_parameters", {}).get("enabled", False)):
            raise ValueError("V7 acquisition requires a posterior parameter design view.")
        draws = response_model.sample_features(
            programs, n_draws, np.random.default_rng(int(response_seed)))
        draws = np.asarray(draws, float)
        if draws.shape != (len(programs), n_draws, len(HYPOTHESIS_NAMES)):
            raise ValueError("Expected joint feature draws with shape (programs,draws,hypotheses).")
        information_features = draws.reshape(-1, len(HYPOTHESIS_NAMES))
    if np.any(~np.isfinite(draws)) or np.any(draws < 0):
        raise ValueError("Acquisition requires finite nonnegative response-feature draws.")
    projection = float(getattr(response_model, "_last_projection_fraction", 0.))
    # Omitting the new keyword at zero retains the legacy bank-call contract.
    # The real parameter bank resolves the same config.search setting at zero.
    extra = {"parameter_information_weight": parameter_weight} if parameter_weight > 0 else {}
    details = bank.information_gain(
        information_features, np.random.default_rng(int(information_seed)),
        n_samples=samples, design_weights=bank.design_weights(epsilon), return_details=True, **extra)
    information = np.asarray(details["information_nats"]).reshape(len(programs), n_draws).mean(1)
    raw = np.asarray(details["raw_information_nats"]).reshape(len(programs), n_draws).mean(1)
    terms = np.asarray(details["per_hypothesis_contributions_nats"]).reshape(
        len(programs), n_draws, len(HYPOTHESIS_NAMES)).mean(1)
    parameter_information = np.zeros_like(information)
    parameter_raw = np.zeros_like(information)
    parameter_terms = np.zeros_like(terms)
    parameter_conditional = np.zeros_like(terms)
    if parameter_weight > 0:
        for key in ("parameter_information_nats", "raw_parameter_information_nats",
                    "per_hypothesis_parameter_contributions_nats", "combined_information_nats"):
            if key not in details:
                raise ValueError("Joint acquisition bank omitted " + key)
        parameter_information = np.asarray(details["parameter_information_nats"]).reshape(len(programs), n_draws).mean(1)
        parameter_raw = np.asarray(details["raw_parameter_information_nats"]).reshape(len(programs), n_draws).mean(1)
        parameter_terms = np.asarray(details["per_hypothesis_parameter_contributions_nats"]).reshape(
            len(programs), n_draws, len(HYPOTHESIS_NAMES)).mean(1)
        parameter_conditional = np.asarray(details["per_hypothesis_parameter_information_nats"]).reshape(
            len(programs), n_draws, len(HYPOTHESIS_NAMES)).mean(1)
    combined = information + parameter_weight * parameter_information
    combined_raw = raw + parameter_weight * parameter_raw
    if parameter_weight > 0:
        reported_combined = np.asarray(details["combined_information_nats"]).reshape(len(programs), n_draws).mean(1)
        if not np.allclose(combined, reported_combined, rtol=1e-10, atol=1e-12):
            raise ValueError("Joint acquisition components do not sum to the combined objective.")
    active = dict(information=information, acquisition=valid*combined, raw=raw,
                  contributions=terms, details=details,
                  parameter_information=parameter_information, parameter_raw=parameter_raw,
                  parameter_contributions=parameter_terms, parameter_conditional=parameter_conditional,
                  combined_information=combined, combined_raw=combined_raw,
                  combined_contributions=terms+parameter_weight*parameter_terms)
    if not np.isfinite(active["acquisition"]).all():
        raise RuntimeError("Nonfinite design-information acquisition.")
    return dict(mean=mean, std=std, valid=valid, novelty=novelty,
                active=active, epsilon=epsilon, parameter_information_weight=parameter_weight,
                information_seed=int(information_seed), response_seed=int(response_seed),
                response_draws=n_draws, projection_fraction=projection,
                parameter_marginalization=parameter_marginal,
                parameter_design_indices=(None if parameter_indices is None else parameter_indices.tolist()),
                parameter_grid_id=grid_id,
                parameter_feature_mean=parameter_mean,
                parameter_feature_std=parameter_std)


def _design_row_fields(scored, index):
    active = scored["active"]
    detail = active["details"]
    parameter_weight = scored["parameter_information_weight"]
    information = float(active["information"][index])
    parameter_information = float(active["parameter_information"][index])
    combined = float(active["combined_information"][index])
    family = lambda values: {name: float(value) for name, value in zip(HYPOTHESIS_NAMES, values)}
    return {
        "acquisition": float(active["acquisition"][index]),
        "expected_information_nats": information,
        "expected_design_information_nats": information,
        "expected_hypothesis_information_nats": information,
        "expected_parameter_information_nats": parameter_information,
        "weighted_expected_parameter_information_nats": parameter_weight*parameter_information,
        "expected_joint_design_information_nats": combined,
        "expected_combined_design_information_nats": combined,
        "parameter_information_weight": parameter_weight,
        "parameter_information_evaluated": bool(detail.get("parameter_information_evaluated", parameter_weight > 0)),
        "parameter_information_raw_nats": float(active["parameter_raw"][index]),
        "parameter_information_clipping_delta_nats": parameter_information-float(active["parameter_raw"][index]),
        "combined_information_raw_nats": float(active["combined_raw"][index]),
        "combined_information_clipping_delta_nats": combined-float(active["combined_raw"][index]),
        "information_raw_nats": float(active["raw"][index]),
        "information_clipping_delta_nats": float(active["information"][index] - active["raw"][index]),
        "per_hypothesis_information_contributions_nats": active["contributions"][index].tolist(),
        "design_information_contributions": {
            name: float(value) for name, value in zip(
                HYPOTHESIS_NAMES, active["contributions"][index])},
        "per_hypothesis_parameter_contributions_nats": active["parameter_contributions"][index].tolist(),
        "per_hypothesis_parameter_information_nats": active["parameter_conditional"][index].tolist(),
        "parameter_information_contributions": family(active["parameter_contributions"][index]),
        "weighted_parameter_information_contributions": family(parameter_weight*active["parameter_contributions"][index]),
        "combined_design_information_contributions": family(active["combined_contributions"][index]),
        "information_contribution_note": "Raw q-weighted Monte Carlo terms may be negative. Hypothesis and parameter sums plus their clipping deltas give their separate information terms; the combined objective is hypothesis information plus lambda times parameter information.",
        "parameter_entropy_nats": float(detail.get("parameter_entropy_nats", 0.)),
        "per_hypothesis_parameter_entropy_nats": detail.get("per_hypothesis_parameter_entropy_nats", [0.]*len(HYPOTHESIS_NAMES)),
        "combined_information_upper_bound_nats": float(detail.get("combined_information_upper_bound_nats", detail["design_entropy_nats"])),
        "scientific_weights_before": detail["scientific_weights"],
        "design_weights_before": detail["design_weights"],
        "design_epsilon": scored["epsilon"],
        "scientific_entropy_nats": float(detail["scientific_entropy_nats"]),
        "design_entropy_nats": float(detail["design_entropy_nats"]),
        "information_sample_counts": detail["sample_counts"],
        "information_samples_requested": detail["n_samples_requested"],
        "information_samples_used": detail["n_samples_used"],
        "information_mc_seed": scored["information_seed"],
        "response_mc_seed": scored["response_seed"],
        "response_feature_draws": scored["response_draws"],
        "predicted_validity": float(scored["valid"][index]),
        "predicted_features": np.asarray(scored["mean"][index]).tolist(),
        "predicted_feature_std": np.asarray(scored["std"][index]).tolist(),
        "reference_feature_scope": ("Fixed reference definitions for diagnostics only" if scored["parameter_marginalization"]
                                    else "Scientific functional definitions"),
        "functional_parameter_marginalization": scored["parameter_marginalization"],
        "parameter_grid_id": scored["parameter_grid_id"],
        "parameter_design_indices": scored["parameter_design_indices"],
        "parameter_design_scope": ("Posterior representatives; full-grid evidence is unchanged" if scored["parameter_marginalization"] else None),
        "predicted_parameter_average_features": (None if scored["parameter_feature_mean"] is None else
                                                 scored["parameter_feature_mean"][index].tolist()),
        "predicted_parameter_average_feature_std": (None if scored["parameter_feature_std"] is None else
                                                    scored["parameter_feature_std"][index].tolist()),
        "parameter_average_feature_scope": ("Display-only average over response draws and posterior representatives; acquisition uses the complete mixture"
                                            if scored["parameter_marginalization"] else None),
        "novelty": float(scored["novelty"][index]),
        "response_projection_fraction": scored["projection_fraction"],
        "acquisition_focus": "global",
        "selection_objective": ("eligibility_probability_times_weighted_hypothesis_parameter_information" if parameter_weight > 0 else
                                "eligibility_probability_times_design_weighted_hypothesis_information"),
    }


def _operation_metadata(base, change):
    """Combine genetic lineage without overwriting earlier repair events."""
    result = copy.deepcopy(base)
    previous_events = copy.deepcopy(result.get("operator_events", []))
    previous_repairs = copy.deepcopy(result.get("duration_repairs", []))
    if not previous_repairs and result.get("duration_repair") is not None:
        previous_repairs.append(copy.deepcopy(result["duration_repair"]))
    result.update(copy.deepcopy(change))
    result["operator_events"] = previous_events + copy.deepcopy(change.get("operator_events", []))
    new_repairs = copy.deepcopy(change.get("duration_repairs", []))
    if not new_repairs and change.get("duration_repair") is not None:
        new_repairs.append(copy.deepcopy(change["duration_repair"]))
    result["duration_repairs"] = previous_repairs + new_repairs
    result["duration_bounds_applied"] = bool(
        base.get("duration_bounds_applied", False) or change.get("duration_bounds_applied", False))
    result["approximation_rmse"] = max(
        float(base.get("approximation_rmse", 0.)), float(change.get("approximation_rmse", 0.)))
    return result


# V7 implementation: search-04
from __future__ import annotations

def _rank_score(row, tolerance, acquisition=None):
    value = float(row["acquisition"] if acquisition is None else acquisition)
    if value <= tolerance:
        return (0., float(row["predicted_validity"])*float(row["novelty"]))
    return (value, float(row["novelty"]))


def propose_informative(archive_protocols, observed_keys, response_model, bank,
                       grammar_name, config, seed, round_index, on_generation=None):
    """Run a fixed-state inner GA under current epsilon-mixture information.

    Archived commands seed mutated starting candidates; an already measured
    deterministic action is never assigned fresh observation information.
    Tournament parents and offspring are scored under the same frozen scientific
    bank, design weights and joint response model. One physical action is chosen.
    """
    if grammar_name not in GRAMMARS:
        raise ValueError("Unknown fixed grammar")
    s = search_config(config)
    population = int(s["population_size"])
    generations = int(s["ga_generations"])
    if int(s["batch_size"]) != 1:
        raise ValueError("The sequential discovery study selects exactly one experiment per round.")
    if population < 2 or generations < 1:
        raise ValueError("Require population_size >=2 and ga_generations >=1.")
    finalist_count = int(s["finalist_count"])
    if finalist_count < 0:
        raise ValueError("finalist_count must be nonnegative; zero disables reranking.")
    rng = np.random.default_rng(int(seed)+100003*int(round_index)+1000*GRAMMARS.index(grammar_name))
    score_seed = int(seed)+500003*int(round_index)+29
    response_seed = score_seed+17
    observed = set(observed_keys)
    scores, rows = {}, []
    rejected = 0
    tolerance = float(s["information_tie_tolerance"])

    def normalized(program):
        nonlocal rejected
        try:
            p = normalize_program(program, config)
            if p["grammar"] != grammar_name or not admissible_program(p, config):
                rejected += 1
                return None
            return with_readout(p, config, rng)
        except (ValueError, FloatingPointError, OverflowError):
            rejected += 1
            return None

    def eligible(p):
        return (physical_program_key(p) not in observed
                and observation_key(p, config) not in observed)

    def score(programs, metadata, generation):
        new, meta, seen_here = [], [], set()
        for p, m in zip(programs, metadata):
            key = action_key(p, config)
            if eligible(p) and key not in scores and key not in seen_here:
                new.append(p); meta.append(m); seen_here.add(key)
        if not new:
            return
        scored = _design_scores(
            new, response_model, bank, config,
            information_seed=score_seed, response_seed=response_seed)
        for index, (p, m) in enumerate(zip(new, meta)):
            key = action_key(p, config)
            row = dict(
                candidate_id=f"{grammar_name}_seed{seed}_r{round_index:03d}_p{len(rows):05d}",
                grammar=grammar_name, method="DKL-GA", round=int(round_index),
                ga_generation=int(generation), seed=int(seed), protocol=copy.deepcopy(p),
                physical_program_key=physical_program_key(p),
                observation_key=observation_key(p, config), protocol_key=key, action_key=key,
                observation_time_s=observation_time(p, config),
                dkl_active=True, exact_current_features=False,
                known_charge_gate=known_current_gate(p, config) is not None,
                selected=False, selected_rank=None, evaluated=False,
                eligible_new_evaluation=True, observed_parent=False,
                selection_reason="not_selected", acquisition_stage="screening",
                finalist_reranked=False, **_design_row_fields(scored, index), **m)
            row["screening_acquisition"] = row["acquisition"]
            row["screening_expected_information_nats"] = row["expected_information_nats"]
            row["screening_expected_parameter_information_nats"] = row["expected_parameter_information_nats"]
            row["screening_expected_combined_design_information_nats"] = row["expected_combined_design_information_nats"]
            scores[key] = row
            rows.append(row)

    archive, archived_keys = [], set()
    for entry in archive_protocols:
        p0 = entry.get("protocol", entry) if isinstance(entry, dict) else entry
        p = normalized(p0)
        if p is not None:
            key = physical_program_key(p)
            if key not in archived_keys:
                archive.append(p); archived_keys.add(key)

    def fresh_random():
        for _ in range(1000):
            p = normalized(sample_protocol(grammar_name, config, rng))
            if p is not None and eligible(p):
                return p
        raise RuntimeError("Unable to generate a new admissible waveform under current bounds")

    starters, starter_meta, starter_keys = [], [], set()
    seed_target = min(population, int(math.floor(population*float(s["archive_seed_fraction"]))))
    seeded = seed_attempts = attempts = 0
    archive_order = rng.permutation(len(archive)) if archive else []
    while len(starters) < population and attempts < population*200:
        attempts += 1
        if archive and seeded < seed_target and seed_attempts < max(20, seed_target*12):
            parent_program = archive[int(archive_order[seed_attempts % len(archive)])]
            seed_attempts += 1
            try:
                child, change = mutate_protocol(parent_program, config, rng)
            except (ValueError, FloatingPointError, OverflowError):
                rejected += 1
                continue
            p = normalized(child)
            metadata = _operation_metadata(
                dict(operator="archive_seed", parents=[physical_program_key(parent_program)],
                     seeded_from_observed_archive=True, approximation_rmse=0.), change)
            metadata["operator"] = "archive_seed+" + str(change["operator"])
            is_seed = True
        else:
            p = fresh_random()
            metadata = dict(operator="initial_population", parents=[], approximation_rmse=0.,
                            seeded_from_observed_archive=False, operator_events=[])
            is_seed = False
        if p is None or not eligible(p):
            continue
        key = action_key(p, config)
        if key in starter_keys:
            continue
        starters.append(p); starter_meta.append(metadata); starter_keys.add(key)
        seeded += int(is_seed)
    if len(starters) < population:
        raise RuntimeError("Insufficient distinct admissible candidates for the initial GA population.")
    score(starters, starter_meta, 0)
    if on_generation is not None:
        on_generation(dict(ga_generation=0, candidate_count=len(rows)))
    rank_value = lambda row: _rank_score(row, tolerance)
    parents = sorted(scores.values(), key=rank_value, reverse=True)[:population]

    def parent():
        count = min(int(s["tournament_size"]), len(parents))
        picks = rng.choice(len(parents), size=count, replace=False)
        return max((parents[int(index)] for index in picks), key=rank_value)

    for generation in range(1, generations+1):
        offspring, metas, local_seen = [], [], set()
        attempts = 0
        while len(offspring) < population and attempts < population*200:
            attempts += 1
            if rng.random() < float(s["immigrant_fraction"]):
                child = fresh_random()
                metadata = dict(operator="random_immigrant", parents=[], approximation_rmse=0.,
                                operator_events=[])
            else:
                pa = parent()
                child = copy.deepcopy(pa["protocol"])
                metadata = dict(operator="copy", parents=[pa["physical_program_key"]],
                                approximation_rmse=0., operator_events=[])
                try:
                    if rng.random() < float(s["crossover_probability"]):
                        pb = parent()
                        child, cross = crossover_protocol(child, pb["protocol"], config, rng)
                        metadata = _operation_metadata(metadata, cross)
                        metadata["parents"].append(pb["physical_program_key"])
                    if rng.random() < float(s["mutation_probability"]):
                        previous = metadata["operator"]
                        child, change = mutate_protocol(child, config, rng)
                        metadata = _operation_metadata(metadata, change)
                        metadata["operator"] = (previous+"+"+change["operator"]
                                                if previous.startswith("crossover") else change["operator"])
                except (ValueError, FloatingPointError, OverflowError):
                    rejected += 1
                    continue
            child = normalized(child)
            if child is None:
                continue
            if rng.random() < .25:
                old_readout = observation_time(child, config)
                child = with_readout(
                    child, config, value=float(rng.choice(config["experiment"]["readout_times_s"])))
                metadata["operator"] += "+readout_mutation"
                metadata.setdefault("operator_events", []).append(
                    dict(operator="readout_mutation", before_s=old_readout,
                         after_s=observation_time(child, config),
                         changed=old_readout != observation_time(child, config)))
            key = action_key(child, config)
            if not eligible(child) or key in scores or key in local_seen:
                continue
            offspring.append(child); metas.append(metadata); local_seen.add(key)
        if not offspring:
            break
        score(offspring, metas, generation)
        parents = sorted([*parents, *(scores[action_key(p, config)] for p in offspring)],
                         key=rank_value, reverse=True)[:population]
        if on_generation is not None:
            on_generation(dict(ga_generation=generation, candidate_count=len(rows)))

    available = sorted(rows, key=rank_value, reverse=True)
    if not available:
        raise RuntimeError("No new programs after physical/prefix deduplication.")
    for rank, row in enumerate(available, 1):
        row["screening_pool_rank"] = rank
    hypothesis_only_order = sorted(available, key=lambda row: _rank_score(
        row, tolerance, acquisition=row["predicted_validity"]*row["screening_expected_information_nats"]), reverse=True)
    for rank, row in enumerate(hypothesis_only_order, 1):
        row["screening_hypothesis_only_pool_rank"] = rank
        row["hypothesis_only_rank_scope"] = "Same joint-search candidate pool and screening draws; not a separately run hypothesis-only campaign."
    choices = available
    if finalist_count:
        choices = available[:min(finalist_count, len(available))]
        final_samples = int(s["finalist_info_samples"])
        if final_samples < int(s["info_samples"]):
            raise ValueError("Finalist predictive-sample budget must be at least the screening budget.")
        final_draws = s["finalist_response_draws"]
        final_draws = int(s["response_draws"] if final_draws is None else final_draws)
        scored = _design_scores(
            [row["protocol"] for row in choices], response_model, bank, config,
            information_seed=score_seed+900000007, response_seed=response_seed+900000011,
            information_samples=final_samples, response_draws=final_draws)
        for index, row in enumerate(choices):
            fields = _design_row_fields(scored, index)
            row["finalist_diagnostics"] = fields
            row["acquisition_stage"] = "independent_finalist_rerank"
            row["finalist_reranked"] = True
            # All acquisition components must come from the independent rerank;
            # screening fields remain separately named above.
            row.update(fields)
        choices = sorted(choices, key=rank_value, reverse=True)
        for rank, row in enumerate(choices, 1):
            row["finalist_rank"] = rank
    for row in rows:
        row["eligible_for_final_choice"] = any(row is candidate for candidate in choices)
    chosen = choices[0]
    chosen["selected"] = True
    chosen["selected_rank"] = 1
    if float(s["parameter_information_weight"]) > 0:
        chosen["selection_reason"] = ("coverage_tie_no_joint_information" if chosen["acquisition"] <= tolerance else
                                      "expected_weighted_hypothesis_parameter_information")
    else:
        chosen["selection_reason"] = ("coverage_tie_no_hypothesis_information" if chosen["acquisition"] <= tolerance else
                                      "expected_design_hypothesis_information")
    chosen["archive_seed_count"] = seeded
    chosen["rejected_inadmissible_proposals"] = int(rejected)
    chosen["candidate_pool_size"] = len(rows)
    chosen["ranking_note"] = (
        "Pool ranks use screening resolution. Finalist ranks use independent higher-budget epsilon-mixture scores.")
    return [copy.deepcopy(chosen["protocol"])], rows


# V7 implementation: reporting-01
"""Incremental records and diagnostics for active waveform hypothesis tests."""
from __future__ import annotations
import hashlib
import gzip
import importlib.metadata
import json
import os
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd




REPORT_HYPOTHESIS_NAMES = list(HYPOTHESIS_NAMES)
REPORT_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
PARAMETER_LABELS = {"amplitude": "Rate scale", "onset_voltage_V": "Onset voltage",
                    "zero_voltage_V": "Second voltage zero", "root_low_V": "Low voltage zero",
                    "root_mid_V": "Middle voltage zero", "root_high_V": "High voltage zero",
                    "charge_gate_Ah": "Charge threshold", "memory_tau_s": "Memory time (tau)"}
HYPOTHESIS_LABELS = {"c042": "C042", "c008": "C008", "charge_gated": "Charge-gated", "memory": "Memory"}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(json_safe(value), allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    result = []
    for index, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(f"Incomplete JSON journal at {path.name}, row {index+1}; preserve the original before repair") from exc
    return result


def environment_info():
    versions = {}
    for package in ["numpy", "scipy", "pandas", "matplotlib", "torch", "pybamm", "pybammsolvers", "casadi", "nbformat"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


class RunJournal:
    def __init__(self, run_dir, config, resume=False):
        self.run_dir = Path(run_dir)
        if (self.run_dir / "evaluations.jsonl").exists() and not resume:
            raise ValueError("This run already contains observations. Use a fresh RUN_ID or set RESUME_RUN_DIR explicitly.")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for folder in ["traces", "figures", "posteriors", "source_code", "candidate_pools"]:
            (self.run_dir / folder).mkdir(exist_ok=True)
        self.records = read_jsonl(self.run_dir / "evaluations.jsonl")
        self.proposals = read_jsonl(self.run_dir / "proposals.jsonl")
        # Only selected candidates stay in memory; complete populations are
        # preserved in compressed round files, including all program genomes.
        self.pool_index = read_jsonl(self.run_dir / "candidate_pool_index.jsonl")
        self.proposal_count = sum(int(r["rows"]) for r in self.pool_index)
        self.history = read_jsonl(self.run_dir / "posterior_history.jsonl")
        self.by_id = {r["candidate_id"]: r for r in self.records}
        self.config = config
        if resume and (self.run_dir / "manifest.json").exists():
            self.manifest = json.loads((self.run_dir / "manifest.json").read_text())
        else:
            self.manifest = {"schema_version": config.get("schema_version", "active-hypotheses-7.0"), "run_id": self.run_dir.name,
                             "created_utc": datetime.now(timezone.utc).isoformat(), "status": "started"}
        save_json(self.run_dir / "config.json", config)
        save_json(self.run_dir / "environment.json", environment_info())
        self.checkpoint("started" if not resume else "resumed")

    def save_observation(self, record, trace):
        cid = record["candidate_id"]
        if cid in self.by_id:
            raise ValueError("Refusing to append the same observation twice: " + cid)
        if trace:
            path = self.run_dir / "traces" / (cid + ".npz")
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **{k: np.asarray(v) for k, v in trace.items()})
            tmp.replace(path)
            record["trace_path"] = "traces/" + cid + ".npz"
            record["trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # A complete trace is durable before the observation row is appended.
        append_json(self.run_dir / "evaluations.jsonl", record)
        safe = json_safe(record)
        self.records.append(safe)
        self.by_id[cid] = safe
        self.checkpoint("running")

    def save_proposals(self, rows):
        if not rows:
            return
        groups = {}
        for row in rows:
            groups.setdefault((row["campaign"], int(row["round"])), []).append(row)
        known = {(r["campaign"], int(r["round"])) for r in self.pool_index}
        selected_ids = {r["candidate_id"] for r in self.proposals}
        for (campaign, round_index), values in groups.items():
            if (campaign, round_index) not in known:
                path = self.run_dir / "candidate_pools" / f"{campaign}_r{round_index:04d}.jsonl.gz"
                temp = path.with_name(path.name + ".tmp")
                with gzip.open(temp, "wt", encoding="utf-8") as out:
                    for row in values:
                        out.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
                temp.replace(path)
                item = dict(campaign=campaign, round=round_index, rows=len(values),
                            path=path.relative_to(self.run_dir).as_posix(),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                append_json(self.run_dir / "candidate_pool_index.jsonl", item)
                self.pool_index.append(item)
                self.proposal_count += len(values)
            for row in values:
                if row.get("selected") and row["candidate_id"] not in selected_ids:
                    append_json(self.run_dir / "proposals.jsonl", row)
                    self.proposals.append(json_safe(row))
                    selected_ids.add(row["candidate_id"])

    def save_posterior(self, snapshot):
        identity = (snapshot["campaign"], snapshot["round"])
        if any((h["campaign"], h["round"]) == identity for h in self.history):
            return

        snapshot = persist_posterior_weights(dict(snapshot), self.run_dir)
        append_json(self.run_dir / "posterior_history.jsonl", snapshot)
        self.history.append(json_safe(snapshot))
        save_json(self.run_dir / "posteriors" / (snapshot["campaign"] + ".json"), snapshot)

    def checkpoint(self, status, **extra):
        counts = {
            "actual_simulator_calls": sum(bool(r.get("actual_simulation", True)) for r in self.records),
            "eligible_damage_observations": sum(bool(r.get("eligible_damage")) for r in self.records),
            "learning_observations": sum(bool(r.get("used_for_learning")) for r in self.records),
            "heldout_observations": sum(r.get("stage") == "heldout" for r in self.records),
            "observations": len(self.records), "proposals": self.proposal_count,
            "selected_proposal_rows": len(self.proposals),
            "candidate_pool_files": len(self.pool_index),
        }
        self.manifest.update(status=status, updated_utc=datetime.now(timezone.utc).isoformat(), **counts, **extra)
        save_json(self.run_dir / "manifest.json", self.manifest)
        return self.manifest


# V7 implementation: reporting-02
from __future__ import annotations

def _flatten_record(r):
    excluded = {"protocol", "features", "predicted_features", "hypothesis_predictions_before", "response_diagnostics"}
    out = {k: v for k, v in r.items() if k not in excluded and not isinstance(v, (list, dict))}
    for name, value in zip(REPORT_HYPOTHESIS_NAMES, r.get("features", [])):
        out["F_" + name] = value
    for name, value in r.get("frozen_predictions_mAh", {}).items():
        out["frozen_mAh_" + name] = value
    for name, value in zip(r.get("baseline_feature_names", []), r.get("baseline_features", [])):
        out["baseline_F_" + name] = value
    pred = r.get("hypothesis_predictions_before") or {}
    for name, mean in zip(REPORT_HYPOTHESIS_NAMES, pred.get("mean", [])):
        out["predicted_y_" + name] = mean
    for name, std in zip(REPORT_HYPOTHESIS_NAMES, pred.get("std", [])):
        out["predicted_y_std_" + name] = std
    return out


def _unique_program_rows(rows):
    """Deduplicate deterministic programs for descriptive statistical reporting."""
    result, seen = [], set()
    for row in rows:
        key = row.get("physical_program_key", row["candidate_id"])
        keys = {key, row.get("observation_key", key)}
        if not keys.intersection(seen):
            seen.update(keys)
            result.append(row)
    return result


def heldout_adequacy(journal, cfg):
    """Reconstruct each frozen final bank and check genuinely held-out programs.

    Rebuilding from unique eligible training rows also makes reporting independent
    of whether a posterior-history write was interrupted. Held-out outcomes are
    never passed to fit. The predictive intervals are Monte Carlo quantiles of
    the actual positive-slope predictive distribution, not normal error bars.
    """

    parametric = bool(cfg.get("functional_parameters", {}).get("enabled", False))




    sample_count = 1024 if cfg["profile"] == "LIGHT" else 2048
    interval_level = .90
    result = {
        "scope": "Held out from each campaign's fitted hypotheses; not independent cell-population replicates",
        "outcome_units": "y = log1p(gross deposition at planned readout [mAh] / damage_scale_mAh)",
        "conditioning": "Measured waveform functionals evaluated over the declared parameter grid; the full within-family posterior is frozen at the end of adaptive learning" if parametric else "Measured waveform features; hypothesis parameters frozen at the end of adaptive learning",
        "predictive_interval_level": interval_level,
        "predictive_interval_method": "Central quantiles of draws from the integrated positive-slope predictive law",
        "predictive_draws_per_model": sample_count,
        "likelihood_support_note": "The Gaussian working discrepancy on transformed damage permits negative predictive values; below-zero probability is reported as a model-adequacy diagnostic.",
        "campaigns": {},
    }
    plotted = []
    banks = {}
    for campaign in sorted({r["campaign"] for r in journal.records}):
        rows = [r for r in journal.records if r["campaign"] == campaign]
        training = _unique_program_rows([
            r for r in rows if r.get("used_for_learning") and r.get("eligible_damage")
            and r.get("stage") != "heldout"])
        training_keys = {key for r in training for key in (r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"]))}
        y_train = np.asarray([r["outcome_y"] for r in training], float)
        if parametric:
            bank = ParametricHypothesisBank(cfg)
            if training:
                F_train = np.stack([load_parameter_features(r, journal.run_dir, cfg) for r in training])
                bank.fit(F_train, y_train)
        else:
            F_train = np.asarray([r["features"] for r in training], float).reshape(-1, 4)
            bank = HypothesisBank(cfg).fit(F_train, y_train)
        banks[campaign] = bank
        heldout = _unique_program_rows([
            r for r in rows if r.get("stage") == "heldout" and r.get("eligible_damage")])
        overlap = [r for r in heldout if {r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"])}.intersection(training_keys)]
        heldout = [r for r in heldout if r not in overlap]
        detail = {
            "n_unique_training_programs": len(training),
            "n_unique_eligible_heldout_programs": len(heldout),
            "excluded_training_overlap": len(overlap),
            "relative_model_probabilities": dict(zip(REPORT_HYPOTHESIS_NAMES, bank.weights.tolist())),
            "model_checks": {},
            "interpretation": "Relative posterior concentration is not a predictive-adequacy test.",
            "eligible_by_waveform_family": {family: sum(r.get("heldout_waveform_family", r.get("grammar")) == family for r in heldout)
                                             for family in cfg.get("grammars", [])},
            "eligible_by_physical_regime": {str(j): sum(str(r.get("heldout_stratum", "")) == str(j) for r in heldout)
                                             for j in range(4)},
        }
        if heldout:
            F = (np.stack([load_parameter_features(r, journal.run_dir, cfg) for r in heldout])
                 if parametric else np.asarray([r["features"] for r in heldout], float))
            y = np.asarray([r["outcome_y"] for r in heldout], float)
            # This seed is a reporting Monte Carlo seed, not a cell-population draw.
            seed = int(hashlib.sha256(campaign.encode()).hexdigest()[:8], 16)
            checks = bank.predictive_check(F, y, n_samples=sample_count,
                                           rng=np.random.default_rng(seed), level=interval_level)
            draws = bank.predictive_samples(F, n_samples=sample_count,
                                            rng=np.random.default_rng(seed))
            lower, upper = np.quantile(draws, [(1-interval_level)/2, (1+interval_level)/2], axis=2)
            means, stds = bank.predict(F)
            detail["model_checks"] = checks
            detail["predictive_sampling_seed"] = seed
            mismatch = []
            for index, row in enumerate(heldout):
                stored = row.get("hypothesis_predictions_before", {}).get("mean")
                if stored is not None:
                    mismatch.append(float(np.max(np.abs(np.asarray(stored)-means[index]))))
            detail["max_abs_difference_from_logged_predictive_mean"] = max(mismatch, default=None)
            plotted.append({"campaign": campaign, "rows": heldout, "y": y,
                            "mean": means, "std": stds, "lower": lower, "upper": upper})
        else:
            detail["interpretation"] = "No eligible held-out observations; predictive adequacy remains untested."
        result["campaigns"][campaign] = detail
    all_heldout = [r for part in plotted for r in part["rows"]]
    result["eligible_heldout_rows_across_campaigns"] = len(all_heldout)
    result["unique_heldout_physical_programs_across_campaigns"] = len(_unique_program_rows(all_heldout))
    save_json(journal.run_dir / "adequacy.json", result)
    return result, plotted, banks


def response_forecast_metrics(journal, cfg):
    """Check frozen prospective response/validity forecasts on held-out programs.

    Failed probes score the validity predictor but never enter completed-response
    RMSE or coverage. Exact current-command descriptors are reported separately
    so that their analytic accuracy is not credited to DKL.
    """
    metrics = []
    validity = {
        "scope": "Unique held-out programs within each campaign; model frozen before held-out outcomes",
        "target": "Valid completed probe with an eligible damage observation",
        "forecast_model": "Regularized Bayesian logistic validity model using command summaries and DKL latent features; Laplace predictive approximation",
        "calibrated": False,
        "interpretation": "Descriptive held-out checks, not a calibrated cell-population failure probability. Small held-out samples cannot establish calibration.",
        "log_score_clip_epsilon": 1e-12,
        "response_interval": "q05 to q95 of the conditional completed-response forecast",
        "response_feature_scope": "The original four frozen reference functionals; learned-parameter outputs are checked separately in dkl_parameter_response_metrics.csv",
        "response_interval_roundoff_tolerance": "1e-9 * max(1, abs(observed feature))",
        "campaigns": {},
    }
    for campaign in sorted({r["campaign"] for r in journal.records}):
        rows = [r for r in journal.records if r["campaign"] == campaign]
        train_keys = {key for r in rows if r.get("stage") != "heldout"
                      for key in (r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"]))}
        holdout = _unique_program_rows([r for r in rows if r.get("stage") == "heldout"])
        overlap = [r for r in holdout if {r.get("physical_program_key", r["candidate_id"]), r.get("observation_key", r["candidate_id"])}.intersection(train_keys)]
        holdout = [r for r in holdout if r not in overlap]
        scored, responses = [], []
        missing_validity = malformed_response = 0
        for row in holdout:
            p = row.get("predicted_validity")
            if p is not None and np.isfinite(p) and 0 <= float(p) <= 1:
                actual = bool(row.get("completed", row.get("eligible_damage", False))) and bool(row.get("eligible_damage"))
                scored.append((float(p), float(actual)))
            else:
                missing_validity += 1
            if not row.get("eligible_damage"):
                continue
            pred = row.get("response_prediction_before") or {}
            vectors = [np.asarray(pred.get(k, []), float) for k in ("mean", "std", "q05", "q95")]
            actual_features = np.asarray(row.get("features", []), float)
            if (any(v.shape != (4,) or np.any(~np.isfinite(v)) for v in vectors)
                    or actual_features.shape != (4,) or np.any(~np.isfinite(actual_features))
                    or np.any(vectors[1] < 0) or np.any(vectors[2] > vectors[3])):
                malformed_response += 1
                continue
            exact = known_current_gate(row["protocol"], cfg) is not None
            responses.append({"actual": actual_features, "mean": vectors[0], "std": vectors[1],
                              "q05": vectors[2], "q95": vectors[3], "exact": exact})
        detail = {
            "n_unique_heldout_programs": len(holdout), "n_validity_scored": len(scored),
            "n_missing_or_invalid_validity_forecasts": missing_validity,
            "n_completed_response_scored": len(responses),
            "n_missing_or_malformed_eligible_response_forecasts": malformed_response,
            "excluded_training_overlap": len(overlap),
            "small_sample": len(scored) < 30,
            "calibrated": False,
        }
        if scored:
            pp, yy = np.asarray(scored, float).T
            clipped = np.clip(pp, 1e-12, 1-1e-12)
            log_score = yy*np.log(clipped)+(1-yy)*np.log1p(-clipped)
            detail.update(brier_score=float(np.mean((pp-yy)**2)),
                          mean_log_predictive_density=float(np.mean(log_score)),
                          log_loss=float(-np.mean(log_score)),
                          mean_predicted_validity=float(np.mean(pp)),
                          observed_valid_fraction=float(np.mean(yy)),
                          n_actual_valid=int(yy.sum()), n_actual_invalid=int(len(yy)-yy.sum()))
        else:
            detail.update(brier_score=None, mean_log_predictive_density=None, log_loss=None,
                          interpretation="No prospective held-out validity forecasts available.")
        validity["campaigns"][campaign] = detail
        for subset in ("all_completed", "requires_response_forecast", "known_charge_gate"):
            for k, name in enumerate(REPORT_HYPOTHESIS_NAMES):
                part = [r for r in responses if subset == "all_completed"
                        or (subset == "known_charge_gate" and k == 2 and r["exact"])
                        or (subset == "requires_response_forecast" and not (k == 2 and r["exact"]))]
                metric = {"campaign": campaign, "feature": name, "subset": subset,
                          "n": len(part), "units": FEATURE_UNITS[k],
                          "nominal_interval_level": .90, "small_sample": len(part) < 30,
                          "calibrated": False,
                          "interpretation": "Frozen reference-functional diagnostic, conditional on full-probe validity. Only all-current charge-gated exposure can be known; joint V/I and memory remain forecast quantities."}
                if part:
                    actual = np.asarray([r["actual"][k] for r in part])
                    mean = np.asarray([r["mean"][k] for r in part])
                    lower = np.asarray([r["q05"][k] for r in part])
                    upper = np.asarray([r["q95"][k] for r in part])
                    tolerance = 1e-9*np.maximum(1., np.abs(actual))
                    metric.update(rmse=float(np.sqrt(np.mean((mean-actual)**2))),
                                  mean_absolute_error=float(np.mean(np.abs(mean-actual))),
                                  q05_q95_coverage=float(np.mean((actual >= lower-tolerance) & (actual <= upper+tolerance))),
                                  mean_interval_width=float(np.mean(upper-lower)),
                                  mean_predictive_std=float(np.mean([r["std"][k] for r in part])))
                else:
                    metric.update(rmse=None, mean_absolute_error=None, q05_q95_coverage=None,
                                  mean_interval_width=None, mean_predictive_std=None)
                metrics.append(metric)
    pd.DataFrame(metrics).to_csv(journal.run_dir / "dkl_response_metrics.csv", index=False)
    save_json(journal.run_dir / "validity_metrics.json", validity)
    return validity


# V7 implementation: reporting-03
from __future__ import annotations

def parameter_response_forecast_metrics(journal, cfg):
    """Assess reserved DKL forecasts at preselected parameter nodes.

    Repeated posterior representatives of the same node are counted once per
    program. Analytic current-gate predictions are separated from GP forecasts.
    """
    enabled = bool(cfg.get("functional_parameters", {}).get("enabled", False))
    prediction_rows, metrics, campaigns = [], [], {}
    if enabled:


        grid = parameter_grid(cfg)
        for campaign in sorted({r["campaign"] for r in journal.records}):
            rows = [r for r in journal.records if r["campaign"] == campaign]
            training_keys = {key for r in rows if r.get("stage") != "heldout"
                             for key in (r.get("physical_program_key", r["candidate_id"]),
                                         r.get("observation_key", r["candidate_id"]))}
            heldout = _unique_program_rows([r for r in rows if r.get("stage") == "heldout" and r.get("eligible_damage")])
            heldout = [r for r in heldout if not {r.get("physical_program_key", r["candidate_id"]),
                                                 r.get("observation_key", r["candidate_id"])}.intersection(training_keys)]
            missing = 0
            for row in heldout:
                pred = row.get("parameter_response_prediction_before") or {}
                indices = np.asarray(pred.get("design_indices", []))
                arrays = [np.asarray(pred.get(key, []), float) for key in ("mean", "std", "q05", "q95")]
                valid = (indices.ndim == 2 and indices.shape[0] == 4 and indices.shape[1] > 0
                         and np.issubdtype(indices.dtype, np.integer)
                         and np.all(indices >= 0) and np.all(indices < grid["nodes_per_hypothesis"])
                         and all(x.shape == indices.shape and np.isfinite(x).all() for x in arrays))
                if not valid or np.any(arrays[1] < 0) or np.any(arrays[2] > arrays[3]):
                    missing += 1
                    continue
                if pred.get("parameter_grid_id") != grid["grid_id"]:
                    raise ValueError("Prospective parameter-response forecast belongs to a different prior grid")
                actual = load_parameter_features(row, journal.run_dir, cfg)
                exact_gate = bool(pred.get("exact_gate_mask", False))
                for h, hypothesis in enumerate(REPORT_HYPOTHESIS_NAMES):
                    _, positions = np.unique(indices[h], return_index=True)
                    for position in positions:
                        node = int(indices[h, position])
                        prediction_rows.append({"campaign": campaign, "candidate_id": row["candidate_id"],
                            "hypothesis": hypothesis, "prior_node_index": node,
                            "actual_feature": float(actual[h, node]),
                            "predicted_mean": float(arrays[0][h, position]),
                            "predicted_std": float(arrays[1][h, position]),
                            "q05": float(arrays[2][h, position]), "q95": float(arrays[3][h, position]),
                            "analytic_current_gate": bool(h == 2 and exact_gate),
                            "parameter_grid_id": grid["grid_id"],
                            "scope": "Node and forecast frozen before all reserved outcomes; duplicate representative IDs removed"})
            campaigns[campaign] = {"eligible_reserved_programs": len(heldout),
                                   "missing_or_malformed_parameter_forecasts": missing}
    frame = pd.DataFrame(prediction_rows)
    if len(frame):
        for campaign in sorted(frame.campaign.unique()):
            for h, hypothesis in enumerate(REPORT_HYPOTHESIS_NAMES):
                values = frame[(frame.campaign == campaign) & (frame.hypothesis == hypothesis)]
                for subset in ("all_completed", "requires_response_forecast", "known_charge_gate"):
                    part = values if subset == "all_completed" else values[
                        values.analytic_current_gate if subset == "known_charge_gate" else ~values.analytic_current_gate]
                    item = {"campaign": campaign, "hypothesis": hypothesis, "subset": subset,
                        "n_candidate_node_pairs": len(part),
                        "n_unique_programs": int(part.candidate_id.nunique()),
                        "n_distinct_prior_nodes": int(part.prior_node_index.nunique()),
                        "units": FEATURE_UNITS[h], "nominal_interval_level": .90,
                        "interpretation": "Parameter-node forecasts selected from the training posterior; conditional on completion. Candidate-node pairs are correlated and are not independent experiments."}
                    if len(part):
                        observed = part.actual_feature.to_numpy(float)
                        mean = part.predicted_mean.to_numpy(float)
                        low = part.q05.to_numpy(float); high = part.q95.to_numpy(float)
                        tolerance = 1e-9 * np.maximum(1., np.abs(observed))
                        item.update(rmse=float(np.sqrt(np.mean((mean-observed)**2))),
                            mean_absolute_error=float(np.mean(np.abs(mean-observed))),
                            q05_q95_coverage=float(np.mean((observed >= low-tolerance) & (observed <= high+tolerance))),
                            mean_interval_width=float(np.mean(high-low)),
                            mean_predictive_std=float(part.predicted_std.mean()))
                    metrics.append(item)
    frame.to_csv(journal.run_dir / "dkl_parameter_response_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(journal.run_dir / "dkl_parameter_response_metrics.csv", index=False)
    result = {"enabled": enabled, "campaigns": campaigns,
        "prediction_rows": len(prediction_rows), "prediction_file": "dkl_parameter_response_predictions.csv",
        "metrics_file": "dkl_parameter_response_metrics.csv",
        "conditioning": "Internal-parameter nodes and DKL forecasts frozen before shared reserved outcomes; exact all-current gates assessed separately"}
    save_json(journal.run_dir / "dkl_parameter_response_metrics.json", result)
    return result


def report_run(journal, cfg):
    """Create interpretable outputs; no automated assertion of physical truth."""
    import matplotlib.pyplot as plt
    run_dir = journal.run_dir
    records = journal.records
    frame = pd.DataFrame([_flatten_record(r) for r in records])
    frame.to_csv(run_dir / "observations.csv", index=False)
    proposal_frame = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                                   for r in journal.proposals])
    proposal_frame.to_csv(run_dir / "proposal_scores.csv", index=False)
    hist_rows = []
    for row in journal.history:
        for k, name in enumerate(REPORT_HYPOTHESIS_NAMES):
            hist_rows.append({"campaign": row["campaign"], "round": row["round"],
                              "n_learning": row["n_learning"], "hypothesis": name,
                              "probability": row["weights"][k], "log_evidence": row["log_evidence"][k],
                              "model_entropy_nats": row.get("entropy_nats"),
                              "design_weight": row.get("design_weights", row["weights"])[k],
                              "design_epsilon": row.get("design_epsilon", 0.),
                              "design_entropy_nats": row.get("design_entropy_nats")})
    hist = pd.DataFrame(hist_rows)
    hist.to_csv(run_dir / "hypothesis_history.csv", index=False)
    campaigns = sorted({r["campaign"] for r in records})
    plt.style.use("default")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    if len(hist):
        fig, axes = plt.subplots(len(campaigns), 1, figsize=(9, 3.2 * len(campaigns)), squeeze=False)
        for ax, campaign in zip(axes.flat, campaigns):
            data = hist[hist.campaign == campaign]
            for name, color in zip(REPORT_HYPOTHESIS_NAMES, REPORT_COLORS):
                sub = data[data.hypothesis == name]
                ax.plot(sub.n_learning, sub.probability, marker="o", label=name, color=color)
            ax.set(title=campaign, xlabel="Unique eligible observations used for inference", ylabel="Relative model probability", ylim=(-.02, 1.02))
            ax.grid(alpha=.2); ax.legend(ncol=4, fontsize=8)
        fig.suptitle("Active waveform hypothesis exploration")
        fig.tight_layout(); fig.savefig(run_dir / "figures/hypothesis_probabilities.png", dpi=160); plt.close(fig)
    selected = [r for r in records if r.get("stage") == "active"]
    if selected:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6))
        for campaign in campaigns:
            sub = [r for r in selected if r["campaign"] == campaign]
            axes[0].plot([r["round"] for r in sub], [r.get("acquisition", np.nan) for r in sub], "o-", label=campaign)
            realized_key = "realized_information_nats"
            axes[1].plot([r["round"] for r in sub], [r.get(realized_key, np.nan) for r in sub], "o-", label=campaign)
        axes[0].set(ylabel="Combined design information × eligibility [nats]", title="Joint design utility and scientific hypothesis update")
        axes[1].set(ylabel="Realized scientific posterior KL [nats]", xlabel="Adaptive round")
        for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(run_dir / "figures/information_progress.png", dpi=160); plt.close(fig)
        chosen = [r for r in selected if r.get("trace_path")][-6:]
        if chosen:
            fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 2.2 * len(chosen)), squeeze=False)
            for row, r in zip(axes, chosen):
                with np.load(run_dir / r["trace_path"], allow_pickle=False) as z:
                    t = z["t_s"] / 60
                    row[0].plot(t, z["I_A"], color=REPORT_COLORS[0]); row[1].plot(t, z["V_V"], color=REPORT_COLORS[1])
                row[0].set(title=r["candidate_id"], ylabel="Current [A]", xlabel="Elapsed time [min]")
                row[1].set(title=r.get("selection_reason", ""), ylabel="Voltage [V]", xlabel="Elapsed time [min]")
                for ax in row: ax.grid(alpha=.2)
            fig.tight_layout(); fig.savefig(run_dir / "figures/selected_waveforms.png", dpi=150); plt.close(fig)
    adequacy, heldout_parts, final_banks = heldout_adequacy(journal, cfg)
    response_checks = response_forecast_metrics(journal, cfg)
    parameter_response_checks = parameter_response_forecast_metrics(journal, cfg)
    heldout = [r for part in heldout_parts for r in part["rows"]]
    metric_rows = []
    if heldout:
        fig, axes = plt.subplots(2, 2, figsize=(9, 8))
        for k, (name, color, ax) in enumerate(zip(REPORT_HYPOTHESIS_NAMES, REPORT_COLORS, axes.flat)):
            y = np.concatenate([part["y"] for part in heldout_parts])
            mu = np.concatenate([part["mean"][:, k] for part in heldout_parts])
            lower = np.concatenate([part["lower"][:, k] for part in heldout_parts])
            upper = np.concatenate([part["upper"][:, k] for part in heldout_parts])
            ax.hlines(y, lower, upper, color=color, alpha=.55, lw=1.5)
            ax.scatter(mu, y, s=23, alpha=.8, color=color)
            lo, hi = min(y.min(), mu.min(), lower.min()), max(y.max(), mu.max(), upper.max())
            hi = max(hi, lo + 1e-3)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set(title=name, xlabel="Predicted log1p(gross / scale)", ylabel="Observed log1p(gross / scale)")
            for part in heldout_parts:
                check = adequacy["campaigns"][part["campaign"]]["model_checks"][name]
                metric_rows.append({"campaign": part["campaign"], "hypothesis": name,
                    **{key: value for key, value in check.items() if key != "interpretation"},
                    "interval_note": "Monte Carlo central predictive quantiles; outcomes excluded from fitting"})
        fig.suptitle("Held-out predictions: central 90% predictive intervals")
        fig.tight_layout(); fig.savefig(run_dir / "figures/heldout_predictions.png", dpi=160); plt.close(fig)
    pd.DataFrame(metric_rows).to_csv(run_dir / "heldout_metrics.csv", index=False)
    eligible = _unique_program_rows([r for r in records if r.get("eligible_damage")])
    if len(eligible) >= 3:
        F = np.array([r["features"] for r in eligible], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(F.T)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(4), REPORT_HYPOTHESIS_NAMES, rotation=35, ha="right"); ax.set_yticks(range(4), REPORT_HYPOTHESIS_NAMES)
        ax.set_title("Frozen reference-functional correlations\nDiagnostic only; learned parameters vary within each family")
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(run_dir / "figures/functional_correlations.png", dpi=160); plt.close(fig)
    summaries = []
    for campaign in campaigns:
        sub = [r for r in records if r["campaign"] == campaign]
        weights = final_banks[campaign].weights.tolist()
        data = _unique_program_rows([r for r in sub if r.get("used_for_learning")])
        y = np.array([r["outcome_y"] for r in data])
        diagnostics = []
        if len(y) < 12: diagnostics.append("small learning sample")
        if len(y) and np.ptp(y) < .01: diagnostics.append("little transformed-damage variation")
        if adequacy["campaigns"][campaign]["n_unique_eligible_heldout_programs"] < 4: diagnostics.append("fewer than four eligible held-out programs; predictive adequacy is weakly assessed")
        if adequacy["campaigns"][campaign]["excluded_training_overlap"]: diagnostics.append("training-overlap programs excluded from held-out checks")
        if response_checks["campaigns"][campaign]["n_validity_scored"] < 30: diagnostics.append("small held-out validity sample; probability calibration is not established")
        if response_checks["campaigns"][campaign]["n_missing_or_invalid_validity_forecasts"]: diagnostics.append("some held-out programs lack a usable prospective validity forecast")
        mismatch = adequacy["campaigns"][campaign].get("max_abs_difference_from_logged_predictive_mean")
        if mismatch is not None and mismatch > 1e-8: diagnostics.append("reconstructed predictive means differ from logged pre-outcome means; inspect provenance")
        if any(r.get("selection_reason") in {"coverage_tie_no_hypothesis_information", "coverage_tie_no_joint_information"} for r in sub): diagnostics.append("some selections had negligible estimated design information")
        if cfg["profile"] == "LIGHT": diagnostics.append("LIGHT verifies machinery; it does not establish a physical winner")
        gate = cfg.get("adequacy", {})
        minimum = int(gate.get("minimum_eligible_heldout", 8))
        ncheck = adequacy["campaigns"][campaign]["n_unique_eligible_heldout_programs"]
        checks = adequacy["campaigns"][campaign]["model_checks"]
        passing = [name for name, check in checks.items()
                   if check.get("rmse_transformed_damage", float("inf")) <= float(gate.get("maximum_log_rmse", .5))
                   and check.get("predictive_interval_coverage", 0.) >= float(gate.get("minimum_90pct_coverage", .75))]
        leader = REPORT_HYPOTHESIS_NAMES[int(np.argmax(weights))]
        if len(y) < 2 or np.ptp(y) < float(gate.get("minimum_transformed_response_range", .01)):
            conclusion = "insufficient_outcome_variation"
        elif (cfg["profile"] == "LIGHT" or ncheck < minimum or
              min(adequacy["campaigns"][campaign]["eligible_by_waveform_family"].values(), default=0)
                < int(gate.get("minimum_eligible_per_family", gate.get("minimum_per_waveform_family", 0))) or
              min(adequacy["campaigns"][campaign]["eligible_by_physical_regime"].values(), default=0)
                < int(gate.get("minimum_eligible_per_stratum", gate.get("minimum_per_physical_regime", 0)))):
            conclusion = "insufficient_heldout_evidence"
        elif not passing:
            conclusion = "none_adequate_by_prespecified_predictive_screen"
        elif leader in passing and max(weights) >= float(gate.get("minimum_model_probability", .95)):
            conclusion = "supported_candidate_within_declared_bank"
        else:
            conclusion = "unresolved_relative_support"
        summaries.append({"campaign": campaign, "evaluated": len(sub), "eligible": sum(bool(r.get("eligible_damage")) for r in sub),
            "learning": len(data), "heldout": sum(r.get("stage")=="heldout" for r in sub),
            "leading_hypothesis": REPORT_HYPOTHESIS_NAMES[int(np.argmax(weights))] if len(y) >= 2 and np.ptp(y) >= .01 and np.ptp(weights) > 1e-10 else None,
            "relative_model_probabilities": dict(zip(REPORT_HYPOTHESIS_NAMES, weights)),
            "adequacy_screen": gate, "models_passing_predictive_screen": passing,
            "conclusion_status": conclusion,
            "screen_note": "Declared engineering adequacy screen, not a formal truth or microscopic-causality test. The legacy fixed-parameter F1 comparison does not validate the learned memory family.",
            "reused_deterministic_evaluations": sum(bool(r.get("cache_hit")) for r in sub),
            "damage_range_mAh": [min([r["gross_observation_mAh"] for r in data], default=0.), max([r["gross_observation_mAh"] for r in data], default=0.)],
            "interpretation": "Relative support among four approximate waveform laws; assess held-out predictive adequacy before any scientific conclusion.",
            "diagnostics": diagnostics})
    manuscript_checks = manuscript_diagnostics(journal, cfg)
    summary = {"campaigns": summaries, "damage_outcome": "gross deposition at prescheduled observation time [mAh]",
               "transform": "log1p(gross_observation_mAh / damage_scale_mAh)",
               "physics": "DFN/OKane2022; isothermal; partially reversible plating; deterministic cell parameters",
               "uncertainty": "Bayesian functional-parameter quadrature, calibration/discrepancy and conditional DKL response uncertainty, not measured cell-population failure probability",
               "heldout_eligible_rows": len(heldout),
               "unique_heldout_physical_programs": len(_unique_program_rows(heldout)),
               "heldout_adequacy_file": "adequacy.json",
               "dkl_response_metrics_file": "dkl_response_metrics.csv",
               "dkl_parameter_response_metrics_file": "dkl_parameter_response_metrics.csv",
               "parameter_response_checks": parameter_response_checks,
               "validity_metrics_file": "validity_metrics.json",
               "frozen_transfer_metrics_file": "frozen_equation_metrics.csv",
               "memory_ablation_file": "memory_ablation.json",
               "planned_observations_file": "planned_experiments.jsonl",
               "scientific_contract": "Four causal functional families with internal numerical parameters inferred jointly with positive calibration and discrepancy; full declared prior-grid evidence, with compressed posterior nodes used only for acquisition. Printed manuscript equations remain frozen diagnostics. All models may be inadequate.",
               "replication_note": "Separate search seeds and cached deterministic programs are not independent cell-population replicates."}

    summary["discovery_diagnostics"] = extended_report(journal, cfg, summary)
    summary["functional_parameter_learning"] = functional_parameter_report(journal, cfg)
    save_json(run_dir / "summary.json", summary)
    return summary


# V7 implementation: reporting-04
from __future__ import annotations

def functional_parameter_report(journal, cfg):
    """Export parameter learning, with one posterior trajectory per campaign.

    Credible bands are conditional on a hypothesis and its declared numerical
    quadrature; search-seed variability is never pooled into these intervals.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.style.use('default')
    run_dir = journal.run_dir
    folder = run_dir / "figures" / "parameters"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {}
    for record in journal.records:
        meta.setdefault(record["campaign"], {
            "grammar": record.get("campaign_grammar", record.get("grammar")),
            "policy": record.get("policy"), "seed": record.get("seed")})
    parameter_rows, calibration_rows, resolution_rows = [], [], []
    for row in journal.history:
        common = {"campaign": row["campaign"], "round": row["round"], "generation": row["round"],
                  "n_learning": row.get("n_learning", row.get("n_observations")),
                  "parameter_grid_id": row.get("parameter_grid_id"),
                  "parameter_nodes_per_hypothesis": row.get("parameter_nodes_per_hypothesis"),
                  **meta.get(row["campaign"], {})}
        for model in row.get("models", []):
            hypothesis = model.get("hypothesis")
            bounds = model.get("positive_slope_95pct_interval", [None, None])
            variance_bounds = model.get("discrepancy_variance_95pct_interval", [None, None])
            calibration_rows.append({**common, "hypothesis": hypothesis,
                "mean_positive_slope": model.get("mean_positive_slope"),
                "slope_low95": bounds[0], "slope_high95": bounds[1],
                "mean_discrepancy_variance": model.get("mean_discrepancy_variance"),
                "variance_low95": variance_bounds[0], "variance_high95": variance_bounds[1],
                "variance_interval_method": model.get("discrepancy_variance_interval_method"),
                "summary_scope": "Marginal over the within-family functional-parameter posterior"})
            resolution = {**common, "hypothesis": hypothesis,
                "parameter_ess": model.get("parameter_ess"),
                "parameter_ess_fraction": model.get("parameter_ess_fraction"),
                "parameter_max_weight": model.get("parameter_max_weight", model.get("max_parameter_weight")),
                "grid_resolution_warning": model.get("grid_resolution_warning", False)}
            resolution_rows.append(resolution)
            for parameter in model.get("functional_parameters", []):
                ci = parameter.get("credible_interval_95", [None, None])
                prior = parameter.get("prior_bounds", [None, None])
                parameter_rows.append({**resolution,
                    "parameter": parameter["name"], "unit": parameter.get("unit", ""),
                    "mean": parameter.get("mean"), "median": parameter.get("median"),
                    "low95": ci[0], "high95": ci[1],
                    "prior_low": prior[0], "prior_high": prior[1],
                    "prior_distribution": parameter.get("prior_distribution"),
                    "boundary_mass": parameter.get("boundary_mass"),
                    "interval_scope": "Conditional within-family 95% equal-tail interval over the declared prior nodes"})
    parameters = pd.DataFrame(parameter_rows)
    calibration = pd.DataFrame(calibration_rows)
    resolution = pd.DataFrame(resolution_rows)
    parameters.to_csv(run_dir / "functional_parameter_history.csv", index=False)
    calibration.to_csv(run_dir / "calibration_parameter_history.csv", index=False)
    resolution.to_csv(run_dir / "parameter_resolution_history.csv", index=False)
    figures = []
    if len(parameters):
        for campaign in sorted(parameters.campaign.unique()):
            part = parameters[(parameters.campaign == campaign) & (parameters["round"] >= 0)]
            pairs = list(dict.fromkeys(zip(part.hypothesis, part.parameter)))
            if not pairs:
                continue
            columns = min(3, len(pairs)); rows = int(np.ceil(len(pairs) / columns))
            fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.05 * rows), squeeze=False)
            for ax, (hypothesis, name) in zip(axes.flat, pairs):
                values = part[(part.hypothesis == hypothesis) & (part.parameter == name)].sort_values("round")
                color = REPORT_COLORS[REPORT_HYPOTHESIS_NAMES.index(hypothesis)]
                x = values["round"].to_numpy(float)
                ax.plot(x, values["mean"].to_numpy(float), color=color, lw=1.5,
                        marker="o" if len(x) <= 20 else None, markersize=3,
                        drawstyle="steps-post")
                ax.plot(x, values["median"].to_numpy(float), color=color, lw=1., linestyle="--", drawstyle="steps-post")
                ax.fill_between(x, values["low95"].to_numpy(float), values["high95"].to_numpy(float),
                                step="post", color=color, alpha=.18)
                unit = str(values["unit"].iloc[0] or "")
                label = "Rate scale (V/A convention)" if len(unit) > 28 else unit
                ax.set(title=HYPOTHESIS_LABELS.get(hypothesis, hypothesis) + ": " + PARAMETER_LABELS.get(name, str(name)), xlabel="Experimental generation\n(one evaluated waveform)",
                       ylabel=label if label else "Parameter value")
                if str(values["prior_distribution"].iloc[0]).lower().replace("_", "").replace("-", "").startswith("log") and (values.low95 > 0).all():
                    ax.set_yscale("log")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
                ax.grid(alpha=.2)
            for ax in list(axes.flat)[len(pairs):]:
                ax.axis("off")
            fig.suptitle(campaign + "\nLearned functional parameters: means, medians and conditional 95% intervals", fontsize=12)
            fig.text(.5, .012, "Solid: mean. Dashed: median. Bands: conditional 95%. Generation 0 follows initialization; the prior comparison is saved separately.", ha="center", fontsize=8)
            fig.tight_layout(rect=[0, .035, 1, .955])
            name = campaign + "_functional_parameters.png"
            fig.savefig(folder / name, dpi=150); plt.close(fig); figures.append(name)
    if len(calibration):
        for campaign in sorted(calibration.campaign.unique()):
            part = calibration[(calibration.campaign == campaign) & (calibration["round"] >= 0)]
            if not len(part):
                continue
            fig, axes = plt.subplots(2, 4, figsize=(15, 6), squeeze=False)
            for index, (hypothesis, color) in enumerate(zip(REPORT_HYPOTHESIS_NAMES, REPORT_COLORS)):
                values = part[part.hypothesis == hypothesis].sort_values("round")
                if not len(values):
                    continue
                x = values["round"].to_numpy(float)
                axes[0, index].plot(x, values.mean_positive_slope.to_numpy(float), color=color, drawstyle="steps-post")
                axes[0, index].fill_between(x, values.slope_low95.to_numpy(float), values.slope_high95.to_numpy(float), color=color, alpha=.18, step="post")
                axes[0, index].set(title=hypothesis, ylabel="Calibration slope")
                variances = pd.to_numeric(values.mean_discrepancy_variance, errors="coerce").to_numpy(float)
                if np.isfinite(variances).any():
                    axes[1, index].plot(x, variances, color=color, drawstyle="steps-post")
                    vlo = pd.to_numeric(values.variance_low95, errors="coerce").to_numpy(float)
                    vhi = pd.to_numeric(values.variance_high95, errors="coerce").to_numpy(float)
                    if np.isfinite(vlo).all() and np.isfinite(vhi).all():
                        axes[1, index].fill_between(x, vlo, vhi, color=color, alpha=.18, step="post")
                    if np.all(variances[np.isfinite(variances)] > 0):
                        axes[1, index].set_yscale("log")
                axes[1, index].set(xlabel="Experimental generation\n(one evaluated waveform)", ylabel="Discrepancy variance")
                for ax in axes[:, index]:
                    ax.grid(alpha=.2); ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            fig.suptitle(campaign + "\nCalibration/discrepancy summaries integrate internal-parameter uncertainty", fontsize=12)
            fig.tight_layout(rect=[0, 0, 1, .93])
            name = campaign + "_calibration_parameters.png"
            fig.savefig(folder / name, dpi=150); plt.close(fig); figures.append(name)
    figures.extend(_grouped_parameter_figures(parameters, calibration, folder))
    figures.extend(_parameter_phase_comparison(parameters, folder, run_dir))
    warnings = []
    for record in resolution_rows:
        warning = record.get("grid_resolution_warning")
        if warning not in (False, None, "", []):
            warnings.append({k: record[k] for k in ("campaign", "round", "hypothesis", "parameter_ess", "parameter_ess_fraction", "parameter_max_weight", "grid_resolution_warning")})
    result = {
        "enabled": bool(cfg.get("functional_parameters", {}).get("enabled", False)),
        "parameter_history": "functional_parameter_history.csv",
        "calibration_history": "calibration_parameter_history.csv",
        "resolution_history": "parameter_resolution_history.csv",
        "phase_summary": "functional_parameter_phase_summary.csv",
        "figure_folder": "figures/parameters", "figures": figures,
        "parameter_rows": len(parameter_rows), "resolution_warnings": warnings,
        "generation_definition": "One outer experimental generation evaluates one selected waveform; parameters are updated after an eligible observation and stay frozen throughout the inner GA offspring generations. Generation zero follows shared initialization; minus one is the prior.",
        "inference_scope": "All eligible unique learning observations update each family's parameter posterior. Reserved outcomes never fit parameters.",
        "numerical_scope": "Deterministic scrambled-Sobol prior quadrature; within-family evidence uses all nodes. Posterior representative nodes are an acquisition approximation only. Inspect ESS, boundary mass and resolution warnings.",
        "interval_scope": "Conditional within-family credible intervals over the declared finite prior grid; not uncertainty across search seeds or independent battery cells.",
    }
    save_json(run_dir / "parameter_learning_diagnostics.json", result)
    report_path = run_dir / "report.md"
    if report_path.exists():
        with report_path.open("a", encoding="utf-8") as output:
            output.write("\n## Internal functional-parameter learning\n\n")
            output.write("The four functional families infer their declared onset/zero voltages, rate scales, charge threshold and memory time together with calibration and discrepancy. Predictions and model evidence integrate the full within-family posterior on the declared prior grid.\n\n")
            output.write("- `functional_parameter_history.csv`: per-round means, medians, 95% credible intervals, prior bounds and boundary mass.\n")
            output.write("- `calibration_parameter_history.csv`: calibration and discrepancy summaries marginalized over functional parameters.\n")
            output.write("- `parameter_resolution_history.csv`: effective sample size and dominant-node diagnostics.\n")
            output.write("- `functional_parameter_phase_summary.csv` and `figures/parameters/prior_initial_final.png`: prior, initialized and latest means, medians and intervals in declared prior coordinates.\n")
            output.write("- `figures/parameters`: separate campaign trajectories; no pooling of seed-specific credible intervals.\n\n")
            output.write("Finite-grid resolution warnings should be reviewed alongside predictive adequacy. The frozen manuscript transfer and fixed-memory ablation remain historical diagnostics, not tests of all newly learned parameter values.\n")
    return result


def _parameter_phase_comparison(parameters, folder, run_dir):
    """Show initialization learning without compressing adaptive zoom plots."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = []
    if len(parameters):
        for (campaign, hypothesis, parameter), path in parameters.groupby(['campaign', 'hypothesis', 'parameter'], sort=False):
            path = path.sort_values('generation')
            prior = path[path.generation < 0]
            initial = path[path.generation == 0]
            observed = path[path.generation >= 0]
            if not len(prior) or not len(initial) or not len(observed):
                continue
            for phase, position, source in [('Prior', 0, prior.iloc[-1]), ('Initialization', 1, initial.iloc[0]),
                                             ('Latest', 2, observed.iloc[-1])]:
                item = source.to_dict()
                item.update(phase=phase, phase_index=position)
                low, high = float(source.prior_low), float(source.prior_high)
                logarithmic = str(source.prior_distribution).lower().startswith('log')
                for key in ['mean', 'median', 'low95', 'high95']:
                    value = float(source[key])
                    item['prior_coordinate_' + key] = ((np.log(value)-np.log(low))/(np.log(high)-np.log(low))
                                                       if logarithmic else (value-low)/(high-low))
                rows.append(item)
    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / 'functional_parameter_phase_summary.csv', index=False)
    if not len(frame):
        return []
    grammar_colors = {'hold': '#2868A2', 'ramp': '#D77B1F', 'lagrange': '#13846E', 'fourier': '#8057A7'}
    seeds = list(dict.fromkeys(frame.seed)) if 'seed' in frame else []
    styles = ['-', '--', ':', '-.']
    seed_styles = {seed: styles[j % len(styles)] for j, seed in enumerate(seeds)}
    pairs = list(dict.fromkeys(zip(frame.hypothesis, frame.parameter)))
    columns = min(3, len(pairs)); count = int(np.ceil(len(pairs)/columns))
    with plt.rc_context({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'}):
        fig, axes = plt.subplots(count, columns, figsize=(4.5*columns, 3.0*count+1.0), squeeze=False)
        for ax, (hypothesis, parameter) in zip(axes.flat, pairs):
            part = frame[(frame.hypothesis == hypothesis) & (frame.parameter == parameter)]
            for campaign, values in part.groupby('campaign', sort=False):
                values = values.sort_values('phase_index')
                grammar = str(values.grammar.iloc[0]) if 'grammar' in values else campaign.split('_seed')[0]
                seed = values.seed.iloc[0] if 'seed' in values else None
                color = grammar_colors.get(grammar, '#555555')
                x = values.phase_index.to_numpy(float)
                ax.fill_between(x, values.prior_coordinate_low95.to_numpy(float), values.prior_coordinate_high95.to_numpy(float),
                                color=color, alpha=.045)
                ax.plot(x, values.prior_coordinate_mean.to_numpy(float), color=color, ls=seed_styles.get(seed, '-'), lw=1.1, marker='o', ms=3)
                ax.plot(x, values.prior_coordinate_median.to_numpy(float), color=color, ls='None', marker='D', mfc='white', ms=3)
            ax.set(title=HYPOTHESIS_LABELS.get(hypothesis, hypothesis)+': '+PARAMETER_LABELS.get(parameter, parameter),
                   xticks=[0, 1, 2], xticklabels=['Prior', 'Initialized', 'Latest'], ylim=(-.03, 1.03),
                   yticks=[0, .5, 1], ylabel='Declared prior coordinate')
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(pairs):]:
            ax.axis('off')
        grammars = list(dict.fromkeys(frame.grammar)) if 'grammar' in frame else []
        handles = [Line2D([0], [0], color=grammar_colors.get(g, '#555555'), label=str(g).title()) for g in grammars]
        handles += [Line2D([0], [0], color='#555555', ls=seed_styles[s], label='Seed '+str(int(s)) if pd.notna(s) else 'Seed unknown') for s in seeds]
        handles += [Line2D([0], [0], color='#555555', marker='o', ls='None', label='Mean position'),
                    Line2D([0], [0], color='#555555', marker='D', mfc='white', ls='None', label='Median position')]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .035), ncol=min(5, max(1, len(handles))), frameon=False, fontsize=8)
        fig.suptitle('Parameter learning from the prior through initialization to the latest generation\nCampaign summaries stay separate; shaded bands are conditional 95% intervals', fontsize=12)
        fig.text(.5, .012, 'Physical mean/median/interval positions are transformed to the declared prior coordinate; log priors use log coordinates. Adaptive zoom plots are separate.', ha='center', fontsize=7.2)
        fig.tight_layout(rect=[0, .12 if len(handles)>5 else .09, 1, .94])
        fig.savefig(folder / 'prior_initial_final.png', dpi=150); plt.close(fig)
    return ['prior_initial_final.png']


# V7 implementation: reporting-05
from __future__ import annotations

def _grouped_parameter_figures(parameters, calibration, folder):
    """Default gallery: every parameter, with grammar curves kept separate."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    grammar_colors = {"hold": "#2868A2", "ramp": "#D77B1F", "lagrange": "#13846E", "fourier": "#8057A7"}
    grammar_markers = {"hold": "o", "ramp": "s", "lagrange": "^", "fourier": "D"}
    grammar_order = ["hold", "ramp", "lagrange", "fourier"]
    figures = []
    if not len(parameters) or not {"seed", "policy", "grammar"}.issubset(parameters.columns):
        return figures
    observed = parameters[parameters["generation"] >= 0]
    for (policy, seed), group in observed.groupby(["policy", "seed"], dropna=False):
        seed_label = str(int(seed)) if pd.notna(seed) else "unknown"
        grammars = [g for g in grammar_order if g in set(group.grammar)]
        handles = [Line2D([0], [0], color=grammar_colors[g], marker=grammar_markers[g],
                          lw=1.7, markersize=5, label=g.title()) for g in grammars]
        prefix = str(policy) + "_seed" + seed_label
        for hypothesis in REPORT_HYPOTHESIS_NAMES:
            part = group[group.hypothesis == hypothesis]
            names = list(dict.fromkeys(part.parameter))
            if not names:
                continue
            columns = min(3, len(names)); columns = 2 if len(names) == 4 else columns
            rows = int(np.ceil(len(names) / columns))
            fig, axes = plt.subplots(rows, columns, figsize=(5.0 * columns, 3.5 * rows + 1.25), squeeze=False)
            for ax, name in zip(axes.flat, names):
                values = part[part.parameter == name]
                for grammar in grammars:
                    d = values[values.grammar == grammar].sort_values("generation")
                    x = d.generation.to_numpy(float)
                    color = grammar_colors[grammar]
                    ax.plot(x, d["mean"].to_numpy(float), color=color, lw=1.65,
                            drawstyle="steps-post", marker=grammar_markers[grammar] if len(x) <= 20 else None,
                            markersize=3.8)
                    ax.plot(x, d["median"].to_numpy(float), color=color, lw=.85,
                            linestyle="--", drawstyle="steps-post", alpha=.8)
                    ax.fill_between(x, d.low95.to_numpy(float), d.high95.to_numpy(float),
                                    color=color, alpha=.08, step="post")
                unit = str(values.unit.iloc[0] or "")
                label = "Rate scale (V/A convention)" if len(unit) > 28 else unit
                ax.set(title=PARAMETER_LABELS.get(name, str(name)), ylabel=label or "Parameter value",
                       xlabel="Experimental generation\n(one evaluated waveform)")
                distribution = str(values.prior_distribution.iloc[0]).lower()
                if distribution.startswith("log") and (values.low95 > 0).all():
                    ax.set_yscale("log")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True)); ax.grid(alpha=.2)
            for ax in list(axes.flat)[len(names):]:
                ax.axis("off")
            fig.suptitle(HYPOTHESIS_LABELS[hypothesis] + ": evolution of functional parameters\n" + str(policy) + ", search seed " + seed_label,
                         fontsize=13, y=.98)
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .89 if rows == 1 else .915),
                       ncol=max(1, len(grammars)), frameon=False, fontsize=10)
            fig.text(.5, .015, "Solid: means. Dashed: medians. Bands: conditional 95%. Generation 0 follows shared initialization. Inner-GA state is frozen.", ha="center", fontsize=7.5)
            fig.tight_layout(rect=[0, .055, 1, .81 if rows == 1 else .87])
            name = prefix + "_" + hypothesis + "_functional_parameters.png"
            fig.savefig(folder / name, dpi=160); plt.close(fig); figures.append(name)
        cgroup = calibration[(calibration.policy == policy) & (calibration.seed == seed) & (calibration.generation >= 0)]
        if len(cgroup):
            fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), squeeze=False)
            for h, hypothesis in enumerate(REPORT_HYPOTHESIS_NAMES):
                for grammar in grammars:
                    d = cgroup[(cgroup.hypothesis == hypothesis) & (cgroup.grammar == grammar)].sort_values("generation")
                    x = d.generation.to_numpy(float); color = grammar_colors[grammar]
                    axes[0, h].plot(x, d.mean_positive_slope.to_numpy(float), color=color, lw=1.6, drawstyle="steps-post")
                    axes[0, h].fill_between(x, d.slope_low95.to_numpy(float), d.slope_high95.to_numpy(float), color=color, alpha=.08, step="post")
                    variance = pd.to_numeric(d.mean_discrepancy_variance, errors="coerce").to_numpy(float)
                    if np.isfinite(variance).any():
                        axes[1, h].plot(x, variance, color=color, lw=1.6, drawstyle="steps-post")
                        lo = pd.to_numeric(d.variance_low95, errors="coerce").to_numpy(float)
                        hi = pd.to_numeric(d.variance_high95, errors="coerce").to_numpy(float)
                        if np.isfinite(lo).all() and np.isfinite(hi).all():
                            axes[1, h].fill_between(x, lo, hi, color=color, alpha=.08, step="post")
                axes[0, h].set(title=HYPOTHESIS_LABELS[hypothesis], ylabel="Calibration slope")
                axes[1, h].set(yscale="log", ylabel="Discrepancy variance",
                               xlabel="Experimental generation\n(one evaluated waveform)")
                for ax in axes[:, h]:
                    ax.grid(alpha=.2); ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            fig.suptitle("Calibration and discrepancy after marginalizing functional parameters\n" + str(policy) + ", search seed " + seed_label, fontsize=13)
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .90), ncol=max(1, len(grammars)), frameon=False)
            fig.text(.5, .01, "Shading: conditional 95% credible intervals. Discrepancy variance is on the log(1 + D / 1 mAh) response scale; its intervals use posterior-mixture samples.", ha="center", fontsize=8)
            fig.tight_layout(rect=[0, .045, 1, .85])
            name = prefix + "_calibration_parameters.png"
            fig.savefig(folder / name, dpi=160); plt.close(fig); figures.append(name)
    return figures


def manuscript_diagnostics(journal, cfg):
    """Frozen equation transfer and F1 ablation; neither feeds acquisition.

    Prefix rows from the same trajectory are descriptive correlated checks,
    never independent likelihood observations. Scores are computed on reserved
    held-out programs only; full curves also visualize the selected probes.
    """
    import matplotlib.pyplot as plt
    from scipy.integrate import cumulative_trapezoid

    run_dir = journal.run_dir
    frozen_rows, prefix_rows, ablations, prequential = [], [], {}, []
    for campaign in sorted({r["campaign"] for r in journal.records}):
        rows = [r for r in journal.records if r["campaign"] == campaign]
        training = _unique_program_rows([r for r in rows if r.get("used_for_learning") and r.get("eligible_damage")])
        heldout = _unique_program_rows([r for r in rows if r.get("stage") == "heldout" and r.get("eligible_damage")])
        ablations[campaign] = memory_ablation_check(training, heldout, cfg)
        ablations[campaign]["v5_scope"] = "Historical fixed-parameter F1/F2 calibration diagnostic only; does not compare the newly learned onset/tau family against a parameter-matched instantaneous family and never feeds acquisition."
        for name in ["c042", "c008", "charge_gated", "memory", "net_charge"]:
            pairs = [(float(r["gross_observation_mAh"]), float(r["frozen_predictions_mAh"][name]))
                     for r in heldout if name in r.get("frozen_predictions_mAh", {})]
            metric = {"campaign": campaign, "equation": name, "n": len(pairs),
                      "evaluation": "frozen coefficients at planned readout; no calibration on new responses"}
            if pairs:
                actual, pred = np.asarray(pairs).T
                metric.update(rmse_mAh=float(np.sqrt(np.mean((actual-pred)**2))),
                              mae_mAh=float(np.mean(abs(actual-pred))),
                              bias_mAh=float(np.mean(pred-actual)))
            frozen_rows.append(metric)
        for at in cfg["experiment"]["readout_times_s"]:
            prefixes = [p for r in heldout for p in r.get("prefix_diagnostics", [])
                        if abs(float(p["observation_time_s"])-float(at)) < 1e-8]
            for name in ["c042", "c008", "charge_gated", "memory", "net_charge"]:
                pairs = [(float(p["gross_observation_mAh"]), float(p["frozen_predictions_mAh"][name])) for p in prefixes]
                if pairs:
                    actual, pred = np.asarray(pairs).T
                    prefix_rows.append({"campaign": campaign, "observation_time_s": at,
                        "equation": name, "n_unique_waveforms": len(pairs),
                        "rmse_mAh": float(np.sqrt(np.mean((actual-pred)**2))),
                        "role": "correlated heldout prefix diagnostics, not independent evidence rows"})
        for row in rows:
            logs = row.get("pre_update_log_predictive", [])
            for name, value in zip(REPORT_HYPOTHESIS_NAMES, logs):
                prequential.append({"campaign": campaign, "candidate_id": row["candidate_id"],
                    "stage": row["stage"], "round": row["round"], "hypothesis": name,
                    "log_predictive_density_before_update": value,
                    "observation_time_s": row["observation_time_s"],
                    "conditioning": "measured electrical prefix, parameters frozen before response update"})
    pd.DataFrame(frozen_rows).to_csv(run_dir / "frozen_equation_metrics.csv", index=False)
    pd.DataFrame(prefix_rows).to_csv(run_dir / "prefix_transfer_metrics.csv", index=False)
    pd.DataFrame(prequential).to_csv(run_dir / "prequential_scores.csv", index=False)
    save_json(run_dir / "memory_ablation.json", ablations)
    chosen = [r for r in journal.records if r.get("stage") == "active" and r.get("trace_path")][-4:]
    if chosen:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
        for ax, record in zip(axes.flat, chosen):
            with np.load(run_dir / record["trace_path"], allow_pickle=False) as z:
                t = z["t_s"]
                r042, r008 = manuscript_rates(z["V_V"], z["I_A"])
                ax.plot(t, z["gross_mAh"]-z["gross_mAh"][0], color="black", label="PyBaMM gross")
                ax.plot(t, cumulative_trapezoid(r042, t, initial=0.)/3.6, label="Frozen C042")
                ax.plot(t, cumulative_trapezoid(r008, t, initial=0.)/3.6, label="Frozen C008")
                ax.axvline(record["observation_time_s"], color="#777777", ls=":", label="Planned readout")
            ax.set(title=record["candidate_id"], xlabel="Elapsed time [s]", ylabel="Gross deposition [mAh]")
            ax.grid(alpha=.2); ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(chosen):]:
            ax.axis("off")
        fig.suptitle("Selected experiments: frozen equation transfer through time")
        fig.tight_layout(); fig.savefig(run_dir / "figures/gross_deposition_trajectories.png", dpi=160); plt.close(fig)
    return {"memory_ablation": ablations, "frozen_metrics": frozen_rows}



def write_progress(journal, cfg):
    """Small checkpoint figures from already learned states; no model fitting.

    Every line is a separate campaign. Means and credible intervals are never
    pooled across seeds. This helper is also safe before the first observation.
    """
    run_dir = journal.run_dir
    latest = {}
    for row in journal.history:
        campaign = row["campaign"]
        if campaign not in latest or int(row["round"]) > int(latest[campaign]["round"]):
            latest[campaign] = row
    progress = {
        "profile": cfg["profile"], "status": journal.manifest.get("status"),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "physical_attempts": journal.manifest.get("physical_attempts_total", journal.manifest.get("actual_simulator_calls", 0)),
        "wall_seconds": journal.manifest.get("wall_seconds", 0.),
        "campaigns": [{"campaign": campaign, "generation": int(row["round"]),
                       "n_learning": row.get("n_learning", 0),
                       "scientific_probabilities": dict(zip(REPORT_HYPOTHESIS_NAMES, row["weights"])),
                       "design_weights": dict(zip(REPORT_HYPOTHESIS_NAMES, row["design_weights"]))}
                      for campaign, row in sorted(latest.items())],
        "figures": [],
        "scope": "Current learned states only; held-out outcomes never update these posteriors.",
    }
    rows = [row for row in journal.history if int(row["round"]) >= 0]
    if not rows:
        save_json(run_dir / "progress.json", progress)
        return progress
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.style.use('default')
    meta = {record["campaign"]: {"grammar": record.get("campaign_grammar", record.get("grammar")),
                                 "seed": record.get("seed")} for record in journal.records}
    campaigns = sorted({row["campaign"] for row in rows})
    family_colors = {"hold": "#2868A2", "ramp": "#D77B1F", "lagrange": "#13846E", "fourier": "#8057A7"}
    seed_styles = {seed: style for seed, style in zip(cfg["seeds"], ("-", "--", ":"))}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey=True)
    for index, name in enumerate(REPORT_HYPOTHESIS_NAMES):
        for campaign in campaigns:
            values = sorted((row for row in rows if row["campaign"] == campaign), key=lambda row: row["round"])
            description = meta.get(campaign, {})
            family = description.get("grammar", campaign.split("_seed")[0])
            seed = description.get("seed", cfg["seeds"][0])
            color, style = family_colors.get(family, "#555555"), seed_styles.get(seed, "-")
            x = [row["round"] for row in values]
            for axis, key in zip(axes[:, index], ("weights", "design_weights")):
                axis.plot(x, [row[key][index] for row in values], color=color, ls=style, lw=1.2,
                          label=f"{family}, seed {seed}")
        axes[0, index].set_title(HYPOTHESIS_LABELS[name])
        axes[0, index].set_ylabel("Scientific probability")
        axes[1, index].set(xlabel="Experimental generation", ylabel="Design weight", ylim=(-.02, 1.02))
        for axis in axes[:, index]:
            axis.grid(alpha=.2); axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle("V7 progress: hypothesis support and epsilon-mixture design attention")
    fig.tight_layout(rect=[0, .11, 1, .95])
    probability_name = "figures/progress_probabilities.png"
    fig.savefig(run_dir / probability_name, dpi=130); plt.close(fig)
    progress["figures"].append(probability_name)
    parameters = []
    for row in rows:
        for model in row.get("models", []):
            for parameter in model.get("functional_parameters", []):
                interval = parameter["credible_interval_95"]
                parameters.append({"campaign": row["campaign"], "generation": row["round"],
                                   "hypothesis": model["hypothesis"], "parameter": parameter["name"],
                                   "mean": parameter["mean"], "median": parameter.get("median", parameter["mean"]),
                                   "low95": interval[0], "high95": interval[1],
                                   "unit": parameter.get("unit", ""),
                                   "prior_distribution": parameter.get("prior_distribution", "uniform"),
                                   **meta.get(row["campaign"], {})})
    frame = pd.DataFrame(parameters)
    frame.to_csv(run_dir / "progress_parameter_history.csv", index=False)
    if len(frame):
        pairs = list(dict.fromkeys(zip(frame.hypothesis, frame.parameter)))
        columns = min(3, len(pairs)); count = int(np.ceil(len(pairs) / columns))
        fig, axes = plt.subplots(count, columns, figsize=(4.7 * columns, 3.0 * count), squeeze=False)
        for axis, (hypothesis, name) in zip(axes.flat, pairs):
            part = frame[(frame.hypothesis == hypothesis) & (frame.parameter == name)]
            for campaign, values in part.groupby("campaign"):
                values = values.sort_values("generation")
                description = meta.get(campaign, {})
                family = description.get("grammar", campaign.split("_seed")[0])
                seed = description.get("seed", cfg["seeds"][0])
                axis.plot(values.generation, values["mean"], color=family_colors.get(family, "#555555"),
                          ls=seed_styles.get(seed, "-"), lw=1.15, drawstyle="steps-post")
                axis.plot(values.generation, values["median"], color=family_colors.get(family, "#555555"),
                          ls="None", marker=".", ms=3, alpha=.8)
                axis.fill_between(values.generation.to_numpy(float), values.low95.to_numpy(float), values.high95.to_numpy(float),
                                  color=family_colors.get(family, "#555555"), alpha=.035, step="post")
            unit = str(part.unit.iloc[0] or "")
            axis.set(title=HYPOTHESIS_LABELS[hypothesis] + ": " + PARAMETER_LABELS.get(name, name),
                     xlabel="Experimental generation", ylabel="Rate scale" if len(unit) > 28 else unit)
            if str(part.prior_distribution.iloc[0]).startswith("log") and (part["mean"] > 0).all():
                axis.set_yscale("log")
            axis.grid(alpha=.2); axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for axis in list(axes.flat)[len(pairs):]:
            axis.axis("off")
        fig.suptitle("V7 progress: learned parameters\nLines: means; dots: medians; bands: conditional 95% intervals. Campaigns remain separate.")
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
        fig.tight_layout(rect=[0, .075, 1, .94])
        parameter_name = "figures/progress_parameters.png"
        fig.savefig(run_dir / parameter_name, dpi=130); plt.close(fig)
        progress["figures"].append(parameter_name)

    decisions = decision_history(journal, cfg)
    component_keys = ['expected_hypothesis_information_nats', 'weighted_expected_parameter_information_nats',
                      'expected_combined_design_information_nats']
    if len(decisions) and all(key in decisions for key in component_keys):
        decisions.to_csv(run_dir / 'progress_acquisition_decomposition.csv', index=False)
        with plt.rc_context({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'}):
            fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
            for campaign, values in decisions.groupby('campaign'):
                values = values.sort_values('round')
                family = str(values.grammar.iloc[0]); seed = values.seed.iloc[0]
                for axis, key in zip(axes, component_keys):
                    axis.plot(values['round'], values[key], color=family_colors.get(family, '#555555'),
                              ls=seed_styles.get(seed, '-'), lw=1.2, label=f'{family}, seed {seed}')
            for axis, label in zip(axes, ['Hypothesis information', 'Weighted parameter information', 'Combined information']):
                axis.set(ylabel=label+' [nats]'); axis.grid(alpha=.2)
                axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            axes[-1].set_xlabel('Experimental generation')
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7, frameon=False)
            fig.suptitle('V7 selected-experiment information decomposition\nBefore the eligibility multiplier; scores averaged over joint DKL draws')
            fig.tight_layout(rect=[0, .10, 1, .93])
            name = 'figures/progress_acquisition_decomposition.png'
            fig.savefig(run_dir / name, dpi=130); plt.close(fig)
        progress['figures'].append(name)
        progress['acquisition_components'] = 'progress_acquisition_decomposition.csv'
        progress['acquisition_scope'] = 'Prospective scores of actual selected programs; parameter information is lambda-weighted, model posterior inference is unchanged.'
    save_json(run_dir / "progress.json", progress)
    return progress


# V7 implementation: reporting-06
from __future__ import annotations

def make_results_zip(run_dir):
    run_dir = Path(run_dir)
    archive = run_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.rglob("*")):
            if p.is_file() and not p.is_symlink() and p.name not in {".github_blob_cache.json", ".github_committed_index.json"} and p.suffix not in {".tmp", ".pyc"}:
                z.write(p, (Path(run_dir.name) / p.relative_to(run_dir)).as_posix())
    return archive


# V7 implementation: v3_reports-01
"""Epsilon-mixture joint-information decisions and physical diagnostics for V7."""
from __future__ import annotations
import numpy as np
import pandas as pd

DISCOVERY_HYPOTHESIS_NAMES = ['c042', 'c008', 'charge_gated', 'memory']
DISCOVERY_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']


def _entropy(p):
    p = np.asarray(p, float)
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def _nondominated(x):
    """Maximize endpoint SOC and minimize deposition; diagnostic only."""
    x = np.asarray(x, float)
    return np.array([not np.any((x[:, 0] >= row[0]) & (x[:, 1] <= row[1]) &
                    ((x[:, 0] > row[0]) | (x[:, 1] < row[1]))) for row in x], bool)


def decision_history(journal, cfg):
    """Flatten evaluated selections while retaining separate utility terms."""
    selections = {(row['campaign'], int(row['round'])): row for row in journal.proposals if row.get('selected')}
    choices = []
    horizon = float(cfg['experiment']['probe_duration_s'])
    for record in journal.records:
        if record.get('stage') != 'active':
            continue
        segments = record['protocol']['segments']
        selection = record.get('selection') or selections.get((record['campaign'], int(record['round'])), {})
        item = dict(campaign=record['campaign'], round=record['round'], candidate_id=record['candidate_id'],
                    grammar=record.get('campaign_grammar', record.get('grammar')), policy='epsilon_mixture', seed=record.get('seed'),
                    eligible=bool(record.get('eligible_damage')), status=record.get('status'),
                    observation_time_s=record.get('observation_time_s'), segment_count=len(segments),
                    current_segments=sum(s['mode'] == 'I' for s in segments), voltage_segments=sum(s['mode'] == 'V' for s in segments),
                    shape_coefficients=sum(len(s['coeff']) for s in segments),
                    voltage_time_fraction=sum(float(s['duration_s']) for s in segments if s['mode'] == 'V') / horizon,
                    gross_observation_mAh=record.get('gross_observation_mAh'), gross_600s_mAh=record.get('gross_mAh'),
                    final_soc=record.get('final_soc'), acquisition=selection.get('acquisition'),
                    predicted_validity=selection.get('predicted_validity'),
                    realized_scientific_KL_nats=record.get('realized_information_nats'),
                    selection_reason=record.get('selection_reason', selection.get('selection_reason')),
                    operator=selection.get('operator'), physical_observation_id=record.get('physical_observation_id', record['candidate_id']))
        for key, value in selection.items():
            if any(word in key for word in ('rank', 'information', 'epsilon')) and not isinstance(value, (dict, list)):
                item[key] = value
        for key, prefix in [('scientific_weights_before', 'p_before_'), ('design_weights_before', 'q_before_')]:
            for name, value in zip(DISCOVERY_HYPOTHESIS_NAMES, selection.get(key, [])):
                item[prefix + name] = value
        for key, prefix in [('design_information_contributions', 'design_contribution_'),
                            ('parameter_information_contributions', 'parameter_contribution_'),
                            ('weighted_parameter_information_contributions', 'weighted_parameter_contribution_'),
                            ('combined_design_information_contributions', 'combined_design_contribution_'),
                            ('per_hypothesis_parameter_information_nats', 'conditional_parameter_information_')]:
            values = selection.get(key, [])
            if isinstance(values, dict):
                values = [values.get(name) for name in DISCOVERY_HYPOTHESIS_NAMES]
            for name, value in zip(DISCOVERY_HYPOTHESIS_NAMES, values):
                item[prefix + name] = value
        choices.append(item)
    decisions = pd.DataFrame(choices)
    for name in ['acquisition', 'predicted_validity', 'realized_scientific_KL_nats',
                 'gross_observation_mAh', 'gross_600s_mAh', 'final_soc']:
        if name in decisions:
            decisions[name] = pd.to_numeric(decisions[name], errors='coerce')
    return decisions


def acquisition_decomposition_figures(decisions, folder):
    """Prospective components of actual selections, one campaign per figure."""
    required = {'expected_hypothesis_information_nats', 'weighted_expected_parameter_information_nats',
                'expected_combined_design_information_nats'}
    if not len(decisions) or not required.issubset(decisions.columns):
        return []
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    images = []
    with plt.rc_context({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                         'axes.spines.top': False, 'axes.spines.right': False}):
        for campaign, part in decisions.groupby('campaign'):
            part = part.sort_values('round')
            fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
            for key, color, label in [
                ('expected_hypothesis_information_nats', '#0072B2', 'Hypothesis information'),
                ('weighted_expected_parameter_information_nats', '#D55E00', 'Weighted parameter information'),
                ('expected_combined_design_information_nats', '#222222', 'Combined information')]:
                axes[0].plot(part['round'], part[key], color=color, marker='o', ms=3, label=label)
            axes[0].plot(part['round'], part['acquisition'], color='#777777', linestyle='--', label='Combined × eligibility')
            axes[0].set(ylabel='Expected utility [nats]')
            axes[0].legend(ncol=2, fontsize=8)
            for name, color in zip(DISCOVERY_HYPOTHESIS_NAMES, DISCOVERY_COLORS):
                key = 'weighted_parameter_contribution_' + name
                if key in part:
                    axes[1].plot(part['round'], part[key], color=color, marker='o', ms=3, label=name)
            axes[1].axhline(0, color='#555555', lw=.7)
            axes[1].set(xlabel='Experimental generation', ylabel='Raw λ q-weighted parameter terms [nats]')
            axes[1].legend(ncol=4, fontsize=8)
            for axis in axes:
                axis.grid(alpha=.2)
                axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            weight = float(part.parameter_information_weight.iloc[0]) if 'parameter_information_weight' in part else 0.
            fig.suptitle(f'{campaign}\nJoint design decomposition; parameter-information weight λ = {weight:g}')
            fig.text(.5, .012, 'Scores average joint DKL draws. Family terms are raw Monte Carlo contributions; clipping corrections are saved. No alternate campaign is implied.', ha='center', fontsize=7.5)
            fig.tight_layout(rect=[0, .035, 1, .94])
            name = str(campaign) + '_acquisition_decomposition.png'
            fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
    return images


def extended_report(journal, cfg, summary):
    """Save the actual epsilon-mixture decisions, without unused policy panels."""
    import matplotlib.pyplot as plt

    plt.style.use('default')
    folder = journal.run_dir / 'figures' / 'discovery_v7'
    folder.mkdir(parents=True, exist_ok=True)
    records = journal.records
    campaign_meta = {}
    for record in records:
        campaign_meta.setdefault(record['campaign'], dict(
            grammar=record.get('campaign_grammar', record.get('grammar')),
            policy='epsilon_mixture', seed=record.get('seed')))
    history = []
    for row in journal.history:
        p = np.asarray(row['weights'], float)
        q = np.asarray(row['design_weights'], float)
        item = dict(campaign=row['campaign'], round=row['round'],
                    n_learning=row.get('n_learning'), **campaign_meta.get(row['campaign'], {}),
                    scientific_entropy_nats=_entropy(p), design_entropy_nats=_entropy(q),
                    design_epsilon=cfg['search']['design_epsilon'])
        for name, posterior, design in zip(DISCOVERY_HYPOTHESIS_NAMES, p, q):
            item['p_' + name], item['q_' + name] = posterior, design
        history.append(item)
    hist = pd.DataFrame(history)
    hist.to_csv(journal.run_dir / 'scientific_and_design_history.csv', index=False)
    decisions = decision_history(journal, cfg)
    decisions.to_csv(journal.run_dir / 'discovery_decisions.csv', index=False)
    images = acquisition_decomposition_figures(decisions, folder)
    for family in cfg['grammars']:
        part = hist[(hist.grammar == family) & (hist['round'] >= 0)] if len(hist) else hist
        if len(part):
            fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
            for axis, prefix, label in zip(axes[:2], ('p_', 'q_'), ('Scientific probability', 'Design weight')):
                for name, color in zip(DISCOVERY_HYPOTHESIS_NAMES, DISCOVERY_COLORS):
                    values = part.groupby('round')[prefix + name].agg(['mean', 'min', 'max'])
                    axis.plot(values.index, values['mean'], color=color, label=name)
                    axis.fill_between(values.index, values['min'], values['max'], color=color, alpha=.12)
                axis.set(ylabel=label, ylim=(-.02, 1.02)); axis.grid(alpha=.2)
            for key, color, label in [('scientific_entropy_nats', '#333333', 'Scientific entropy'),
                                       ('design_entropy_nats', '#0072B2', 'Design entropy')]:
                values = part.groupby('round')[key].mean()
                axes[2].plot(values.index, values, color=color, label=label)
            axes[0].legend(ncol=4, fontsize=8)
            axes[2].set(xlabel='Experimental generation', ylabel='Entropy [nats]')
            axes[2].legend(fontsize=8); axes[2].grid(alpha=.2)
            fig.suptitle(f'{family}: scientific support and design attention\nMean and range across search seeds; Bayesian posteriors remain separate')
            fig.tight_layout(); name = f'{family}_scientific_vs_design.png'
            fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
        part = decisions[decisions.grammar == family] if len(decisions) else decisions
        if len(part):
            fig, axes = plt.subplots(2, 2, figsize=(11, 7))
            metrics = [('segment_count', 'Segments'), ('voltage_time_fraction', 'Voltage-controlled time fraction'),
                       ('acquisition', 'Design acquisition [nats]'), ('gross_observation_mAh', 'Measured deposition [mAh]')]
            for axis, (key, label) in zip(axes.flat, metrics):
                for seed, values in part.groupby('seed'):
                    values = values.sort_values('round')
                    axis.plot(values['round'], values[key], lw=1.2, label=f'Seed {int(seed)}')
                axis.set(xlabel='Experimental generation', ylabel=label); axis.grid(alpha=.2)
            axes[0, 0].legend(fontsize=8)
            fig.suptitle(f'{family}: selected waveform path')
            fig.tight_layout(); name = f'{family}_exploration_path.png'
            fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
            contribution_columns = ['design_contribution_' + name for name in DISCOVERY_HYPOTHESIS_NAMES]
            if all(key in part for key in contribution_columns):
                fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
                for name, color in zip(DISCOVERY_HYPOTHESIS_NAMES, DISCOVERY_COLORS):
                    values = part.groupby('round')['design_contribution_' + name].mean()
                    axes[0].plot(values.index, values, color=color, label=name)
                    weights = part.groupby('round')['q_before_' + name].mean()
                    axes[1].plot(weights.index, weights, color=color, label=name)
                axes[0].axhline(0, color='#555555', lw=.5)
                axes[0].set(ylabel='Raw hypothesis-information terms [nats]')
                axes[1].set(ylabel='Design weight before selection', xlabel='Experimental generation', ylim=(-.02, 1.02))
                for axis in axes:
                    axis.legend(ncol=4, fontsize=8); axis.grid(alpha=.2)
                fig.suptitle(f'{family}: hypothesis contributions to selected experiments\nMean across search seeds; epsilon-mixture policy only')
                fig.tight_layout(); name = f'{family}_hypothesis_influence.png'
                fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
    front_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, family in zip(axes.flat, cfg['grammars']):
        candidates = [record for record in records if record.get('stage') != 'heldout' and record.get('eligible_damage')
                      and record.get('campaign_grammar', record.get('grammar')) == family
                      and np.isfinite(record.get('final_soc', np.nan)) and np.isfinite(record.get('gross_mAh', np.nan))]
        unique = {record.get('physical_program_key', record['candidate_id']): record for record in candidates}
        candidates = list(unique.values())
        if candidates:
            points = np.array([[record['final_soc'], record['gross_mAh']] for record in candidates])
            mask = _nondominated(points)
            axis.scatter(points[:, 0] * 100, points[:, 1], s=12, alpha=.18)
            front = points[mask]; front = front[np.argsort(front[:, 0])]
            axis.plot(front[:, 0] * 100, front[:, 1], 'o-', ms=4)
            for record in np.asarray(candidates, dtype=object)[mask]:
                front_rows.append(dict(grammar=family, candidate_id=record['candidate_id'], final_soc=record['final_soc'],
                                       gross_600s_mAh=record['gross_mAh'], stage=record['stage'], seed=record.get('seed')))
        axis.set(title=family, xlabel='SOC at 600 s [%]', ylabel='Gross deposition at 600 s [mAh]'); axis.grid(alpha=.2)
    fig.suptitle('Observed physical fronts: learning data only\nDescriptive union across search seeds; reserved outcomes excluded')
    fig.tight_layout(); fig.savefig(folder / 'physical_fronts_600s.png', dpi=150); plt.close(fig)
    images.append('physical_fronts_600s.png')
    pd.DataFrame(front_rows).to_csv(journal.run_dir / 'physical_fronts_600s.csv', index=False)
    campaign_rows = []
    for row in summary['campaigns']:
        physical = [record for record in records if record['campaign'] == row['campaign'] and record.get('stage') == 'active']
        campaign_rows.append(dict(campaign=row['campaign'], **campaign_meta.get(row['campaign'], {}),
                                 adaptive_attempts=len(physical), eligible_adaptive=sum(bool(record.get('eligible_damage')) for record in physical),
                                 leader=row['leading_hypothesis'], conclusion=row['conclusion_status'],
                                 max_scientific_probability=max(row['relative_model_probabilities'].values()),
                                 heldout_eligible=sum(bool(record.get('eligible_damage')) for record in records
                                                      if record['campaign'] == row['campaign'] and record.get('stage') == 'heldout')))
    pd.DataFrame(campaign_rows).to_csv(journal.run_dir / 'campaign_summary.csv', index=False)
    result = dict(default_design_epsilon=cfg['search']['design_epsilon'],
                  parameter_information_weight=cfg['search'].get('parameter_information_weight', 0.), planned_budget=cfg.get('resolved_budget'),
                  candidate_populations='candidate_pools/*.jsonl.gz; indexed by candidate_pool_index.jsonl',
                  scientific_vs_design='scientific_and_design_history.csv', decisions='discovery_decisions.csv',
                  campaign_summary='campaign_summary.csv', figure_folder='figures/discovery_v7', figures=images,
                  observations_are='Deterministic simulator observations; search seeds are algorithmic replicates.',
                  information_note='Legacy design-information keys describe hypothesis information only. Combined utility adds lambda times within-family parameter information, then multiplies eligibility. Raw family terms and clipping corrections are separate. Realized scientific KL uses the scientific posterior and is not a realized version of the combined objective.',
                  same_pool_rank_note='Hypothesis-only ranks reuse the joint-search candidate pool; they are diagnostics, not a physically evaluated alternative campaign.',
                  complexity_note='Orders are fixed; waveform complexity and physical fronts are diagnostics, not rewards.')
    save_json(journal.run_dir / 'discovery_diagnostics.json', result)
    lines = ['# V7 joint hypothesis and parameter discovery', '',
             'Scientific probabilities and numerical functional parameters are updated from eligible learning observations. ',
             'Design weights use q = 0.8 p + 0.05 for each hypothesis. The acquisition combines hypothesis information with lambda-weighted structural-parameter information; scientific evidence is unchanged.', '',
             '| Campaign | Leader | Assessment |', '| --- | --- | --- |']
    lines += [f"| {row['campaign']} | {row['leader']} | {row['conclusion']} |" for row in campaign_rows]
    lines += ['', '## Outputs', '',
              '- scientific_and_design_history.csv: posterior probabilities and prospective design weights.',
              '- discovery_decisions.csv: hypothesis, parameter and combined acquisition components, raw family contributions, waveform complexity, and measured outcomes.',
              '- figures/discovery_v7/*_acquisition_decomposition.png: per-generation expected utility and family parameter contributions for each campaign.',
              '- campaign_summary.csv: actual generations, eligible observations, and held-out conclusions.',
              '- heldout_metrics.csv and dkl_response_metrics.csv: reserved predictive checks.',
              '- physical_fronts_600s.csv: learning-only endpoint SOC/deposition fronts.',
              '- candidate_pool_index.jsonl: complete compressed candidate populations and hashes.', '',
              'LIGHT checks execution. Relative posterior dominance alone does not establish a physical law.']
    (journal.run_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


# V7 implementation: github-01
"""Optional authenticated GitHub export for a self-contained notebook run.

Authentication is local to the notebook runtime. A ChatGPT connector session is
not inherited by Colab. No credential is written to an artifact or printed.
The exporter preserves the current repository tree and never force-pushes.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class GitHubExportError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def github_token():
    """Get a notebook-runtime secret without exposing it in outputs."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata
        token = userdata.get("GITHUB_TOKEN")
        return str(token).strip() if token else None
    except (ImportError, KeyError, RuntimeError):
        return None
    except Exception:
        # Colab's SecretNotFoundError and NotebookAccessError are optional types.
        return None


def _settings(cfg):
    values = dict(cfg.get("github", {}))
    values.setdefault("mode", "required")
    values.setdefault("required", False)
    values.setdefault("repository", "SergeiVKalinin/PYBAMM_Optimization")
    values.setdefault("branch", "main")
    values.setdefault("results_path", "4 Hypothesis Based Discovery/results_v7")
    values.setdefault("max_blob_mib", 30)
    values.setdefault("max_commit_retries", 3)
    return values


def _request(token, method, route, payload=None, retries=2):
    url = "https://api.github.com/" + route.lstrip("/")
    encoded = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "PyBaMM-Active-Hypotheses-Notebook", "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=encoded, method=method, headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read()
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as exc:
            content = exc.read()
            try:
                message = json.loads(content).get("message", "GitHub request failed")
            except (ValueError, UnicodeError):
                message = "GitHub request failed"
            message = (str(message).replace(token, "[redacted]") if token else str(message))[:300]
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            raise GitHubExportError(f"GitHub HTTP {exc.code}: {message}", status=exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            # A reference update may have succeeded despite a network timeout.
            # Its caller checks the branch before deciding whether to retry.
            if method in {"GET", "POST"} and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            raise GitHubExportError("GitHub network request failed; local results are preserved.") from None


def _validate_settings(settings, run_dir):
    repository = settings["repository"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GitHub repository must have the form owner/name")
    branch = str(settings["branch"])
    if not branch or branch.startswith("/") or ".." in branch or "?" in branch or "#" in branch:
        raise ValueError("Invalid GitHub branch name")
    prefix = str(settings["results_path"]).strip("/")
    if not prefix or any(part in {"", ".", ".."} for part in prefix.split("/")):
        raise ValueError("results_path must be a repository-relative directory")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_dir.name):
        raise ValueError("Run directory name must be a safe, unique run identifier")
    size = float(settings["max_blob_mib"])
    if not 1 <= size < 45:
        raise ValueError("max_blob_mib must be at least 1 and below 45 MiB")
    return repository, branch, prefix + "/" + run_dir.name


def _iter_files(run_dir, stage):
    # Fresh preflight is small; resumed preflight must publish a complete coherent
    # snapshot, including any local progress after the prior remote checkpoint.
    choices = sorted(run_dir.rglob("*"))
    for path in choices:
        if not path.is_file() or path.is_symlink() or path.suffix in {".tmp", ".pyc", ".zip"}:
            continue
        relative = path.relative_to(run_dir)
        if any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in relative.parts):
            continue
        if path.name in {"publication_receipt.json", "latest_verified_publication.json", ".github_blob_cache.json", ".github_committed_index.json"}:
            continue
        yield relative.as_posix(), path


JOURNAL_CHUNK_BYTES = 1024 * 1024
TREE_BATCH_SIZE = 80


def _prepare_payload(run_dir, settings, stage):
    """Describe one immutable snapshot without rewriting growing remote journals.

    Canonical JSONL files remain ordinary local journals. GitHub stores fixed-size
    gzip byte chunks and a small reconstruction manifest; completed byte chunks
    never change. Recovery recreates byte-identical local journals before checking
    the scientific integrity manifest. Other large artifacts retain binary parts.
    """

    write_integrity_manifest(run_dir)
    limit = int(float(settings["max_blob_mib"]) * 1024 * 1024)
    output, storage = [], []
    for relative, path in _iter_files(run_dir, stage):
        length = path.stat().st_size
        if path.suffix == ".jsonl":
            chunks, digest = [], hashlib.sha256()
            with path.open("rb") as stream:
                index = 0
                while True:
                    data = stream.read(min(JOURNAL_CHUNK_BYTES, limit))
                    if not data:
                        break
                    digest.update(data)
                    compressed = gzip.compress(data, compresslevel=6, mtime=0)
                    compressed_sha = hashlib.sha256(compressed).hexdigest()
                    name = f"journal_chunks/{relative}/{index:06d}_{compressed_sha[:20]}.gz"
                    chunks.append({"path": name, "bytes": len(compressed),
                                   "sha256": compressed_sha, "uncompressed_bytes": len(data),
                                   "uncompressed_sha256": hashlib.sha256(data).hexdigest()})
                    output.append({"path": name, "data": compressed})
                    index += 1
            metadata = {"schema_version": "jsonl-gzip-chunks-1", "original_path": relative,
                        "original_bytes": length, "sha256": digest.hexdigest(), "chunks": chunks,
                        "reconstruction": "Decompress listed chunks and concatenate bytes in order."}
            output.append({"path": relative + ".chunks.json",
                           "data": json.dumps(metadata, indent=2).encode()})
            continue
        if length <= limit:
            output.append({"path": relative, "file": path, "offset": 0, "length": length})
            continue
        parts, digest = [], hashlib.sha256()
        with path.open("rb") as stream:
            index = 0
            while True:
                data = stream.read(limit)
                if not data:
                    break
                digest.update(data)
                name = relative + f".part{index:04d}"
                parts.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
                output.append({"path": name, "file": path, "offset": index * limit, "length": len(data)})
                index += 1
        metadata = {"original_path": relative, "original_bytes": length, "sha256": digest.hexdigest(),
                    "reconstruction": "Concatenate listed parts and verify original SHA256.", "parts": parts}
        storage.append(metadata)
        output.append({"path": relative + ".parts.json", "data": json.dumps(metadata, indent=2).encode()})
    if storage:
        output.append({"path": "github_large_files.json", "data": json.dumps({"split_artifacts": storage}, indent=2).encode()})
    return output, storage


# V7 implementation: github-02
from __future__ import annotations

def _read_payload(item):
    if "data" in item:
        return item["data"]
    with item["file"].open("rb") as stream:
        stream.seek(item["offset"])
        return stream.read(item["length"])


def _load_index(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _atomic_index(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
    temporary.replace(path)


def _bounded_tree_update(token, route, base_tree, updates):
    """Apply small immutable tree deltas, splitting the observed HTTP-422 case."""
    def apply(base, batch):
        try:
            return _request(token, "POST", route + "/git/trees",
                            {"base_tree": base, "tree": batch})["sha"]
        except GitHubExportError as exc:
            if exc.status != 422 or len(batch) <= 1:
                raise
            middle = len(batch) // 2
            return apply(apply(base, batch[:middle]), batch[middle:])
    tree = base_tree
    for offset in range(0, len(updates), TREE_BATCH_SIZE):
        tree = apply(tree, updates[offset:offset + TREE_BATCH_SIZE])
    return tree


def _transport_path(path):
    return (path.startswith("journal_chunks/") or path.endswith((".chunks.json", ".parts.json"))
            or bool(re.search(r"\.part\d{4}$", path)) or path == "github_large_files.json")


def _publish(run_dir, cfg, stage, token):
    settings = _settings(cfg)
    repository, branch, destination = _validate_settings(settings, run_dir)
    route = f"repos/{repository}"
    meta = _request(token, "GET", route)
    if meta.get("archived"):
        raise GitHubExportError("The destination repository is archived")
    if meta.get("permissions", {}).get("push") is False:
        raise GitHubExportError("The notebook credential has no push permission for this repository")
    branch_component = urllib.parse.quote(branch, safe="/")
    ref_route = route + "/git/ref/heads/" + branch_component
    update_route = route + "/git/refs/heads/" + branch_component
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("A run manifest must exist before GitHub publication")
    payloads, split_metadata = _prepare_payload(run_dir, settings, stage)
    manifest_bytes = manifest_path.read_bytes()
    local_manifest = json.loads(manifest_bytes)
    cache_file = run_dir / ".github_blob_cache.json"
    committed_file = run_dir / ".github_committed_index.json"
    cache = _load_index(cache_file)
    if cache.get("repository") != repository:
        cache = {"repository": repository, "blobs": {}}
    cache.setdefault("blobs", {})
    committed = _load_index(committed_file)
    scope = {"repository": repository, "branch": branch, "destination": destination}
    if any(committed.get(key) != value for key, value in scope.items()):
        committed = {}
    new_paths = {item["path"] for item in payloads}
    transformed_originals = ({entry["original_path"] for entry in split_metadata}
                            | {item["path"][:-len(".chunks.json")] for item in payloads
                               if item["path"].endswith(".chunks.json")})
    elements, byte_count, uploaded_bytes, uploaded_blobs = {}, 0, 0, 0
    commit_sha = None
    for attempt in range(int(settings["max_commit_retries"])):
        head = _request(token, "GET", ref_route)["object"]["sha"]
        head_commit = _request(token, "GET", route + "/git/commits/" + head)
        existing_route = (route + "/contents/" + urllib.parse.quote(destination + "/manifest.json", safe="/")
                          + "?ref=" + head)
        try:
            existing = _request(token, "GET", existing_route, retries=0)
        except GitHubExportError as exc:
            if exc.status != 404:
                raise
            existing = None
        if existing:
            old = json.loads(base64.b64decode(existing["content"]))
            if (old.get("run_id") != local_manifest.get("run_id") or
                    old.get("created_utc") != local_manifest.get("created_utc")):
                raise GitHubExportError("The results directory belongs to another run; choose a new run_id")
            if int(old.get("physical_outcomes_durable", 0)) > int(local_manifest.get("physical_outcomes_durable", 0)):
                raise GitHubExportError("GitHub has newer outcomes for this run; restore that checkpoint before continuing")
            if committed.get("commit_sha") == head:
                prior = dict(committed.get("paths", {}))
            else:

                prior = {path: value["sha"] for path, value in
                         _remote_tree(_request, token, repository, head, destination).items()}
        else:
            prior = {}
        if not elements:
            for item in payloads:
                data = _read_payload(item)
                byte_count += len(data)
                digest = hashlib.sha256(data).hexdigest()
                cached = cache["blobs"].get(item["path"], {})
                uploaded_this = False
                git_sha = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
                if prior.get(item["path"]) == git_sha:
                    blob_sha = git_sha
                elif cached.get("digest") == digest:
                    blob_sha = cached["sha"]
                else:
                    blob = _request(token, "POST", route + "/git/blobs",
                                    {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"})
                    blob_sha = blob["sha"]
                    uploaded_bytes += len(data)
                    uploaded_blobs += 1
                    uploaded_this = True
                elements[item["path"]] = blob_sha
                cache["blobs"][item["path"]] = {"digest": digest, "sha": blob_sha}
                if uploaded_this:
                    _atomic_index(cache_file, cache)
            _atomic_index(cache_file, cache)
        updates = [{"path": destination + "/" + path, "mode": "100644", "type": "blob", "sha": sha}
                   for path, sha in elements.items() if prior.get(path) != sha]
        deleted = {path for path in prior if path not in new_paths
                   and (_transport_path(path) or path in transformed_originals)}
        updates.extend({"path": destination + "/" + path, "mode": "100644", "type": "blob", "sha": None}
                       for path in sorted(deleted))
        tree_sha = _bounded_tree_update(token, route, head_commit["tree"]["sha"], updates)
        if not updates:
            commit_sha = head
            break
        commit = _request(token, "POST", route + "/git/commits", {
            "message": f"Store {stage} active hypothesis run {run_dir.name}",
            "tree": tree_sha, "parents": [head]})
        commit_sha = commit["sha"]
        try:
            _request(token, "PATCH", update_route, {"sha": commit_sha, "force": False}, retries=0)
            break
        except GitHubExportError as exc:
            latest = _request(token, "GET", ref_route)["object"]["sha"]
            if latest == commit_sha:
                break
            if latest != head and attempt + 1 < int(settings["max_commit_retries"]):
                continue
            raise exc
    else:
        raise GitHubExportError("Concurrent branch updates prevented publication; retry upload without rerunning simulations")
    verify_route = (route + "/contents/" + urllib.parse.quote(destination + "/manifest.json", safe="/")
                    + "?ref=" + commit_sha)
    remote_bytes = base64.b64decode(_request(token, "GET", verify_route)["content"])
    if hashlib.sha256(remote_bytes).digest() != hashlib.sha256(manifest_bytes).digest():
        raise GitHubExportError("The committed manifest differs from the local snapshot; inspect the commit before retrying")
    # Uploaded blobs can exist after a failed publication. Only this separately
    # verified index is allowed to represent the committed repository state.
    committed_paths = {path: sha for path, sha in prior.items() if path not in deleted}
    committed_paths.update(elements)
    _atomic_index(committed_file, {**scope, "commit_sha": commit_sha, "paths": committed_paths})
    cache["blobs"] = {path: value for path, value in cache["blobs"].items() if path in new_paths}
    _atomic_index(cache_file, cache)
    result_url = "https://github.com/" + repository + "/tree/" + commit_sha + "/" + urllib.parse.quote(destination, safe="/")
    return {"status": "published", "stage": stage, "repository": repository, "branch": branch,
            "commit_sha": commit_sha, "results_url": result_url, "manifest_verified": True,
            "published_files": len(elements), "published_bytes": byte_count,
            "changed_paths": len(updates), "uploaded_blobs": uploaded_blobs, "uploaded_bytes": uploaded_bytes,
            "split_artifacts": split_metadata,
            "journal_storage": "immutable gzip chunks; exact local reconstruction on restore",
            "physical_attempts_at_snapshot": local_manifest.get("physical_attempts_total", local_manifest.get("actual_simulator_calls", 0)),
            "logical_observations_at_snapshot": local_manifest.get("observations", 0),
            "checkpoint_integrity": "checkpoint_integrity.json", "resumable": True}


def publish_results(run_dir, cfg, stage="completed"):
    """Publish one coherent result bundle, or explicitly retain a local-only run.

    cfg['github']['mode'] is 'auto', 'required', or 'off'. 'auto' attempts export
    only when a runtime credential is available. Set required=True (or mode
    'required') to abort before an expensive campaign when the preflight fails.
    """
    run_dir = Path(run_dir)
    settings = _settings(cfg)
    mode = str(settings.get("mode", "auto")).lower()
    required = bool(settings.get("required")) or mode == "required"
    if mode in {"off", "disabled", "false"}:
        return {"status": "disabled", "stage": stage, "local_results": str(run_dir)}
    token = github_token()
    if not token:
        message = "GitHub export is not configured in this runtime. Set a GITHUB_TOKEN secret with repository Contents write permission; local results remain available."
        if required:
            raise GitHubExportError(message)
        print(message)
        return {"status": "not_configured", "stage": stage, "local_results": str(run_dir)}
    try:
        result = _publish(run_dir, cfg, stage, token)
    except Exception as exc:
        message = str(exc).replace(token, "[redacted]")
        if required:
            raise GitHubExportError(message, getattr(exc, "status", None)) from None
        print("GitHub publication failed. Local results are preserved; upload can be retried without simulation. " + message)
        return {"status": "failed", "stage": stage, "error": message, "local_results": str(run_dir)}
    print(f"GitHub {stage} publication verified: {result['results_url']}")
    return result


# V7 implementation: github-03
from __future__ import annotations

def preflight_publish(run_dir, cfg):
    """Perform the small authenticated write check before campaign execution."""
    return publish_results(run_dir, cfg, stage="started")


# V7 implementation: restore-01
"""Verified local/commit-pinned recovery for any V7 study checkpoint.

Recovery never migrates scientific settings or sources. Remote files are staged,
verified and installed atomically; credentials are never written to artifacts.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlparse


INTEGRITY_NAME = "checkpoint_integrity.json"
CRITICAL_PACKAGES = ("numpy", "scipy", "torch", "pybamm", "pybammsolvers", "casadi")
EXCLUDED_NAMES = {INTEGRITY_NAME, "publication_receipt.json", ".github_blob_cache.json",
                  "restore_receipt.json", "github_large_files.json", ".github_committed_index.json",
                  "latest_verified_publication.json"}


def sha256_file(path, size=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        remaining = size
        while remaining is None or remaining > 0:
            block = stream.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
        if remaining not in (None, 0):
            raise ValueError("Artifact is shorter than its verified checkpoint prefix")
    return digest.hexdigest()


def science_signature(cfg):
    payload = {k: v for k, v in cfg.items() if k not in {"github", "run_id"}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _relative(value):
    value = str(value)
    path = PurePosixPath(value)
    if (not value or "\\" in value or path.is_absolute()
            or any(part in {"", ".", ".."} for part in value.split("/"))):
        raise ValueError("Unsafe checkpoint artifact path")
    return path.as_posix()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def write_integrity_manifest(run_dir):
    """Describe an immutable publication snapshot, excluding transport metadata."""
    root = Path(run_dir)
    files = {}
    for path in sorted(root.rglob("*")):
        if (not path.is_file() or path.is_symlink() or path.name in EXCLUDED_NAMES
                or path.suffix in {".tmp", ".pyc", ".zip"}
                or any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in path.relative_to(root).parts)):
            continue
        relative = path.relative_to(root).as_posix()
        files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    required = {"manifest.json", "config.json", "environment.json", "source_hashes.json"}
    if not required.issubset(files):
        raise ValueError("Checkpoint must contain manifest, configuration, environment and source hashes")
    cfg = json.loads((root / "config.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    value = {"schema_version": "active-hypotheses-checkpoint-1", "run_id": manifest["run_id"],
             "science_signature": science_signature(cfg), "status": manifest.get("status"),
             "created_utc": datetime.now(timezone.utc).isoformat(), "files": files}
    _atomic_json(root / INTEGRITY_NAME, value)
    return value


def verify_integrity(run_dir, allow_local_progress=False):
    """Verify a snapshot, or immutable files and append-only local progress.

    Local crash recovery can legitimately contain journal rows after the last
    publication. Their saved prefix must remain intact; newer traces are also
    checked against per-row hashes when available. Scientific/source/environment
    compatibility is checked separately before any resume mutation.
    """
    root = Path(run_dir)
    index_path = root / INTEGRITY_NAME
    if not index_path.exists():
        if allow_local_progress:
            return {"status": "local_prepublication", "verified_files": 0}
        raise ValueError("No checkpoint_integrity.json; this is not a verified V7 checkpoint")
    index = json.loads(index_path.read_text())
    if index.get("schema_version") != "active-hypotheses-checkpoint-1":
        raise ValueError("Unsupported checkpoint integrity schema")
    immutable_roots = {"source_code", "traces", "candidate_pools", "seed_designs", "campaign_designs", "frozen_forecasts"}
    immutable_names = {"config.json", "environment.json", "source_hashes.json"}
    verified = 0
    for name, expected in index["files"].items():
        relative = _relative(name)
        path = root / relative
        immutable = PurePosixPath(relative).parts[0] in immutable_roots or relative in immutable_names
        append_only = relative.endswith(".jsonl")
        if allow_local_progress and not immutable and not append_only:
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing or unsafe checkpoint artifact: " + relative)
        expected_size = int(expected["bytes"])
        actual_size = path.stat().st_size
        if allow_local_progress and append_only:
            if actual_size < expected_size or sha256_file(path, expected_size) != expected["sha256"]:
                raise ValueError("Checkpoint journal prefix differs: " + relative)
        elif actual_size != expected_size or sha256_file(path) != expected["sha256"]:
            raise ValueError("Checkpoint SHA256/size mismatch: " + relative)
        verified += 1
    return {"status": "verified_local_progress" if allow_local_progress else "verified_snapshot",
            "verified_files": verified, "run_id": index.get("run_id")}


def verify_resume_compatibility(run_dir, cfg, source_dir, current_environment, notebook_code=None):
    root = Path(run_dir)
    saved_cfg = json.loads((root / "config.json").read_text())
    if science_signature(saved_cfg) != science_signature(cfg):
        raise ValueError("Resume requires identical scientific settings; use a new run for changed settings")
    saved_sources = json.loads((root / "source_hashes.json").read_text())
    if notebook_code is not None:
        current_sources = {"ah_notebook.py": hashlib.sha256(notebook_code.encode("utf-8")).hexdigest()}
    else:
        supplied_root = Path(source_dir) if source_dir is not None else root / "source_code"
        current_sources = {p.name: sha256_file(p) for p in sorted(supplied_root.glob("ah_*.py"))}
    archived_sources = {p.name: sha256_file(p) for p in sorted((root / "source_code").glob("ah_*.py"))}
    if not saved_sources or saved_sources != current_sources or saved_sources != archived_sources:
        raise ValueError("Resume source hashes differ; use the same notebook code or start a new run")
    saved_environment = json.loads((root / "environment.json").read_text())
    problems = []
    if saved_environment.get("python", "").split(".")[:2] != current_environment.get("python", "").split(".")[:2]:
        problems.append("Python major/minor")
    for name in CRITICAL_PACKAGES:
        old = saved_environment.get("packages", {}).get(name)
        current = current_environment.get("packages", {}).get(name)
        if old != current:
            problems.append(f"{name}: archived {old}, current {current}")
    if problems:
        raise ValueError("Resume environment is incompatible: " + "; ".join(problems))
    return {"source_hashes_verified": True, "environment_compatible": True,
            "science_signature": science_signature(cfg)}


def verify_journal_traces(run_dir, records):
    root = Path(run_dir)
    checked = {}
    ids = set()
    for row in records:
        cid = row["candidate_id"]
        if cid in ids:
            raise ValueError("Duplicate durable candidate ID: " + cid)
        ids.add(cid)
        path = row.get("trace_path")
        if not path:
            continue
        relative = _relative(path)
        target = root / relative
        if not target.is_file() or target.is_symlink():
            raise ValueError("Missing referenced physical trace: " + relative)
        digest = row.get("trace_sha256")
        if digest:
            if relative not in checked:
                checked[relative] = sha256_file(target)
            actual = checked[relative]
            if actual != digest:
                raise ValueError("Physical trace checksum mismatch: " + relative)
    return {"records_checked": len(records), "trace_checksums_verified": len(checked)}


# V7 implementation: restore-02
from __future__ import annotations

def _remote_tree(request, token, repository, commit_sha, run_path):
    route = "repos/" + repository
    commit = request(token, "GET", route + "/git/commits/" + commit_sha)
    tree_sha = commit["tree"]["sha"]
    for part in PurePosixPath(_relative(run_path)).parts:
        tree = request(token, "GET", route + "/git/trees/" + tree_sha)
        matching = [entry for entry in tree["tree"] if entry["path"] == part and entry["type"] == "tree"]
        if len(matching) != 1:
            raise ValueError("Checkpoint directory is absent at the pinned commit")
        tree_sha = matching[0]["sha"]
    tree = request(token, "GET", route + "/git/trees/" + tree_sha + "?recursive=1")
    if tree.get("truncated"):
        raise ValueError("GitHub checkpoint tree is truncated; restore from its complete results ZIP instead")
    return {entry["path"]: entry for entry in tree["tree"] if entry["type"] == "blob"}


def _restore_chunked_journal(staging, relative, expected, download):
    """Rebuild a canonical JSONL journal from verified compressed byte chunks."""
    metadata_path = download(relative + ".chunks.json")
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("schema_version") != "jsonl-gzip-chunks-1"
            or metadata.get("original_path") != relative
            or metadata.get("sha256") != expected["sha256"]
            or int(metadata.get("original_bytes", -1)) != int(expected["bytes"])):
        raise ValueError("Chunked-journal metadata does not match the integrity manifest")
    original = staging / _relative(relative)
    original.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with original.open("wb") as output:
        for chunk in metadata["chunks"]:
            name = _relative(chunk["path"])
            if not name.startswith("journal_chunks/" + relative + "/"):
                raise ValueError("Chunked-journal part is outside its declared journal")
            path = download(name)
            if path.stat().st_size != int(chunk["bytes"]) or sha256_file(path) != chunk["sha256"]:
                raise ValueError("Compressed journal chunk checksum mismatch")
            length = int(chunk["uncompressed_bytes"])
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Invalid uncompressed journal chunk size")
            with gzip.open(path, "rb") as stream:
                data = stream.read(length + 1)
            if len(data) != length or hashlib.sha256(data).hexdigest() != chunk["uncompressed_sha256"]:
                raise ValueError("Decompressed journal chunk checksum mismatch")
            output.write(data)
            total += length
            path.unlink()
    if total != int(expected["bytes"]) or sha256_file(original) != expected["sha256"]:
        raise ValueError("Reconstructed journal differs from the integrity manifest")
    metadata_path.unlink()


def restore_run_from_github(repository, run_path, destination, ref="main", token=None,
                            source_dir=None, expected_config=None, current_environment=None, notebook_code=None):
    """Restore one run at the latest commit of ref, pinned before any download."""


    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Repository must have the form owner/name")
    run_path = _relative(run_path)
    target = Path(destination).resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError("Restore destination must be absent or empty; existing local work is preserved")
    credential = token or github_token() or ""
    route = "repos/" + repository
    # The commit endpoint accepts a branch, tag or full SHA. Every subsequent
    # request uses its immutable SHA, never a moving branch reference.
    pinned = _request(credential, "GET", route + "/commits/" + quote(str(ref), safe=""))["sha"]
    entries = _remote_tree(_request, credential, repository, pinned, run_path)
    if INTEGRITY_NAME not in entries:
        raise ValueError("The requested result directory has no verified V7 checkpoint manifest")
    staging = target.with_name(target.name + ".restore-" + uuid.uuid4().hex[:10])
    staging.mkdir(parents=True, exist_ok=False)
    try:
        def download(relative):
            name = _relative(relative)
            entry = entries.get(name)
            if entry is None or entry.get("mode") == "120000":
                raise ValueError("Missing or unsafe remote artifact: " + name)
            blob = _request(credential, "GET", route + "/git/blobs/" + entry["sha"])
            if blob.get("encoding") != "base64":
                raise ValueError("Unsupported GitHub blob encoding")
            data = base64.b64decode(blob["content"], validate=False)
            if len(data) != int(entry.get("size", len(data))):
                raise ValueError("Remote artifact length differs: " + name)
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return path
        index = json.loads(download(INTEGRITY_NAME).read_text())
        for relative, expected in index["files"].items():
            relative = _relative(relative)
            if relative + ".chunks.json" in entries:
                _restore_chunked_journal(staging, relative, expected, download)
            elif relative in entries:
                download(relative)
            else:
                metadata = json.loads(download(relative + ".parts.json").read_text())
                if metadata.get("original_path") != relative or metadata.get("sha256") != expected["sha256"]:
                    raise ValueError("Split-artifact metadata does not match the integrity manifest")
                original = staging / relative
                original.parent.mkdir(parents=True, exist_ok=True)
                with original.open("wb") as output:
                    for part in metadata["parts"]:
                        path = download(part["path"])
                        if path.stat().st_size != int(part["bytes"]) or sha256_file(path) != part["sha256"]:
                            raise ValueError("Split-artifact part checksum mismatch")
                        with path.open("rb") as stream:
                            shutil.copyfileobj(stream, output)
                        path.unlink()
                (staging / (relative + ".parts.json")).unlink()
        integrity = verify_integrity(staging)
        saved_cfg = json.loads((staging / "config.json").read_text())
        compatible = verify_resume_compatibility(staging, expected_config or saved_cfg,
            source_dir or staging / "source_code", current_environment or environment_info(), notebook_code=notebook_code)
        rows = [json.loads(line) for line in (staging / "evaluations.jsonl").read_text().splitlines() if line.strip()] if (staging / "evaluations.jsonl").exists() else []
        verify_journal_traces(staging, rows)
        receipt = {"status": "restored_verified", "repository": repository, "commit_sha": pinned,
                   "run_path": run_path, "integrity": integrity, **compatible}
        _atomic_json(staging / "restore_receipt.json", receipt)
        manifest = json.loads((staging / "manifest.json").read_text())
        _atomic_json(staging / "latest_verified_publication.json", {
            "status": "published", "stage": "restored_checkpoint", "repository": repository,
            "commit_sha": pinned,
            "results_url": "https://github.com/" + repository + "/tree/" + pinned + "/" + quote(run_path, safe="/"),
            "manifest_verified": True, "resumable": True,
            "physical_attempts_at_snapshot": manifest.get("physical_attempts_total", manifest.get("actual_simulator_calls", 0)),
            "logical_observations_at_snapshot": manifest.get("observations", 0)})
        if target.exists():
            target.rmdir()
        staging.replace(target)
        return {**receipt, "run_dir": str(target)}
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def restore_from_github_url(url, destination, **kwargs):
    parsed = urlparse(str(url))
    parts = [unquote(part) for part in parsed.path.strip("/").split("/")]
    if parsed.netloc.lower() != "github.com" or len(parts) < 5 or parts[2] not in {"tree", "blob"}:
        raise ValueError("Provide a GitHub tree URL for the saved run, preferably commit-pinned")
    path = "/".join(parts[4:])
    if parts[2] == "blob" and path.endswith("/manifest.json"):
        path = path[:-len("/manifest.json")]
    return restore_run_from_github("/".join(parts[:2]), path, destination, ref=parts[3], **kwargs)


# V7 implementation: validation-01
"""Preflight checks and clearly labeled synthetic feature-oracle evaluation."""
from __future__ import annotations
import copy
import json
import time
from pathlib import Path
import numpy as np


def algebra_checks(config, repetitions=24):




    rng=np.random.default_rng(20261225)
    errors=[]; checked=0
    for degree,harmonics in [(3,2),(5,4)]:
        cfg=copy.deepcopy(config);cfg['grammar'].update(lagrange_degree=degree,fourier_harmonics=harmonics)
        for family in GRAMMARS:
            for _ in range(repetitions):
                p=sample_protocol(family,cfg,rng)
                s=p['segments'][0];a,b=sorted(rng.uniform(0,1,2))
                piece=restrict_segment(s,family,a,b,cfg)
                u=np.linspace(0,1,201)
                error=float(np.max(np.abs(segment_value(piece,family,u)-segment_value(s,family,a+(b-a)*u))))
                errors.append(error)
                if error>1e-9:raise AssertionError('Exact restriction changed the command')
                child,_=mutate_protocol(p,cfg,rng)
                other=sample_protocol(family,cfg,rng)
                cross,_=crossover_protocol(p,other,cfg,rng)
                for proposed in (p,child,cross):
                    if abs(sum(s['duration_s'] for s in proposed['segments'])-600)>1e-8:
                        raise AssertionError('Fixed-horizon operator changed the probe duration')
                checked+=1
    cfg=copy.deepcopy(config)
    a={'grammar':'hold','segments':[constant_segment('I',600.,-4.,'hold',cfg)]}
    b={'grammar':'hold','segments':[constant_segment('I',300.,-4.,'hold',cfg),constant_segment('I',300.,-4.,'hold',cfg)]}
    if physical_program_key(a)!=physical_program_key(b):raise AssertionError('Equivalent hold splits have different physical identity')
    b=with_readout(b,cfg,value=150.)
    c=copy.deepcopy(b);c['segments'][-1]['coeff']=[-7.]
    if observation_key(b,cfg)!=observation_key(c,cfg):raise AssertionError('Future suffix changed observation identity')
    if not np.allclose(encode_action(b,cfg),encode_action(c,cfg),atol=0,rtol=0):
        raise AssertionError('Future suffix leaked into causal encoder')
    return dict(status='passed',cases=checked,orders_tested=[[3,2],[5,4]],
                maximum_restriction_error=max(errors),physical_and_prefix_identity=True)


def inference_checks(config):

    rng=np.random.default_rng(1979)
    bank=HypothesisBank(config)
    original=bank.weights.copy()
    q=bank.design_weights(.2)
    np.testing.assert_allclose(q,.8*original+.05)
    np.testing.assert_array_equal(bank.weights,original)
    zero=bank.information_gain(np.zeros((3,4)),rng,n_samples=48,design_weights=q)
    np.testing.assert_allclose(zero,0.,atol=1e-10)
    scales=np.asarray(bank.feature_scales)
    x=rng.uniform(.2,2.,(24,4)); F=scales*np.expm1(x);y=1.2*x[:,1]
    bank.fit(F,y);p=bank.weights.copy();q=bank.design_weights(.2)
    if np.any(q<.05-1e-14):raise AssertionError('Design floor failed')
    candidates=scales*np.expm1(rng.uniform(.2,2.,(12,4)))
    value=bank.information_gain(candidates,np.random.default_rng(9),n_samples=48,design_weights=q)
    if not np.all(np.isfinite(value)) or np.any(value<0):raise AssertionError('Invalid acquisition')
    np.testing.assert_array_equal(bank.weights,p)
    eps0=bank.information_gain(candidates,np.random.default_rng(10),n_samples=48,design_weights=bank.design_weights(0.))
    original0=bank.information_gain(candidates,np.random.default_rng(10),n_samples=48)
    np.testing.assert_allclose(eps0,original0,atol=1e-12)
    return dict(status='passed',zero_information_for_identical_predictions=True,
                design_does_not_mutate_scientific_posterior=True,epsilon_zero_equivalence=True,
                planted_c008_probability=float(p[1]),minimum_design_weight=float(q.min()),
                largest_design_information=float(value.max()))


def synthetic_recovery(config, output_dir):
    """Abstract descriptor-oracle tests; no PyBaMM calls and no DKL claim.

    The independently varied synthetic feature matrix is not asserted to be
    realizable by a battery. This isolates selection/evidence logic and tests
    four planted mean laws plus a deliberately missing mean law.
    """


    full=config['profile'] != 'LIGHT'
    repetitions=int(config.get('validation',{}).get('synthetic_seeds',10 if full else 1))
    rounds=int(config.get('validation',{}).get('synthetic_rounds',40 if full else 8))
    candidates=128 if full else 64
    results=[];started=time.perf_counter()
    for seed in range(repetitions):
        rng=np.random.default_rng(1800+seed)
        x=rng.uniform(.3,2.5,(candidates+48,4))
        scales=np.asarray([1.,1.,.1,.1]);F=scales*np.expm1(x)
        initial=np.arange(8);pool=np.arange(8,candidates);test=np.arange(candidates,candidates+48)
        for truth in [*range(4),None]:
            y=(1.2*x[:,truth] if truth is not None else
               2.+.75*np.sin(5*x[:,0])+.75*np.cos(5*x[:,1]))
            y=y+rng.uniform(-.03,.03,len(y))
            for policy,epsilon in [('epsilon_mixture',float(config['search']['design_epsilon']))]:
                chosen=list(initial);available=list(pool)
                bank=HypothesisBank(config).fit(F[chosen],y[chosen])
                for t in range(min(rounds,len(available))):
                    scores=bank.information_gain(F[available],np.random.default_rng(seed*100+t),
                        n_samples=32,design_weights=bank.design_weights(epsilon))
                    # Explicit deterministic tie rule; no hidden outcome access.
                    index=available[int(np.argmax(scores))]
                    available.remove(index);chosen.append(index)
                    bank.fit(F[chosen],y[chosen])
                mean,_=bank.predict(F[test])
                rmse=np.sqrt(np.mean((mean-y[test,None])**2,axis=0))
                leader=int(np.argmax(bank.weights));adequate=np.flatnonzero(rmse<=.5)
                results.append(dict(seed=seed,truth='none' if truth is None else HYPOTHESIS_NAMES[truth],
                    policy=policy,rounds=len(chosen)-8,leader=HYPOTHESIS_NAMES[leader],
                    scientific_probabilities=bank.weights.tolist(),rmse_log_response=rmse.tolist(),
                    correct_leader=None if truth is None else leader==truth,
                    none_adequate=bool(len(adequate)==0)))
    result=dict(scope='Synthetic descriptor-oracle diagnostic; features are not claimed physically realizable; no DKL or PyBaMM used.',
                seeds=repetitions,rounds=rounds,wall_s=time.perf_counter()-started,cases=results)
    save_json(Path(output_dir)/'synthetic_recovery.json',result)
    return result


def physical_checks(config, output_dir):




    cfg=copy.deepcopy(config);cfg['grammar'].update(lagrange_degree=5,fourier_harmonics=4)
    context=build_physics(cfg);cases=[]
    for family,readout in [('hold',150.),('ramp',300.),('lagrange',450.),('fourier',600.)]:
        s=constant_segment('I',600.,-4.,family,cfg)
        if family=='ramp':s['coeff']=[-3.,-5.]
        elif family=='lagrange':s['coeff']=[-4.,-4.1,-3.9,-4.2,-3.8,-4.]
        elif family=='fourier':s.update(coeff=[-4.,-4.2,.15,-.08,.06,.03,.04,-.02,.02,.01],phase=[.17,.83])
        p=with_readout({'grammar':family,'segments':[s]},cfg,value=readout)
        r,z=evaluate_protocol(p,context,'validation_'+family)
        if not r.get('eligible_damage'):raise AssertionError(f"Physical {family} smoke failed: {r.get('status')}: {r.get('error')}")
        if not np.any(np.isclose(z['t_s'],readout,atol=1e-8,rtol=0)):
            raise AssertionError('Scheduled physical readout was not explicitly sampled')
        cases.append(dict(name=family,status=r['status'],eligible=True,
                          readout_s=readout,gross_mAh=r['gross_observation_mAh'],
                          command_error_A=r.get('max_current_command_error_A')))
    p=normalize_program({'grammar':'hold','segments':[constant_segment('I',360.,-6.,'hold',cfg),
                         constant_segment('V',240.,3.90,'hold',cfg)]},cfg)
    p=with_readout(p,cfg,value=450.)
    r,z=evaluate_protocol(p,context,'validation_mixed')
    if not r.get('eligible_damage'):raise AssertionError(f"Mixed physical smoke failed: {r.get('status')}")
    cases.append(dict(name='mixed_control',status=r['status'],eligible=True,readout_s=450.,gross_mAh=r['gross_observation_mAh']))
    result=dict(status='passed',candidate_calls=len(cases),calibration_calls=context.calibration.get('simulator_calls',2),
                full_orders_tested=True,cases=cases)
    save_json(Path(output_dir)/'physical_validation.json',result)
    return result


def validate_all(config, output_dir, include_physics=True):

    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    result={'algebra':algebra_checks(config),'inference':inference_checks(config)}
    save_json(folder/'mechanism_validation.json',result)
    result['synthetic']=synthetic_recovery(config,folder)
    if include_physics:result['physical']=physical_checks(config,folder)
    return result


# V7 implementation: run-01
"""Fresh or locally resumed active GA + DKL waveform-identification campaigns."""
from __future__ import annotations
import copy
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np




















PROFILE_PRESETS = {
    "LIGHT": dict(hours=.5, seeds=[42], initial=16, rounds=8, heldout=16,
                  population=32, generations=2, information=32, finalist_information=96, dkl_steps=40),
    "MEDIUM": dict(hours=2, seeds=[42, 123, 2026], initial=32, rounds=20, heldout=48,
                   population=64, generations=3, information=64, finalist_information=192, dkl_steps=80),
    "FULL": dict(hours=12, seeds=[42, 123, 2026], initial=32, rounds=120, heldout=48,
                 population=64, generations=3, information=64, finalist_information=192, dkl_steps=80),
    "HEAVY": dict(hours=24, seeds=[42, 123, 2026], initial=32, rounds=240, heldout=48,
                  population=64, generations=3, information=64, finalist_information=192, dkl_steps=80),
}


class PublicationPausedError(RuntimeError):
    """A verified remote checkpoint is required before more experiments."""


def make_config(profile="LIGHT", run_id=None):
    profile = str(profile).upper()
    if profile not in PROFILE_PRESETS:
        raise ValueError("RUN_PROFILE must be LIGHT, MEDIUM, FULL or HEAVY")
    preset = PROFILE_PRESETS[profile]
    full = profile != "LIGHT"
    inference = default_inference_config()
    inference.update(damage_scale_mAh=1., feature_scales=[1., 1., .1, .1])
    return {
        "schema_version": "active-hypotheses-7.0", "notebook_version": "7.0.0",
        "profile": profile, "run_id": run_id, "grammars": list(GRAMMARS),
        "seeds": list(preset["seeds"]),
        "policies": ["epsilon_mixture"],
        "method": "Exact waveform algebra + GA + joint DKL, epsilon-mixture joint hypothesis and structural-parameter design",
        "source_baseline": "active-hypotheses-6.0.0 ordinary-code notebook + joint information acquisition",
        "runtime": {"budget_seconds": int(3600*preset["hours"]),
                    "finalization_reserve_seconds": max(300, int(540*preset["hours"])),
                    "schedule": "round_robin_seeds_and_families"},
        "physics": {"model": "DFN", "parameter_set": "OKane2022", "initial_soc": .2,
            "target_soc": .8, "temperature_K": 298.15, "mesh_points": 20,
            "period_s": 1.0, "rtol": 1e-6, "atol": 1e-8,
            "upper_voltage_cutoff_V": 4.21, "lower_voltage_cutoff_V": 2.5,
            "diagnostic_current_A": 30., "diagnostic_voltage_V": [3.4, 4.2]},
        "experiment": {"probe_duration_s": 600., "current_ref_A": 5., "time_ref_s": 600.,
            "threshold": 1., "observation_rest_s": 0., "enforce_response_limits": True,
            "readout_times_s": [30., 60., 150., 300., 450., 600.], "charge_gate_Ah": 1.5,
            "memory_tau_s": 240., "primary_outcome": "gross_observation_mAh"},
        "validation_design": {"heldout_distribution": "shared_family_regime_stratified",
            "physical_regimes": ["current_steps", "current_voltage", "pulse_rest", "high_current_voltage_tail"],
            "shared_per_seed": True, "freeze_all_campaigns_before_test": True,
            "reserved_design_seed_offset": 907007,
            "scope": "four waveform families crossed with four physical regimes; reserved before learning; common test across all policies/families in a seed"},
        "grammar": {"max_segments": 8, "min_duration_s": 30., "max_duration_s": 600.,
            "max_horizon_s": 600., "current_bounds_A": [-15., 0.], "voltage_bounds_V": [3.4, 4.2],
            "allowed_modes": ["I", "V"], "lagrange_degree": 5,
            "fourier_harmonics": 4,
            "fourier_amplitude_fraction": .12, "parameter_mutation_fraction": .10,
            "operator_regime": "structural", "enable_global_duration": False},
        "search": {"initial_size": preset["initial"],
            "rounds": preset["rounds"],
            "heldout_size": preset["heldout"], "batch_size": 1,
            "population_size": preset["population"], "ga_generations": preset["generations"],
            "dkl_steps": preset["dkl_steps"], "dkl_hidden": 32, "dkl_latent": 4,
            "dkl_lr": .015, "response_draws": 4,
            "info_samples": preset["information"], "focus": "global", "design_epsilon": .2,
            "parameter_information_weight": .25,
            "finalist_count": 3,
            "finalist_info_samples": preset["finalist_information"],
            "dkl_min_train": 4, "immigrant_fraction": .15,
            "encoder_segment_samples": 64 if full else 32,
            "crossover_probability": .35, "tournament_size": 3},
        "inference": inference,
        "functional_parameters": default_parameter_config(profile),
        "adequacy": {"minimum_eligible_heldout": 32 if full else 8,
            "minimum_eligible_per_stratum": 6 if full else 1,
            "minimum_eligible_per_family": 6 if full else 1,
            "minimum_90pct_coverage": .75,
            "maximum_log_rmse": .5, "minimum_model_probability": .95,
            "minimum_transformed_response_range": .01},
        "github": {"mode": "required", "repository": "SergeiVKalinin/PYBAMM_Optimization",
            "branch": "main", "results_path": "4 Hypothesis Based Discovery/results_v7",
            "checkpoint_seconds": 300, "max_blob_mib": 30, "max_commit_retries": 4},
    }


def validate_config(cfg):
    runtime = cfg["runtime"]
    if not 0 < float(runtime["finalization_reserve_seconds"]) < float(runtime["budget_seconds"]):
        raise ValueError("The finalization reserve must lie inside the positive study time budget")
    if not cfg["grammars"] or any(g not in GRAMMARS for g in cfg["grammars"]):
        raise ValueError("Choose one or more of hold, ramp, lagrange, fourier")
    if len(set(cfg["grammars"])) != len(cfg["grammars"]):
        raise ValueError("Duplicate grammar campaigns are not independent experiments")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("SEEDS must be a nonempty list of distinct integers")
    if int(cfg["search"]["batch_size"]) != 1:
        raise ValueError("This notebook evaluates one candidate then updates; use batch_size=1")
    if int(cfg["search"]["initial_size"]) < 6:
        raise ValueError("Use at least six initial programs for DKL warmup")
    if cfg["search"]["focus"] != "global":
        raise ValueError("V7 uses global epsilon-mixture design; focus must be global")
    if cfg.get("policies") != ["epsilon_mixture"]:
        raise ValueError("V7 runs only the epsilon_mixture policy")
    e, g = cfg["experiment"], cfg["grammar"]
    if min(e["probe_duration_s"], e["current_ref_A"], e["time_ref_s"]) <= 0 or e["threshold"] < 0:
        raise ValueError("Positive reference scales/horizon and nonnegative threshold are required")
    if not 0 < cfg["physics"]["initial_soc"] < 1:
        raise ValueError("INITIAL_SOC must lie strictly between 0 and 1")
    times = np.asarray(e["readout_times_s"], float)
    if times.ndim != 1 or not len(times) or np.any(~np.isfinite(times)) or np.any(times <= 0) or np.any(times > e["probe_duration_s"]):
        raise ValueError("Readout times must be finite, positive and within the probe")
    if len(set(times.tolist())) != len(times):
        raise ValueError("Readout times must be distinct")
    if e["memory_tau_s"] <= 0 or e["charge_gate_Ah"] < 0:
        raise ValueError("Memory time must be positive and charge gate nonnegative")
    if e.get("observation_rest_s", 0.) != 0:
        raise ValueError("Use planned in-probe readouts and explicit rest segments")
    g["max_duration_s"] = e["probe_duration_s"]
    g["max_horizon_s"] = e["probe_duration_s"]
    if g["max_segments"] * g["min_duration_s"] > e["probe_duration_s"]:
        raise ValueError("Maximum segments times minimum duration exceeds the probe horizon")
    if not set(g["allowed_modes"]).issubset({"I", "V"}) or not g["allowed_modes"]:
        raise ValueError("Allowed modes must contain I, V, or both")
    if g.get("enable_global_duration", False):
        raise ValueError("The V7 study fixes the horizon; global-duration mutation requires a separate study")
    if not 0 <= float(cfg["search"].get("design_epsilon", .2)) <= 1:
        raise ValueError("design_epsilon must lie in [0, 1]")
    parameter_weight = float(cfg["search"].get("parameter_information_weight", 0.))
    if not np.isfinite(parameter_weight) or parameter_weight < 0:
        raise ValueError("parameter_information_weight must be finite and nonnegative")
    if int(cfg["search"]["rounds"]) < 0 or int(cfg["search"]["heldout_size"]) < 1:
        raise ValueError("Rounds must be nonnegative and heldout_size positive")
    if parameters_enabled(cfg):
        parameter_grid(cfg)
    return cfg


def budget_summary(cfg):
    s = cfg["search"]
    campaigns = len(cfg["grammars"]) * len(cfg["seeds"]) * len(cfg["policies"])
    seeds = len(cfg["seeds"])
    initial, heldout = seeds*int(s["initial_size"]), seeds*int(s["heldout_size"])
    adaptive = campaigns*int(s["rounds"])
    per = int(s["initial_size"]) + int(s["rounds"]) + int(s["heldout_size"])
    return {"campaigns": campaigns, "initial_per_campaign": s["initial_size"],
            "adaptive_per_campaign": s["rounds"], "heldout_per_campaign": s["heldout_size"],
            "shared_initial_physical_calls": initial, "adaptive_physical_attempts": adaptive,
            "shared_heldout_physical_calls": heldout,
            "candidate_calls_upper_bound": initial+adaptive+heldout,
            "planned_candidate_attempts": initial+adaptive+heldout,
            "logical_campaign_observations": campaigns*per, "calibration_calls_per_session": 2,
            "time_budget_hours": cfg["runtime"]["budget_seconds"]/3600.,
            "finalization_reserve_minutes": cfg["runtime"]["finalization_reserve_seconds"]/60.,
            "validation_calls": "Calibration and optional physical validation are recorded separately",
            "note": "Generation targets are upper bounds. The elapsed-time limit can end discovery early; reserved tests follow frozen forecasts. Initial/test programs are physically shared once per seed. Failed attempts consume budget. Recovery retries are counted separately. Seeds are not independent battery cells."}


# V7 implementation: run-02
from __future__ import annotations

def _science_signature(cfg):
    return science_signature(json_safe(cfg))


def _program(family, segments, cfg):
    return normalize_program({"grammar": family,
        "segments": [constant_segment(mode, duration, value, family, cfg) for mode, duration, value in segments]}, cfg)


def _heldout_program(family, cfg, rng, stratum):
    """Independent predeclared physical-regime draws, not outcome-selected cases.

    These narrower strata improve completed-validation coverage. They do not
    certify prediction over every admissible command. Parameters are drawn
    before initial or active observations, shared between policies, and never
    adjusted according to any candidate's prediction error.
    """
    horizon = float(cfg["experiment"]["probe_duration_s"])
    modes = set(cfg["grammar"]["allowed_modes"])
    if modes == {"V"}:
        pattern = [("V", 1., float(rng.uniform(3.75, 3.90)))]
        preferred = .75
    elif stratum == 0 or modes == {"I"}:
        fraction = float(rng.uniform(.35, .65))
        pattern = [("I", fraction, -float(rng.uniform(2., 6.))),
                   ("I", 1.-fraction, -float(rng.uniform(2., 6.)))]
        preferred = float(rng.choice([.5, .75, 1.]))
    elif stratum == 1:
        fraction = float(rng.uniform(.53, .60))
        pattern = [("I", fraction, -float(rng.uniform(5.8, 6.2))),
                   ("V", 1.-fraction, float(rng.uniform(4.03, 4.08)))]
        preferred = .75
    elif stratum == 2:
        lead, gap = float(rng.uniform(.23, .32)), float(rng.uniform(.12, .20))
        pattern = [("I", lead, -float(rng.uniform(6.5, 7.5))), ("I", gap, 0.),
                   ("I", 1.-lead-gap, -float(rng.uniform(6., 7.5)))]
        preferred = 1.
    else:
        fraction = float(rng.uniform(.105, .13))
        pattern = [("I", fraction, -float(rng.uniform(14.2, 14.8))),
                   ("V", 1.-fraction, float(rng.uniform(4.13, 4.16)))]
        preferred = 1.
    p = _program(family, [(mode, fraction*horizon, value) for mode, fraction, value in pattern], cfg)
    if family != "hold":
        # Keep the chosen grammar's nonconstant shapes in validation. Rest
        # segments remain exactly zero; all continuous bounds are still checked.
        for segment in p["segments"]:
            if segment["mode"] == "I" and all(abs(x) < 1e-12 for x in segment["coeff"]):
                continue
            amplitude = .08 if segment["mode"] == "I" else .002
            c = np.asarray(segment["coeff"], float)
            if family == "fourier":
                c[:2] += rng.uniform(-amplitude, amplitude, 2)
                c[2:] += rng.uniform(-amplitude*.1, amplitude*.1, len(c)-2)
            else:
                c += rng.uniform(-amplitude, amplitude, len(c))
            segment["coeff"] = c.tolist()
    choices = np.asarray(cfg["experiment"]["readout_times_s"], float)
    return with_readout(p, cfg, value=float(choices[np.argmin(abs(choices-preferred*horizon))]))


def seed_programs(family, cfg, seed, count, excluded=None, heldout=False):
    """Diverse programs; no matched-functional constraints are imposed."""
    rng = np.random.default_rng(int(seed) + (900001 if heldout else 501))
    horizon = cfg["experiment"]["probe_duration_s"]
    patterns = [
        ([("I", 1., -3.)], 300.), ([("I", 1., -6.)], 600.),
        ([("I", .5, -6.), ("V", .5, 4.10)], 450.),
        ([("I", .1, -15.), ("V", .9, 4.18)], 600.),
        ([("I", .1, -10.), ("I", .9, -2.)], 600.),
        ([("I", .3, -6.), ("I", .2, 0.), ("V", .5, 4.10)], 600.),
        ([("V", 1., 3.85)], 150.), ([("I", .35, 0.), ("V", .65, 3.90)], 450.),
        # Early anchors expose gate and memory timing before adaptive selection.
        # These are two additional distinct waveforms inside the same initial budget.
        ([("I", .1, -5.), ("I", .9, -2.)], 30.),
        ([("I", .05, -12.), ("I", .05, 0.), ("I", .9, -4.)], 60.),
    ] if not heldout else []
    out, seen = [], set(excluded or [])
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > 10000:
            raise RuntimeError("Could not create enough distinct admissible programs in the requested grammar")
        if patterns:
            pattern, preferred_readout = patterns.pop(0)
            if any(mode not in cfg["grammar"]["allowed_modes"] for mode, _, _ in pattern):
                continue
            bounds = {"I": cfg["grammar"]["current_bounds_A"], "V": cfg["grammar"]["voltage_bounds_V"]}
            if any(not bounds[mode][0] <= value <= bounds[mode][1] for mode, _, value in pattern):
                continue
            p = _program(family, [(mode, fraction*horizon, value) for mode, fraction, value in pattern], cfg)
            choices = np.asarray(cfg["experiment"]["readout_times_s"], float)
            # Anchor timing is declared before any response is observed. If the
            # user's grid differs, select its nearest permitted observation.
            readout = float(choices[np.argmin(abs(choices-preferred_readout/600.*horizon))])
            p = with_readout(p, cfg, value=readout)
        elif heldout and cfg.get("validation_design", {}).get("heldout_distribution") == "prespecified_stratified":
            p = _heldout_program(family, cfg, rng, len(out) % 4)
        else:
            p = normalize_program(sample_protocol(family, cfg, rng), cfg)
            p = with_readout(p, cfg, rng)
        if not admissible_program(p, cfg):
            continue
        key = physical_program_key(p)
        prefix = observation_key(p, cfg)
        if key not in seen and prefix not in seen:
            seen.update([key, prefix]); out.append(p)
    return out


def _learning_records(journal, campaign, eligible_only=False):
    result, seen = [], set()
    for r in journal.records:
        if r["campaign"] != campaign or r.get("stage") == "heldout":
            continue
        keys = {r["physical_program_key"], r.get("observation_key", r["physical_program_key"])}
        if keys.intersection(seen):
            continue
        seen.update(keys)
        if not eligible_only or r.get("eligible_damage"):
            result.append(r)
    return result


def _fit_bank(journal, campaign, cfg, max_round=None):
    good = _learning_records(journal, campaign, eligible_only=True)
    if max_round is not None:
        good = [r for r in good if int(r.get("round", 0)) <= int(max_round)]
    if parameters_enabled(cfg):
        count = parameter_grid(cfg)["nodes_per_hypothesis"]
        F = np.asarray([load_parameter_features(r, journal.run_dir, cfg) for r in good], dtype=float).reshape(-1, 4, count)
    else:
        F = np.asarray([r["features"] for r in good], dtype=float).reshape(-1, 4)
    y = np.asarray([r["outcome_y"] for r in good], dtype=float)
    return _new_bank(cfg).fit(F, y)


def _new_bank(cfg):
    return ParametricHypothesisBank(cfg) if parameters_enabled(cfg) else HypothesisBank(cfg)


def _fit_dkl_with_design(training, bank, cfg, fit_seed, run_dir):
    if not parameters_enabled(cfg):
        return fit_response_dkl(training, cfg, fit_seed), bank
    representatives = int(cfg["functional_parameters"]["design_nodes_per_hypothesis"])
    design_bank = bank.design_view(representatives)
    records = training_records_with_parameters(training, run_dir, cfg)
    dkl = fit_response_dkl(records, cfg, fit_seed, parameter_design=design_bank.design_indices)
    return dkl, design_bank


def _snapshot(bank, campaign, round_index, dkl=None):
    value = bank.snapshot()
    value.update(campaign=campaign, round=int(round_index), n_learning=int(bank.n_observations),
                 weights=bank.weights.tolist(), log_evidence=bank.log_evidence.tolist(),
                 entropy_nats=float(categorical_entropy(bank.weights)))
    if hasattr(bank, "parameter_weights"):
        value["_parameter_weights"] = np.asarray(bank.parameter_weights, float)
        value["functional_parameter_grid_id"] = parameter_grid(bank.config)["grid_id"]
    if dkl is not None:
        value["dkl_diagnostics"] = dkl.diagnostics
    return value


def _replay_pending_action(plan, cid, campaign, round_index, bank, cfg, blocked):
    """Reuse a durable prospective decision, never re-optimize it on resume."""
    if (plan.get("candidate_id") != cid or plan.get("campaign") != campaign
            or plan.get("stage") != "active" or int(plan.get("round", -1)) != round_index):
        raise ValueError("Pending plan does not match the resumed campaign and round")
    program = copy.deepcopy(plan["protocol"])
    identities = {"action_key": action_key(program, cfg),
                  "physical_program_key": physical_program_key(program),
                  "observation_key": observation_key(program, cfg)}
    if any(plan.get(key) != value for key, value in identities.items()):
        raise ValueError("Pending plan identity does not match its saved waveform/readout")
    if not admissible_program(program, cfg):
        raise ValueError("Pending plan is outside the unchanged scientific configuration")
    if {identities["physical_program_key"], identities["observation_key"]}.intersection(blocked):
        raise ValueError("Pending plan duplicates an observation or a reserved held-out program")
    old = plan.get("hypothesis_state_before_simulation") or {}
    if (old.get("names") != list(bank.names)
            or old.get("n_observations") != int(bank.n_observations)
            or not np.allclose(old.get("log_evidence", []), bank.log_evidence, rtol=0., atol=1e-9)
            or not np.allclose(old.get("weights", []), bank.weights, rtol=1e-9, atol=1e-14)):
        raise ValueError("Pending plan's presimulation hypothesis state does not match the saved observations")
    selection = copy.deepcopy(plan.get("selection") or {})
    if selection.get("action_key") != identities["action_key"] or not selection.get("selected"):
        raise ValueError("Pending plan has no matching prospective selection record")
    return program, selection


# V7 implementation: run-03
from __future__ import annotations

def policy_config(cfg, policy):
    """Bind the sole design policy without changing inference settings."""
    if policy != "epsilon_mixture":
        raise ValueError("V7 runs only the epsilon_mixture policy")
    result = copy.deepcopy(cfg)
    result["search"]["design_epsilon"] = float(cfg["search"].get("design_epsilon", .2))
    result["active_policy"] = policy
    return result


def _convert_shared_anchor(program, family, cfg):
    if program["grammar"] != "hold":
        raise ValueError("Universal initial anchors must be exactly piecewise constant")
    converted = {"grammar": family,
                 "segments": [constant_segment(s["mode"], s["duration_s"], s["coeff"][0], family, cfg)
                              for s in program["segments"]],
                 "observation_time_s": observation_time(program, cfg)}
    if not admissible_program(converted, cfg) or physical_program_key(converted) != physical_program_key(program):
        raise ValueError("Shared anchor conversion changed its physical waveform")
    if observation_key(converted, cfg) != observation_key(program, cfg):
        raise ValueError("Shared anchor conversion changed its observed prefix")
    return converted


def make_shared_design(cfg, seed):
    """Reserve common initial/test experiments before any outcome is available."""
    initial = seed_programs("hold", cfg, seed, int(cfg["search"]["initial_size"]))
    seen = {key for p in initial for key in (physical_program_key(p), observation_key(p, cfg))}
    families = list(cfg["validation_design"].get("test_grammars", cfg["grammars"]))
    rng = np.random.default_rng(int(seed) + int(cfg["validation_design"].get("reserved_design_seed_offset", 907007)))
    tests = []
    attempts = 0
    while len(tests) < int(cfg["search"]["heldout_size"]):
        attempts += 1
        if attempts > 20000:
            raise RuntimeError("Could not reserve distinct admissible held-out programs")
        index = len(tests)
        family = families[index % len(families)]
        stratum = (index // len(families)) % 4
        program = _heldout_program(family, cfg, rng, stratum)
        if family == "fourier":
            for segment in program["segments"]:
                # Phase is part of the actual command, including in validation.
                lower = float(rng.uniform(0., .25))
                segment["phase"] = [lower, float(rng.uniform(max(.65, lower+.1), 1.))]
        if not admissible_program(program, cfg):
            continue
        keys = {physical_program_key(program), observation_key(program, cfg)}
        if keys.intersection(seen):
            continue
        seen.update(keys)
        tests.append({"protocol": program, "heldout_waveform_family": family,
                      "heldout_stratum": stratum,
                      "heldout_regime": cfg["validation_design"]["physical_regimes"][stratum],
                      "replicate_index": index // (4*len(families))})
    return {"schema_version": "active-hypotheses-design-3", "seed": int(seed),
            "initial": initial, "heldout": tests,
            "initial_physical_role": "Shared exact hold-shaped initial observations once per seed",
            "heldout_reserved_before_learning": True,
            "freeze_all_campaigns_before_test": True,
            "science_signature": _science_signature(cfg)}


def _get_designs(cfg, run_dir):
    designs = {}
    for seed in cfg["seeds"]:
        path = Path(run_dir) / "seed_designs" / f"seed{int(seed)}.json"
        if path.exists():
            design = json.loads(path.read_text())
            if (design.get("science_signature") != _science_signature(cfg)
                    or len(design["initial"]) != int(cfg["search"]["initial_size"])
                    or len(design["heldout"]) != int(cfg["search"]["heldout_size"])):
                raise ValueError("Reserved design differs from the unchanged scientific configuration")
        else:
            design = make_shared_design(cfg, seed)
            save_json(path, design)
        designs[int(seed)] = design
    return designs


def _prepare_journal(cfg, run_dir, source_dir=None, resume=False, notebook_code=None):
    cfg = validate_config(copy.deepcopy(cfg))
    run_dir = Path(run_dir)
    cfg["run_id"] = run_dir.name
    if notebook_code is not None:
        if not isinstance(notebook_code, str) or not notebook_code.strip():
            raise ValueError("The executed notebook code is required for a reproducible checkpoint")
        source_texts = {"ah_notebook.py": notebook_code}
    else:
        source_dir = Path(source_dir) if source_dir is not None else Path(__file__).resolve().parent
        source_texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(source_dir.glob("ah_*.py"))}
    if not source_texts:
        raise ValueError("No executed source is available for this run")
    exists = (run_dir / "manifest.json").exists()
    if not resume and (run_dir / "evaluations.jsonl").exists():
        raise ValueError("This run already has observations; resume explicitly or choose a new run ID")
    if resume and not exists:
        raise ValueError("Resume directory has no durable run manifest")
    prior_status = None
    if exists:
        verify_integrity(run_dir, allow_local_progress=True)
        verify_resume_compatibility(run_dir, cfg, source_dir, environment_info(), notebook_code=notebook_code)
        prior_status = json.loads((run_dir / "manifest.json").read_text()).get("status")
        verify_journal_traces(run_dir, read_jsonl(run_dir / "evaluations.jsonl"))
        verify_parameter_sidecars(run_dir, read_jsonl(run_dir / "evaluations.jsonl"), read_jsonl(run_dir / "posterior_history.jsonl"), cfg)
    journal = RunJournal(run_dir, cfg, resume=exists)
    source_hashes = {name: hashlib.sha256(text.encode("utf-8")).hexdigest()
                     for name, text in source_texts.items()}
    for name, text in source_texts.items():
        (run_dir / "source_code" / name).write_text(text, encoding="utf-8")
    save_json(run_dir / "source_hashes.json", source_hashes)
    save_json(run_dir / "budget.json", budget_summary(cfg))
    if parameters_enabled(cfg):
        save_json(run_dir / "functional_parameter_grid.json", parameter_grid_manifest(cfg))
    journal.checkpoint("prepared" if prior_status != "completed" else "completed",
                       schema_version="active-hypotheses-7.0", science_signature=_science_signature(cfg))
    designs = _get_designs(cfg, run_dir)
    write_integrity_manifest(run_dir)
    return cfg, journal, designs, prior_status


def prepare_run(cfg, run_dir, source_dir=None, resume=False, notebook_code=None):
    """Source/environment checks and verified Git write BEFORE physical validation."""
    cfg, journal, designs, prior_status = _prepare_journal(cfg, run_dir, source_dir, resume, notebook_code=notebook_code)
    receipt = preflight_publish(journal.run_dir, cfg)
    save_json(journal.run_dir / "publication_receipt.json", receipt)
    save_json(journal.run_dir / "preflight_receipt.json", receipt)
    print("GitHub preflight:", receipt.get("status"), flush=True)
    return {"run_dir": str(journal.run_dir), "manifest": journal.manifest,
            "budget": budget_summary(cfg), "publication": receipt,
            "previous_status": prior_status}


def _training_signature(records):
    values = [{k: row.get(k) for k in ("candidate_id", "physical_observation_id", "action_key", "status",
               "eligible_damage", "features", "outcome_y", "parameter_feature_sha256", "functional_parameter_grid_id")} for row in records]
    return hashlib.sha256(json.dumps(json_safe(values), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _strip_to_physics(prior):
    keys = prior.get("_physical_fields")
    if not keys:
        raise ValueError("Shared observation has no physical provenance fields")
    record = {key: copy.deepcopy(prior[key]) for key in keys if key in prior}
    for key in ("trace_path", "trace_sha256", "parameter_feature_path", "parameter_feature_sha256", "functional_parameter_grid_id", "parameter_feature_shape", "parameter_feature_source"):
        if key in prior:
            record[key] = prior[key]
    record["_physical_fields"] = list(keys)
    return record


def _add_prediction(record, bank, cfg, stage, run_dir=None):
    if not record.get("eligible_damage"):
        record.update(outcome_y=None, used_for_learning=False)
        return
    record["outcome_y"] = float(transform_damage([record["gross_observation_mAh"]], cfg)[0])
    if bank is None:
        return
    F = (load_parameter_features(record, run_dir, cfg)[None, :, :] if parameters_enabled(cfg)
         else np.asarray(record["features"], float).reshape(1, 4))
    mean, sd = bank.predict(F)
    logs = bank.log_predictive(F, [record["outcome_y"]])[0]
    record["hypothesis_predictions_before"] = {
        "conditioning": "Measured electrical features; full parameter posterior fixed before this damage outcome",
        "mean": mean[0].tolist(), "std": sd[0].tolist(), "weights": bank.weights.tolist()}
    record["pre_update_log_predictive"] = logs.tolist()
    if stage == "heldout":
        record["holdout_log_predictive"] = logs.tolist()
    else:
        old = np.asarray(bank.log_weights, float)
        new = stable_log_normalize(old + logs)
        raw = float(np.sum(np.exp(new)*(new-old)))
        record["raw_realized_information_nats"] = raw
        record["realized_information_nats"] = max(0., raw)
        record["realized_target_information_nats"] = max(0., raw)


def execute_study(cfg, run_dir, source_dir=None, resume=False, notebook_code=None):
    """Run epsilon-mixture campaigns; freeze models before any reserved outcome.

    Shared initial/test observations are reused exactly once per campaign view.
    Adaptive physical attempts are independent calls, including failed attempts.
    A durable pending selection is always replayed after interruption. Campaigns
    advance round-robin; the single elapsed-time guard reserves finalization.
    """
    cfg, journal, designs, prior_status = _prepare_journal(cfg, run_dir, source_dir, resume, notebook_code=notebook_code)
    run_dir = journal.run_dir
    started = time.perf_counter()
    previous_wall = float(journal.manifest.get("wall_seconds", 0.))
    calibration_calls = int(journal.manifest.get("calibration_calls", 0))
    # prepare_run is also useful as a notebook pre-validation cell. Execution's
    # preflight re-verifies that the current coherent checkpoint can be written.
    preflight = preflight_publish(run_dir, cfg)
    save_json(run_dir / "publication_receipt.json", preflight)
    print("GitHub preflight:", preflight.get("status"), flush=True)
    plans_path = run_dir / "planned_experiments.jsonl"
    planned = {r["candidate_id"]: r for r in read_jsonl(plans_path)}
    attempt_path = run_dir / "physical_attempts.jsonl"
    attempt_events = read_jsonl(attempt_path)
    physical_attempts = sum(r.get("event") == "started" for r in attempt_events)
    last_publication_attempt_at = physical_attempts
    last_verified_publication_at = physical_attempts if preflight.get("status") == "published" else None
    last_publication_clock = time.perf_counter()
    runtime = cfg["runtime"]
    exploration_deadline = float(runtime["budget_seconds"])-float(runtime["finalization_reserve_seconds"])
    completion_reason = journal.manifest.get("completion_reason", "generation_target")

    def elapsed():
        return previous_wall + time.perf_counter()-started

    def completed_rounds(campaign):
        return max((int(row["round"]) for row in journal.records
                    if row["campaign"] == campaign and row["stage"] == "active"), default=0)
    shared = {}
    campaign_keys = {}
    for record in journal.records:
        campaign_keys.setdefault(record["campaign"], set()).update(
            [record["physical_program_key"], record["observation_key"]])
        if record.get("shared_role"):
            shared.setdefault(record["physical_observation_id"], record)

    def checkpoint_local(status="running", **fields):
        completed_physical = sum(bool(r.get("actual_simulation")) for r in journal.records)
        fields.setdefault("wall_seconds", elapsed())
        journal.checkpoint(status, physical_attempts_total=physical_attempts,
                           physical_outcomes_durable=completed_physical,
                           attempts_without_durable_outcome=max(0, physical_attempts-completed_physical),
                           **fields)

    def publish_checkpoint(stage, force=False):
        nonlocal last_publication_attempt_at, last_verified_publication_at, last_publication_clock
        interval = float(cfg["github"]["checkpoint_seconds"])
        if not force and time.perf_counter()-last_publication_clock < interval:
            return None
        checkpoint_local(journal.manifest.get("status", "running"))
        write_progress(journal, cfg)
        last_publication_attempt_at = physical_attempts
        if cfg["github"]["mode"] == "off":
            write_integrity_manifest(run_dir)
            receipt = {"status": "disabled", "stage": stage}
        else:
            transport = copy.deepcopy(cfg)
            transport["github"].update(mode="auto", required=False)
            receipt = publish_results(run_dir, transport, stage=stage)
        receipt.update(physical_attempts_at_snapshot=physical_attempts,
                       logical_observations_at_snapshot=len(journal.records))
        save_json(run_dir / "publication_receipt.json", receipt)
        last_publication_clock = time.perf_counter()
        if receipt.get("status") == "published":
            last_verified_publication_at = physical_attempts
            save_json(run_dir / "latest_verified_publication.json", receipt)
        journal.manifest.update(last_publication_attempt_physical_count=last_publication_attempt_at,
                                last_verified_publication_physical_count=last_verified_publication_at)
        if cfg["github"]["mode"] != "off" and receipt.get("status") != "published":
            raise PublicationPausedError(
                "GitHub checkpoint could not be verified after retries. Local results are saved; "
                "resume this run after publication is available. " + str(receipt.get("error", receipt.get("reason", ""))))
        return receipt

    def observe(program, cid, campaign, family, policy, seed, stage, round_index,
                bank=None, selection=None, response_forecast=None, physical_id=None,
                shared_role=None, heldout_metadata=None):
        pcfg = policy_config(cfg, policy)
        if cid in journal.by_id:
            saved = journal.by_id[cid]
            if saved.get("action_key") != action_key(program, pcfg):
                raise ValueError("Existing observation differs from its declared prospective action")
            return saved
        key = physical_program_key(program)
        prefix = observation_key(program, pcfg)
        identities = {key, prefix}
        if identities.intersection(campaign_keys.setdefault(campaign, set())):
            raise ValueError("A deterministic physical program or observed prefix cannot add duplicate evidence")
        physical_id = physical_id or cid
        if cid in planned:
            if planned[cid].get("action_key") != action_key(program, pcfg):
                raise ValueError("Pending action differs from its durable prospective plan")
        else:
            plan = {"candidate_id": cid, "physical_observation_id": physical_id,
                    "campaign": campaign, "campaign_grammar": family, "seed": int(seed),
                    "policy": policy, "stage": stage, "round": int(round_index),
                    "protocol": program, "physical_program_key": key, "observation_key": prefix,
                    "action_key": action_key(program, pcfg), "observation_time_s": observation_time(program, pcfg),
                    "hypothesis_state_before_simulation": bank.snapshot() if bank is not None else None,
                    "selection": selection, "response_forecast": response_forecast,
                    "role": "durably written before physical evaluation or shared-result access"}
            append_json(plans_path, plan)
            planned[cid] = json_safe(plan)
        trace = {}
        if shared_role and physical_id in shared:
            prior = shared[physical_id]
            if prior["physical_program_key"] != key or prior["observation_key"] != prefix:
                raise ValueError("Shared physical cache identity differs from its exact program/readout")
            record = _strip_to_physics(prior)
            record.update(cache_hit=True, cached_from=prior["candidate_id"], actual_simulation=False, wall_s=0.)
        else:
            nonlocal physical_attempts
            physical_attempts += 1
            append_json(attempt_path, {"event": "started", "attempt_index": physical_attempts,
                "candidate_id": cid, "physical_observation_id": physical_id, "campaign": campaign,
                "stage": stage, "round": int(round_index), "action_key": action_key(program, pcfg)})
            record, trace = evaluate_protocol(program, context, physical_id)
            record["_physical_fields"] = sorted(record)
            record.update(cache_hit=False, actual_simulation=True)
            append_json(attempt_path, {"event": "returned", "attempt_index": physical_attempts,
                "candidate_id": cid, "physical_observation_id": physical_id, "status": record.get("status")})
        record.update(candidate_id=cid, physical_observation_id=physical_id,
                      shared_role=shared_role, campaign=campaign, campaign_grammar=family,
                      seed=int(seed), policy=policy, stage=stage, round=int(round_index),
                      grammar=program["grammar"], source_waveform_grammar=program["grammar"],
                      protocol=copy.deepcopy(program), physical_program_key=key, observation_key=prefix,
                      action_key=action_key(program, pcfg), observation_time_s=observation_time(program, pcfg),
                      design_epsilon=float(pcfg["search"]["design_epsilon"]),
                      used_for_learning=bool(record.get("eligible_damage") and stage != "heldout"))
        if selection:
            # All acquisition components are retained without overwriting the
            # physical result or the current campaign identity.
            record["selection"] = copy.deepcopy(selection)
            for field, value in selection.items():
                if field not in record or field == "design_epsilon":
                    record[field] = copy.deepcopy(value)
            for legacy, before in (("scientific_weights", "scientific_weights_before"),
                                   ("design_weights", "design_weights_before")):
                if before in selection:
                    record[legacy] = copy.deepcopy(selection[before])
        else:
            record["selection_reason"] = "shared_reserved_test" if stage == "heldout" else "shared_initial_program"
        if response_forecast is not None:
            record["response_prediction_before"] = copy.deepcopy(response_forecast["features"])
            if "parameter_features" in response_forecast:
                record["parameter_response_prediction_before"] = copy.deepcopy(response_forecast["parameter_features"])
            record["predicted_validity"] = float(response_forecast["validity"])
            record["forecast_frozen_before_shared_test"] = True
        if heldout_metadata:
            record.update({k: v for k, v in heldout_metadata.items() if k != "protocol"})
            record["heldout_in_training_family"] = program["grammar"] == family
        persist_parameter_features(record, trace, run_dir, pcfg)
        _add_prediction(record, bank, pcfg, stage, run_dir)
        journal.save_observation(record, trace)
        saved = journal.by_id[cid]
        campaign_keys[campaign].update(identities)
        if shared_role:
            shared.setdefault(physical_id, saved)
        checkpoint_local()
        if record.get("actual_simulation") or stage == "active":
            print(f"{cid}: {record.get('status')} | eligible={record.get('eligible_damage')} | readout={record.get('observation_time_s')}s | gross_mAh={record.get('gross_observation_mAh')} | physical_calls={physical_attempts}", flush=True)
        if stage != "active":
            publish_checkpoint("checkpoint")
        return saved

    def freeze_forecasts(campaign, family, policy, seed, tests):
        pcfg = policy_config(cfg, policy)
        training = _learning_records(journal, campaign)
        signature = _training_signature(training)
        path = run_dir / "frozen_forecasts" / (campaign + ".json")
        bank = _fit_bank(journal, campaign, pcfg)
        if path.exists():
            frozen = json.loads(path.read_text())
            if frozen.get("training_signature") != signature:
                raise ValueError("Frozen test forecasts differ from the campaign's final training set")
            return bank, frozen
        if any(r.get("seed") == int(seed) and r.get("stage") == "heldout" for r in journal.records):
            raise ValueError("Refusing to generate a final forecast after any shared test outcome was exposed")
        fit_seed = int(seed)+1009*(int(cfg["search"]["rounds"])+1)+100003*GRAMMARS.index(family)
        dkl, design_bank = _fit_dkl_with_design(training, bank, pcfg, fit_seed, run_dir)
        save_json(run_dir / "posteriors" / (campaign + "_dkl_final.json"), dkl.diagnostics)
        programs = [entry["protocol"] for entry in tests]
        draws = dkl.sample_features(programs, 256, np.random.default_rng(int(seed)+710003))
        parameter_draws = (dkl.sample_parameter_features(programs, 256, np.random.default_rng(int(seed)+710003))
                           if parameters_enabled(pcfg) else None)
        valid = dkl.valid_probability(programs)
        forecasts = []
        for index, values in enumerate(draws):
            forecasts.append({"features": {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                "q05": np.quantile(values, .05, axis=0).tolist(), "q95": np.quantile(values, .95, axis=0).tolist(),
                "conditioning": "Final campaign response model frozen before every shared held-out outcome; conditional on valid completion",
                "samples": 256}, "validity": float(valid[index])})
            if parameter_draws is not None:
                values_p = parameter_draws[index]
                forecasts[-1]["parameter_features"] = {
                    "design_indices": dkl.parameter_design_indices.tolist(),
                    "parameter_grid_id": dkl.parameter_grid_id,
                    "mean": values_p.mean(0).tolist(), "std": values_p.std(0).tolist(),
                    "q05": np.quantile(values_p, .05, axis=0).tolist(),
                    "q95": np.quantile(values_p, .95, axis=0).tolist(),
                    "samples": 256,
                    "exact_gate_mask": bool(all(segment["mode"] == "I" for segment in programs[index]["segments"])),
                    "conditioning": "Posterior parameter nodes and DKL frozen before every shared reserved outcome"}
        frozen = {"campaign": campaign, "campaign_grammar": family, "policy": policy, "seed": int(seed),
                  "adaptive_generations_completed": completed_rounds(campaign),
                  "created_utc": datetime.now(timezone.utc).isoformat(), "training_signature": signature,
                  "training_candidate_ids": [r["candidate_id"] for r in training],
                  "hypothesis_state": bank.snapshot(), "response_diagnostics": dkl.diagnostics,
                  "test_action_keys": [action_key(p, pcfg) for p in programs], "forecasts": forecasts,
                  "heldout_outcomes_seen": 0}
        save_json(path, frozen)
        return bank, frozen

    try:
        if prior_status == "completed" and (run_dir / "summary.json").exists():
            summary = json.loads((run_dir / "summary.json").read_text())
            checkpoint_local("completed")
        else:
            context = build_physics(cfg)
            calibration_calls += int(context.calibration.get("simulator_calls", 2))
            checkpoint_local("running", calibration_calls=calibration_calls)
            save_json(run_dir / "calibration.json", context.calibration)
            save_json(run_dir / "mechanisms.json", context.mechanisms)
            print("Physics: fixed scheduled probes, exact algebra; epsilon-mixture only. "
                  "All forecasts are frozen before reserved test outcomes.", flush=True)
            campaigns = [(int(seed), family, f"{family}_seed{int(seed)}_epsilon_mixture")
                         for seed in cfg["seeds"] for family in cfg["grammars"]]
            reserved = {int(seed): {key for entry in designs[int(seed)]["heldout"] for key in
                        (physical_program_key(entry["protocol"]), observation_key(entry["protocol"], cfg))}
                        for seed in cfg["seeds"]}
            pcfg = policy_config(cfg, "epsilon_mixture")

            # Initial programs are executed once per seed and reused by exact identity.
            # Every campaign has a fitted initial posterior before adaptive discovery.
            for seed, family, campaign in campaigns:
                journal.save_posterior(_snapshot(_new_bank(pcfg), campaign, -1))
                for index, anchor in enumerate(designs[seed]["initial"]):
                    program = _convert_shared_anchor(anchor, family, pcfg)
                    observe(program, f"{campaign}_initial{index:03d}", campaign, family,
                            "epsilon_mixture", seed, "initial", 0,
                            physical_id=f"shared_seed{seed}_initial{index:03d}", shared_role="initial")
                bank = _fit_bank(journal, campaign, pcfg, max_round=0)
                journal.save_posterior(_snapshot(bank, campaign, 0))
            checkpoint_local("running", phase="discovery")
            publish_checkpoint("initialized", force=True)

            # A durable phase boundary prevents resumed runs learning after tests.
            boundary = run_dir / "adaptive_complete.json"
            if boundary.exists():
                completion_reason = json.loads(boundary.read_text())["completion_reason"]
            else:
                stop = False
                for round_index in range(1, int(cfg["search"]["rounds"])+1):
                    for seed, family, campaign in campaigns:
                        cid = f"{campaign}_round{round_index:03d}"
                        dkl_path = run_dir / "posteriors" / f"{campaign}_dkl_round{round_index:03d}.json"
                        if cid in journal.by_id:
                            if not any(h["campaign"] == campaign and int(h["round"]) == round_index
                                       for h in journal.history):
                                historical = _fit_bank(journal, campaign, pcfg, max_round=round_index)
                                snap = _snapshot(historical, campaign, round_index)
                                snap["reconstructed_from_saved_observations"] = True
                                if dkl_path.exists():
                                    snap["dkl_diagnostics"] = json.loads(dkl_path.read_text())
                                journal.save_posterior(snap)
                            continue
                        # A previously declared action is replayed even at the time limit.
                        if cid not in planned and elapsed() >= exploration_deadline:
                            completion_reason, stop = "time_budget", True
                            break
                        round_started = time.perf_counter()
                        training = _learning_records(journal, campaign)
                        bank = _fit_bank(journal, campaign, pcfg)
                        blocked = campaign_keys[campaign] | reserved[seed]
                        dkl = None
                        fitted = searched = round_started
                        if cid in planned:
                            program, selection = _replay_pending_action(
                                planned[cid], cid, campaign, round_index, bank, pcfg, blocked)
                        else:
                            fit_seed = seed+1009*round_index+100003*GRAMMARS.index(family)
                            dkl, design_bank = _fit_dkl_with_design(training, bank, pcfg, fit_seed, run_dir)
                            fitted = time.perf_counter()
                            save_json(dkl_path, dkl.diagnostics)
                            chosen, rows = propose_informative(
                                [r["protocol"] for r in training], blocked, dkl, design_bank,
                                family, pcfg, seed, round_index,
                                on_generation=lambda progress: publish_checkpoint("checkpoint"))
                            searched = time.perf_counter()
                            if len(chosen) != 1:
                                raise RuntimeError("Sequential discovery requires exactly one chosen experiment")
                            for proposal_index, row in enumerate(rows):
                                row["proposal_local_id"] = row["candidate_id"]
                                row.update(candidate_id=f"{campaign}_r{round_index:03d}_p{proposal_index:05d}",
                                           campaign=campaign, campaign_grammar=family, round=round_index,
                                           policy="epsilon_mixture", seed=seed)
                            previous = {(r.get("campaign"), r.get("round"), r.get("action_key"))
                                        for r in journal.proposals}
                            journal.save_proposals([r for r in rows
                                if (campaign, round_index, r.get("action_key")) not in previous])
                            selection = next(row for row in rows if row.get("selected"))
                            program = chosen[0]
                        print(f"{campaign} round {round_index}/{cfg['search']['rounds']}: "
                              f"acquisition={selection.get('acquisition',0):.6e} | "
                              f"hypothesis={selection.get('expected_design_information_nats',0):.4e}, "
                              f"parameter={selection.get('expected_parameter_information_nats',0):.4e} nats | "
                              f"elapsed={elapsed()/60:.1f} min", flush=True)
                        observe(program, cid, campaign, family, "epsilon_mixture", seed,
                                "active", round_index, bank, selection)
                        observed = time.perf_counter()
                        bank = _fit_bank(journal, campaign, pcfg)
                        snap = _snapshot(bank, campaign, round_index, dkl)
                        if dkl is None:
                            snap["replayed_saved_prospective_plan"] = True
                            if dkl_path.exists():
                                snap["dkl_diagnostics"] = json.loads(dkl_path.read_text())
                        journal.save_posterior(snap)
                        append_json(run_dir / "timing.jsonl", {
                            "campaign": campaign, "round": round_index, "grammar": family,
                            "fit_and_preprocess_s": fitted-round_started,
                            "candidate_search_s": searched-fitted,
                            "observation_and_journal_s": observed-searched,
                            "posterior_update_s": time.perf_counter()-observed,
                            "round_wall_s": time.perf_counter()-round_started,
                            "elapsed_study_s": elapsed(), "replayed_plan": dkl is None})
                        checkpoint_local("running", current_campaign=campaign, current_round=round_index)
                        publish_checkpoint("checkpoint")
                    if stop:
                        break
                save_json(boundary, {"completion_reason": completion_reason,
                    "elapsed_seconds": elapsed(),
                    "campaign_rounds": {c: completed_rounds(c) for _, _, c in campaigns},
                    "created_utc": datetime.now(timezone.utc).isoformat()})

            checkpoint_local("running", phase="validation", completion_reason=completion_reason,
                             campaign_rounds={c: completed_rounds(c) for _, _, c in campaigns})
            frozen_banks, frozen_values = {}, {}
            for seed, family, campaign in campaigns:
                frozen_banks[campaign], frozen_values[campaign] = freeze_forecasts(
                    campaign, family, "epsilon_mixture", seed, designs[seed]["heldout"])
            # All family/seed models precede every reserved test outcome.
            for seed in map(int, cfg["seeds"]):
                names = [c for s, _, c in campaigns if s == seed]
                hashes = {c: hashlib.sha256((run_dir / "frozen_forecasts" / (c+".json")).read_bytes()).hexdigest()
                          for c in names}
                barrier_path = run_dir / "frozen_forecasts" / f"seed{seed}_complete.json"
                if barrier_path.exists():
                    if json.loads(barrier_path.read_text()).get("forecast_sha256") != hashes:
                        raise ValueError("Frozen-forecast barrier checksum differs")
                else:
                    if any(r.get("seed") == seed and r.get("stage") == "heldout" for r in journal.records):
                        raise ValueError("Shared held-out outcomes exist without the prior freeze barrier")
                    save_json(barrier_path, {"seed": seed, "campaigns": names, "forecast_sha256": hashes,
                        "heldout_outcomes_seen": 0, "created_utc": datetime.now(timezone.utc).isoformat()})
            publish_checkpoint("models_frozen_before_test", force=True)
            for seed in map(int, cfg["seeds"]):
                for index, test in enumerate(designs[seed]["heldout"]):
                    for s, family, campaign in campaigns:
                        if s != seed:
                            continue
                        observe(test["protocol"], f"{campaign}_heldout{index:03d}", campaign,
                                family, "epsilon_mixture", seed, "heldout", completed_rounds(campaign)+1,
                                bank=frozen_banks[campaign],
                                response_forecast=frozen_values[campaign]["forecasts"][index],
                                physical_id=f"shared_seed{seed}_heldout{index:03d}", shared_role="heldout",
                                heldout_metadata=test)
                checkpoint_local("running", last_completed_seed=seed)
                publish_checkpoint("seed_completed", force=True)
            summary = report_run(journal, cfg)
            summary.update(completion_reason=completion_reason,
                           campaign_rounds={c: completed_rounds(c) for _, _, c in campaigns})
            save_json(run_dir / "summary.json", summary)
            checkpoint_local("completed", phase="completed", calibration_calls=calibration_calls,
                completion_reason=completion_reason,
                campaign_rounds={c: completed_rounds(c) for _, _, c in campaigns},
                scientific_conclusion="Relative support is evaluated with independent reserved tests and parameter-grid diagnostics")
        publication = publish_checkpoint("completed", force=True)
    except BaseException as exc:
        status = ("interrupted" if isinstance(exc, KeyboardInterrupt) else
                  "publication_paused" if isinstance(exc, PublicationPausedError) else "failed")
        save_json(run_dir / "failure.json", {"type": type(exc).__name__, "message": str(exc), "status": status})
        checkpoint_local(status, calibration_calls=calibration_calls)
        if not isinstance(exc, PublicationPausedError):
            try:
                publish_checkpoint(status, force=True)
            except Exception:
                pass
        write_integrity_manifest(run_dir)
        make_results_zip(run_dir)
        raise
    archive_path = make_results_zip(run_dir)
    print("Completed:", completion_reason, "| physical attempts:", physical_attempts,
          "| study time:", round(elapsed()/60., 1), "minutes", flush=True)
    return {"run_dir": str(run_dir), "summary": summary, "records": journal.records,
            "history": journal.history, "manifest": journal.manifest,
            "publication": publication, "archive": str(archive_path)}


# V7 implementation: notebook-provenance
IMPLEMENTATION_CELL_ORDER = ['grammar-01', 'grammar-02', 'grammar-03', 'grammar-04', 'grammar-05', 'actions-01', 'features-01', 'features-02', 'hypotheses-01', 'hypotheses-02', 'parameters-01', 'parameters-02', 'parametric-01', 'parametric-02', 'parameter_io-01', 'physics-01', 'physics-02', 'physics-03', 'search-01', 'search-02', 'search-03', 'search-04', 'reporting-01', 'reporting-02', 'reporting-03', 'reporting-04', 'reporting-05', 'reporting-06', 'v3_reports-01', 'github-01', 'github-02', 'github-03', 'restore-01', 'restore-02', 'validation-01', 'run-01', 'run-02', 'run-03', 'notebook-provenance']


def capture_notebook_code():
    """Save the latest executed version of every visible implementation cell."""
    shell = get_ipython()
    history = getattr(getattr(shell, "history_manager", None), "input_hist_raw", None)
    if history is None:
        history = shell.user_ns.get("In", [])
    latest = {}
    prefix = "# V7 implementation: "
    for cell in history:
        first_line = str(cell).splitlines()[0] if str(cell).splitlines() else ""
        if first_line.startswith(prefix):
            marker = first_line[len(prefix):].strip()
            if marker in IMPLEMENTATION_CELL_ORDER:
                latest[marker] = str(cell).strip() + "\n"
    missing = [marker for marker in IMPLEMENTATION_CELL_ORDER if marker not in latest]
    if missing:
        raise RuntimeError("Run all implementation cells before preparing the study. Missing: " + ", ".join(missing))
    return "\n\n".join(latest[marker] for marker in IMPLEMENTATION_CELL_ORDER)
