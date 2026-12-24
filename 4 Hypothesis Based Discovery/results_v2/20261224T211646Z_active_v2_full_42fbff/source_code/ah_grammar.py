"""Fixed typed charging grammars. Negative current charges the PyBaMM cell.

Fourier segments use an affine endpoint term and a truncated Fourier series.
No waveform evaluation is clipped. All segments use independent endpoints.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import numpy as np

GRAMMARS = ("hold", "ramp", "lagrange", "fourier")
GRAMMAR_DEFAULTS = dict(max_segments=6, min_duration_s=60.0,
    max_duration_s=10800.0, max_horizon_s=10800.0,
    current_bounds_A=[-15.0,0.0], voltage_bounds_V=[3.4,4.2],
    lagrange_degree=3, fourier_harmonics=2, fourier_amplitude_fraction=.20,
    parameter_mutation_fraction=.10, operator_regime="structural")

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
    horizon=float(g["max_horizon_s"]); n=len(p["segments"])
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
    if not 1<=len(segments)<=int(g["max_segments"]): raise ValueError("Invalid segment count")
    for s in segments:
        if s.get("mode") not in ("I","V"): raise ValueError("Invalid control mode")
        if len(s.get("coeff",[]))!=coefficient_count(family,config): raise ValueError("Wrong coefficient count")
        if not np.all(np.isfinite(s["coeff"])): raise ValueError("Nonfinite coefficients")
        d=s.get("duration_s",np.nan)
        if not np.isfinite(d) or not g["min_duration_s"]-1e-8<=d<=g["max_duration_s"]+1e-8:
            raise ValueError("Duration outside grammar domain")
    if sum(s["duration_s"] for s in segments)>g["max_horizon_s"]+1e-6:
        raise ValueError("Protocol exceeds configured horizon")
    return True

def protocol_key(protocol):
    """Command identity at a declared 10-decimal serialization precision."""
    canonical=dict(grammar=protocol["grammar"],segments=[dict(mode=s["mode"],
        duration_s=round(float(s["duration_s"]),10),coeff=[round(float(v),10) for v in s["coeff"]])
        for s in protocol["segments"]])
    return hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def random_segment(grammar,config,rng,mode=None):
    g=grammar_config(config)
    allowed=list(g.get("allowed_modes",["I","V"]))
    if not allowed or any(x not in ("I","V") for x in allowed):
        raise ValueError("allowed_modes must contain I and/or V")
    mode=mode or (str(rng.choice(allowed)) if len(allowed)==1 else ("I" if rng.random()<.65 else "V"))
    lo,hi=mode_bounds(mode,config); n=coefficient_count(grammar,config)
    if grammar=="fourier":
        amp=g["fourier_amplitude_fraction"]*(hi-lo)
        coeff=[*rng.uniform(lo,hi,2).tolist(),*rng.uniform(-amp,amp,n-2).tolist()]
    else: coeff=rng.uniform(lo,hi,n).tolist()
    duration=float(rng.uniform(g["min_duration_s"],min(g["max_duration_s"],g["max_horizon_s"]/2)))
    return dict(mode=mode,duration_s=duration,coeff=coeff)

def sample_protocol(grammar,config,rng):
    g=grammar_config(config); n=int(rng.integers(1,int(g["max_segments"])+1))
    p=dict(grammar=grammar,segments=[random_segment(grammar,config,rng) for _ in range(n)])
    p,_=repair_durations(p,config); validate_protocol(p,config)
    return p

def make_initial_protocols(grammar,config,rng):
    """Common hold-shaped anchors are exactly representable in every grammar."""
    g=grammar_config(config); count=int(config.get("search",{}).get("initial_size",12))
    horizon=min(g["max_horizon_s"],g["max_duration_s"])
    ilow,ihigh=mode_bounds("I",config); vlow,vhigh=mode_bounds("V",config)
    anchors=[]
    for current in [-2.,-3.,-5.,-7.5]:
        anchors.append(dict(grammar=grammar,segments=[constant_segment("I",horizon,float(np.clip(current,ilow,ihigh)),grammar,config)]))
    for voltage in [3.9,4.05,4.1]:
        anchors.append(dict(grammar=grammar,segments=[constant_segment("V",horizon,float(np.clip(voltage,vlow,vhigh)),grammar,config)]))
    for current,switch,voltage in [(-3.,1800.,4.1),(-5.,900.,4.1),(-7.5,600.,4.05)]:
        a=constant_segment("I",switch,float(np.clip(current,ilow,ihigh)),grammar,config)
        b=constant_segment("V",max(g["min_duration_s"],horizon-switch),float(np.clip(voltage,vlow,vhigh)),grammar,config)
        anchors.append(dict(grammar=grammar,segments=[a,b]))
    for mode,value,first in [("I",-3.,2000.),("V",4.1,1200.)]:
        segs=[constant_segment("I",first,float(np.clip(-3.,ilow,ihigh)),grammar,config),
              constant_segment("I",120.,0.,grammar,config),
              constant_segment(mode,max(g["min_duration_s"],horizon-first-120.),value,grammar,config)]
        anchors.append(dict(grammar=grammar,segments=segs))
    for current in [-4.,-6.,-10.,-12.]:
        anchors.append(dict(grammar=grammar,segments=[constant_segment("I",horizon,float(np.clip(current,ilow,ihigh)),grammar,config)]))
    for voltage in [4.,4.2]:
        anchors.append(dict(grammar=grammar,segments=[constant_segment("V",horizon,float(np.clip(voltage,vlow,vhigh)),grammar,config)]))
    for current in [-3.,-5.,-7.5]:
        for switch in [300.,900.,1800.]:
            a=constant_segment("I",switch,float(np.clip(current,ilow,ihigh)),grammar,config)
            b=constant_segment("V",max(g["min_duration_s"],horizon-switch),float(np.clip(4.1,vlow,vhigh)),grammar,config)
            anchors.append(dict(grammar=grammar,segments=[a,b]))
    out=[]; seen=set()
    for candidate in anchors:
        p,_=repair_durations(candidate,config)
        if len(p["segments"])<=g["max_segments"] and protocol_key(p) not in seen:
            out.append(p); seen.add(protocol_key(p))
        if len(out)==count: return out
    while len(out)<count:
        n=int(rng.integers(1,int(g["max_segments"])+1)); segments=[]
        for _ in range(n):
            mode="I" if rng.random()<.7 else "V"; lo,hi=mode_bounds(mode,config)
            duration=float(rng.uniform(g["min_duration_s"],min(horizon,horizon/n*1.4)))
            segments.append(constant_segment(mode,duration,float(rng.uniform(lo,hi)),grammar,config))
        p,_=repair_durations(dict(grammar=grammar,segments=segments),config)
        if protocol_key(p) not in seen: out.append(p); seen.add(protocol_key(p))
    return out

def convert_protocol(protocol,grammar,config):
    """Convert shared initial anchors; evolutionary operators never use this."""
    old=protocol["grammar"]; result=dict(grammar=grammar,segments=[]); errors=[]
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
    choices=["levels","duration"]
    if g["operator_regime"]=="structural": choices += ["insert","delete","split","merge","reorder","mode"]
    operation=str(rng.choice(choices)); i=int(rng.integers(len(segments)))
    meta=dict(operator=operation,approximation_rmse=0.,approximation_units=None)
    if operation=="insert" and len(segments)<g["max_segments"]:
        segments.insert(int(rng.integers(len(segments)+1)),random_segment(family,config,rng))
    elif operation=="delete" and len(segments)>1: segments.pop(i)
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
        # Explicit parameter-domain bounds. No pointwise waveform clipping occurs.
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
    if not segments: segments=[copy.deepcopy(a["segments"][0])]
    truncated=max(0,len(segments)-g["max_segments"]); segments=segments[:g["max_segments"]]
    p,changed=repair_durations(dict(grammar=a["grammar"],segments=segments),config); validate_protocol(p,config)
    return p,dict(operator="crossover",cuts=[ia,ib],truncated_segments=truncated,duration_bounds_applied=changed,approximation_rmse=0.)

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
    return np.asarray(features,dtype=np.float32).reshape(-1)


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


def _segment_polynomial(segment, grammar):
    """Power-basis Polynomial in normalized segment time, if polynomial."""
    from numpy.polynomial import Polynomial
    c=np.asarray(segment["coeff"],float)
    if grammar=="hold": return Polynomial([c[0]])
    if grammar=="ramp": return Polynomial([c[0],c[1]-c[0]])
    if grammar=="lagrange":
        nodes=chebyshev_nodes(len(c)-1); p=Polynomial([0.])
        for j,value in enumerate(c):
            basis=Polynomial([1.])
            for k in range(len(c)):
                if k!=j: basis*=Polynomial([-nodes[k],1.])/(nodes[j]-nodes[k])
            p+=float(value)*basis
        return p
    return None


def segment_critical_points(segment, grammar):
    """Interior stationary points; Fourier uses its finite trig polynomial."""
    p=_segment_polynomial(segment,grammar)
    if p is not None:
        roots=p.deriv().roots()
        return sorted(float(z.real) for z in roots if abs(z.imag)<1e-8 and 0<z.real<1)
    c=np.asarray(segment["coeff"],float); h=(len(c)-2)//2
    # dI/dtau is a finite Laurent polynomial in z=exp(2*pi*i*tau).
    coefficients=np.zeros(2*h+1,dtype=complex); coefficients[h]=c[1]-c[0]
    for k in range(1,h+1):
        omega=2*np.pi*k; b,a=c[2*k],c[2*k+1]
        coefficients[h+k]=omega*(b+1j*a)/2
        coefficients[h-k]=omega*(b-1j*a)/2
    nz=np.flatnonzero(np.abs(coefficients)>1e-14)
    if not len(nz): return []
    roots=np.polynomial.polynomial.polyroots(coefficients[nz[0]:nz[-1]+1])
    points=[]
    for z in roots:
        if abs(abs(z)-1)<1e-4:
            tau=float((np.angle(z)/(2*np.pi))%1)
            if 1e-12<tau<1-1e-12: points.append(tau)
    return sorted(set(points))


def segment_bounds(segment, grammar, conservative_fourier=True):
    """Continuous command bounds, not sampled-grid bounds.

    Polynomial bounds use all derivative roots. The Fourier admissibility bound
    is conservative: it can reject a valid waveform but cannot accept interior
    overshoot merely because a grid missed it.
    """
    if grammar=="fourier" and conservative_fourier:
        c=np.asarray(segment["coeff"],float)
        amps=sum(float(np.hypot(c[2*k],c[2*k+1])) for k in range(1,(len(c)-2)//2+1))
        offset=sum(c[3::2])
        return float(min(c[:2])-offset-amps),float(max(c[:2])-offset+amps)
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
    """Numerical command identity from analytic global-time representations.

    Constants, ramps, Lagrange polynomials and affine Fourier segments share a
    power basis in global normalized time u=t/total_duration. Full Fourier terms
    use global cycles and phases. Canonical function coefficients/frequencies are
    rounded to 8 decimal places; merged durations are rounded to 9 decimal places
    in seconds. Near-constant representation detection first uses 12 decimals.
    These tolerances remove floating arithmetic artifacts far below the solver
    accuracy; this is numerical identity, not bitwise genotype identity.

    Adjacent same-mode pieces with the same analytic command are merged BEFORE
    duration rounding. Genuine jumps, mode changes and different time dependence
    remain distinct. No sampled-grid or four-feature matching is used.
    """
    from numpy.polynomial import Polynomial
    family=protocol["grammar"]; rows=[]
    durations=[float(s["duration_s"]) for s in protocol["segments"]]
    if not durations or any(not np.isfinite(d) or d<=0 for d in durations):
        raise ValueError("Command identity requires finite positive durations")
    total=math.fsum(durations)
    horizon=total if until_s is None else float(until_s)
    if not np.isfinite(horizon) or horizon <= 0 or horizon > total + 1e-8:
        raise ValueError("Identity prefix must lie within the physical command")
    elapsed_terms=[]

    def rounded(value,digits=8):
        out=round(float(value),digits)
        return 0.0 if out==0 else out

    def polynomial_coefficients(poly):
        coeff=[rounded(x) for x in poly.coef]
        while len(coeff)>1 and coeff[-1]==0.: coeff.pop()
        return tuple(coeff)

    for segment,duration in zip(protocol["segments"],durations):
        c=np.asarray(segment["coeff"],float)
        if not np.isfinite(c).all(): raise ValueError("Nonfinite command coefficients")
        near=np.round(c,12)
        start=math.fsum(elapsed_terms); elapsed_terms.append(duration)
        if start >= horizon - 1e-10:
            break
        used_duration=min(duration,horizon-start)
        if family=="fourier":
            constant=bool(near[0]==near[1] and np.all(near[2:]==0.))
        else:
            constant=bool(np.all(near==near[0]))
        harmonics=[]
        if constant:
            poly=Polynomial([float(c[0])])
        elif family!="fourier":
            # Compose the exact local polynomial with tau=(T*u-start)/duration.
            poly=_segment_polynomial(segment,family)(Polynomial([-start/duration,horizon/duration]))
        else:
            slope=(c[1]-c[0])/duration
            poly=Polynomial([c[0]-slope*start-float(np.sum(c[3::2])),slope*horizon])
            for k in range(1,(len(c)-2)//2+1):
                b,a=float(c[2*k]),float(c[2*k+1])
                if near[2*k]==0. and near[2*k+1]==0.: continue
                cycles=k*horizon/duration
                phase=-2*np.pi*k*start/duration
                sine=b*np.cos(phase)-a*np.sin(phase)
                cosine=b*np.sin(phase)+a*np.cos(phase)
                sine,cosine=rounded(sine),rounded(cosine)
                if sine!=0. or cosine!=0.:
                    harmonics.append((rounded(cycles),sine,cosine))
        function=(polynomial_coefficients(poly),tuple(harmonics))
        if rows and rows[-1][0]==segment["mode"] and rows[-1][2]==function:
            rows[-1][1].append(used_duration)
        else:
            rows.append([segment["mode"],[used_duration],function])
    canonical={"identity_schema":"analytic_global_time_v2",
               "function_decimals":8,"duration_decimals":9,
               "segments":[[mode,rounded(math.fsum(ds),9),function] for mode,ds,function in rows]}
    return hashlib.sha256(json.dumps(canonical,separators=(",",":"),allow_nan=False).encode()).hexdigest()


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
