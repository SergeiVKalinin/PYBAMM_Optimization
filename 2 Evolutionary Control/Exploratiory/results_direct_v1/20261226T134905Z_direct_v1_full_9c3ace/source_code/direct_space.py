"""Direct sampled control trajectory; no fitted global waveform coefficients.

'segments' are solely contiguous control-mode blocks used by the physical
solver. Each block contains explicit local sample times and physical values.
The evolutionary operators edit those samples, times and modes. Linear
interpolation is the defined numerical readout, not an evolved representation.
"""
from __future__ import annotations
import copy, hashlib, json
import numpy as np

GRAMMARS=("direct",)
MUTATIONS=("point","local_bump","early_ramp","terminal_taper","local_oscillation",
           "global_level","local_scale","smooth","time_warp","duration_scale",
           "extend","delete_window","insert_window","switch_mode","reverse_window","plateau")
CROSSOVERS=("single_time","window_replace","alternating","blend","fractional_splice")

def grammar_config(c):
    return {**dict(max_segments=8,min_duration_s=60.,max_duration_s=10800.,max_horizon_s=10800.,
             voltage_bounds_V=[3.4,5.],current_bounds_A=[-15.,0.],voltage_max_V=5.,
             sample_spacing_s=120.,max_sample_factor=3.),**c.get("grammar",{})}

def mode_bounds(m,c):
    return np.asarray(grammar_config(c)["current_bounds_A" if m=="I" else "voltage_bounds_V"],float)
def intensity(m,v,c):
    a,b=mode_bounds(m,c);v=np.asarray(v,float)
    return (b-v)/(b-a) if m=="I" else (v-a)/(b-a)
def physical(m,q,c):
    a,b=mode_bounds(m,c);q=np.asarray(q,float)
    return b-(b-a)*q if m=="I" else a+(b-a)*q
def duration(p):return float(sum(b["duration_s"] for b in p["segments"]))
def protocol_key(p):
    return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def segment_value(b,f,tau):
    x=np.asarray(tau,float)
    y=np.interp(x*b["duration_s"],b["t_s"],b["values"])
    return float(y) if y.ndim==0 else y
def phase(s): return (0.,1.)  # unused by the direct evaluator
def execution_segments(p,c):return [dict(copy.deepcopy(b),stage="waveform") for b in p["segments"]]
def convert_protocol(p,f,c):
    assert f=="direct" and p["grammar"]=="direct"
    return copy.deepcopy(p),0.
def grid(d,c):
    # Uniform nominal spacing plus the exact endpoint.
    dt=float(grammar_config(c)["sample_spacing_s"])
    return np.r_[np.arange(0.,d-1e-8,dt),d]
def block(mode,t,u,c):
    t=np.asarray(t,float); u=np.asarray(u,float)
    return dict(mode=mode,duration_s=float(t[-1]),t_s=t.tolist(),values=np.clip(u,*mode_bounds(mode,c)).tolist())
def normalized_block(mode,d,q,c):
    t=grid(d,c);return block(mode,t,physical(mode,np.broadcast_to(q,t.shape),c),c)
def protocol(bs): return dict(grammar="direct",segments=bs)

def validate_protocol(p,c,executed=False):
    g=grammar_config(c);bs=p["segments"]
    if p["grammar"]!="direct" or not (0 if executed else 1)<=len(bs)<=int(g["max_segments"]):
        raise ValueError("Invalid mode-block count")
    if duration(p)>g["max_horizon_s"]+1e-6:raise ValueError("Horizon exceeded")
    total=0
    for i,b in enumerate(bs):
        t=np.asarray(b["t_s"]);u=np.asarray(b["values"]);d=float(b["duration_s"])
        if b["mode"] not in ("I","V") or len(t)!=len(u) or len(t)<2 or not np.isfinite(t).all() or not np.isfinite(u).all():
            raise ValueError("Invalid direct samples")
        if abs(t[0])>1e-8 or abs(t[-1]-d)>1e-7 or np.min(np.diff(t))<=1e-8 or d<=0:
            raise ValueError("Invalid sample times")
        if np.max(np.diff(t))>g["sample_spacing_s"]+1e-6:raise ValueError("Sample spacing too large")
        if (not executed or i<len(bs)-1) and d<g["min_duration_s"]-1e-6:raise ValueError("Short mode block")
        lo,hi=mode_bounds(b["mode"],c)
        if np.min(u)<lo-1e-8 or np.max(u)>hi+1e-8:raise ValueError("Sample outside command domain")
        if i and bs[i-1]["mode"]==b["mode"]:raise ValueError("Adjacent same-mode blocks must be joined")
        total+=len(t)
    ceiling=int(np.ceil(g["max_horizon_s"]/g["sample_spacing_s"]*g["max_sample_factor"]))+4*int(g["max_segments"])
    if total>ceiling:raise ValueError("Sample count ceiling")
    return True

def restrict_block(b,a,z,c):
    """Exact piecewise-linear restriction, including off-grid event endpoints."""
    d=b["duration_s"];a=float(a);z=float(z)
    if not 0<=a<z<=d+1e-7:raise ValueError("Invalid restriction")
    z=min(z,d)
    t=np.asarray(b["t_s"]);v=np.asarray(b["values"])
    k=np.r_[a,t[(t>a+1e-8)&(t<z-1e-8)],z]
    return block(b["mode"],k-a,np.interp(k,t,v),c)
def slice_protocol(p,a,z,c):
    a=max(0.,float(a));z=min(duration(p),float(z));bs=[];s=0.
    for b in p["segments"]:
        e=s+b["duration_s"];l=max(a,s);r=min(z,e)
        if r-l>1e-8:bs.append(restrict_block(b,l-s,r-s,c))
        s=e
    return protocol(bs)
def truncate_protocol(p,t,c):
    q=slice_protocol(p,0.,min(float(t),duration(p)),c)
    validate_protocol(q,c,executed=True);return q

def join(pieces,c):
    """Same-mode joins use a one-sample interval bridge (no I/V interpolation)."""
    bs=[]
    for p in pieces:
        for z in p["segments"]:
            b=copy.deepcopy(z)
            if bs and bs[-1]["mode"]==b["mode"]:
                a=bs.pop();d=a["duration_s"]
                # Left prefix retained; the first following interval smoothly
                # joins to its next measured node. Values at later nodes stay.
                bs.append(block(a["mode"],np.r_[a["t_s"],d+np.asarray(b["t_s"])[1:]],
                                np.r_[a["values"],np.asarray(b["values"])[1:]],c))
            else:bs.append(b)
    return protocol(bs)
def resize_block(b,d,c):
    t=grid(float(d),c)
    return block(b["mode"],t,segment_value(b,"direct",t/float(d)),c)
def resize_protocol(p,d,c):
    h=duration(p);return protocol([resize_block(b,b["duration_s"]*d/h,c) for b in p["segments"]])
def proposal_parent(p,c):
    """Repair only a proposed descendant; the exact executed archive is immutable."""
    p=copy.deepcopy(p);g=grammar_config(c);bs=p["segments"]
    if not bs:raise ValueError("Empty executed parent")
    if bs[-1]["duration_s"]<g["min_duration_s"]:
        b=bs[-1];d=g["min_duration_s"]
        if duration(p)+d-b["duration_s"]>g["max_horizon_s"]:
            raise ValueError("No room to repair executed terminal block")
        # Preserve the realized prefix; extend its final command as needed.
        extra=grid(d-b["duration_s"],c)[1:]
        bs[-1]=block(b["mode"],np.r_[b["t_s"],b["duration_s"]+extra],
                      np.r_[b["values"],np.full(len(extra),b["values"][-1])],c)
    validate_protocol(p,c);return p

def _mode_durations(n,total,c,rng):
    lo=grammar_config(c)["min_duration_s"]
    return lo+(total-n*lo)*rng.dirichlet(np.ones(n)*1.5)
def sample_protocol(f,c,rng,return_meta=False):
    g=grammar_config(c);h=float(g["max_horizon_s"]);lo=float(g["min_duration_s"])
    # Diverse direct stochastic processes, not a fixed function family.
    n=int(rng.choice([1,1,1,2,2,3,4,5,6]));n=min(n,int(g["max_segments"]),max(1,int(h//lo)))
    total=float(rng.uniform(max(n*lo,.18*h),h))
    modes=[str(rng.choice(["I","V"]))]
    for _ in range(n-1):modes.append("V" if modes[-1]=="I" else "I")
    correlation=float(rng.choice([.0,.25,.65,.9,.98]))
    mean=float(rng.uniform(.08,.93));sigma=float(rng.uniform(.06,.36))
    bs=[]
    for m,d in zip(modes,_mode_durations(n,total,c,rng)):
        t=grid(d,c);q=np.empty(len(t));q[0]=rng.uniform(.02,.98)
        for k in range(1,len(q)):
            q[k]=np.clip(mean+correlation*(q[k-1]-mean)+sigma*rng.normal(),.005,.995)
        bs.append(block(m,t,physical(m,q,c),c))
    p=protocol(bs);validate_protocol(p,c)
    meta=dict(initial_template="stochastic_direct",initial_mode=modes[0],correlation=correlation,initial_intensity_mean=mean,initial_intensity_sigma=sigma)
    return (p,meta) if return_meta else p

# Twelve physically diverse reference shapes, each independently sampled in
# current and voltage control. These are initialization only, not constraints.
TEMPLATES=(
 ("constant_moderate",[0,1],[.43,.43]),
 ("constant_high",[0,1],[.9,.9]),
 ("early_rise",[0,.055,1],[.08,.98,.98]),
 ("late_rise",[0,.85,1],[.15,.2,.98]),
 ("early_fall",[0,.08,1],[.99,.5,.12]),
 ("late_fall",[0,.85,1],[.9,.9,.06]),
 ("rise_hold_taper",[0,.08,.68,1],[.12,.98,.98,.12]),
 ("early_pulse",[0,.05,.12,.36,1],[.07,.98,.12,.45,.72]),
 ("late_pulse",[0,.68,.8,.87,1],[.13,.28,.98,.15,.5]),
 ("multiple_peaks",[0,.13,.26,.4,.53,.66,.8,1],[.1,.9,.2,.9,.2,.9,.2,.65]),
 ("mixed_rise_hold",[0,.12,1],[.1,.95,.65]),
 ("mixed_hold_taper",[0,.65,1],[.85,.85,.14]),
)
def make_initial_protocols(c,seed):
    n=int(c["search"]["initial_size"]);g=grammar_config(c);h=g["max_horizon_s"]
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),73421]))
    out=[];seen=set()
    for i in range(n):
        # First 24 include all archetype/mode combinations. All additional
        # anchors alternate template variants with genuinely stochastic paths.
        if i<24 or (i>=32 and i%2==0):
            ix=(i if i<24 else (i-32)//2)%24;name,knots,levels=TEMPLATES[ix//2];mode=("I","V")[ix%2]
            # Wider initial durations/amplitudes on repeated template families.
            d=h if name.startswith("constant") else h*float(rng.uniform(.55,1.))
            q=np.clip(.5+float(rng.uniform(.88,1.09))*(np.array(levels)-.5)+rng.uniform(-.065,.065),.005,.995)
            if name.startswith("mixed"):
                f=float(knots[1]);d1=max(g["min_duration_s"],d*f);d2=max(g["min_duration_s"],d-d1)
                if d1+d2>h:d2=h-d1
                t1=grid(d1,c);t2=grid(d2,c)
                second="V" if mode=="I" else "I"
                bs=[block(mode,t1,physical(mode,np.interp(t1/d1,[0,1],q[:2]),c),c),
                    block(second,t2,physical(second,np.interp(t2/d2,[0,1],q[1:]),c),c)]
            else:
                t=grid(d,c);bs=[block(mode,t,physical(mode,np.interp(t/d,knots,q),c),c)]
            p=protocol(bs);meta=dict(initial_template=name,initial_mode=mode,initial_reference_index=i)
        else:
            p,meta=sample_protocol("direct",c,rng,True);meta.update(initial_reference_index=i)
        validate_protocol(p,c)
        if protocol_key(p) in seen:raise RuntimeError("Duplicate anchor")
        seen.add(protocol_key(p));out.append((p,meta))
    return out

def _window(t,c,rng):
    h=float(t);a,b=sorted(rng.uniform(0,h,2))
    if b-a<min(h*.25,grammar_config(c)["sample_spacing_s"]):
        b=min(h,a+min(h*.25,grammar_config(c)["sample_spacing_s"]))
    return float(a),float(b)
def _modify_samples(p,c,rng,op):
    p=copy.deepcopy(p);bs=p["segments"];b=bs[int(rng.integers(len(bs)))]
    if op=="early_ramp":b=bs[0]
    elif op=="terminal_taper":b=bs[-1]
    t=np.asarray(b["t_s"]);q=intensity(b["mode"],b["values"],c);x=t/t[-1]
    center=float(rng.uniform(.1,.9));width=float(rng.uniform(.05,.35));amp=float(rng.uniform(.08,.42)*rng.choice([-1,1]))
    if op=="point":
        idx=int(rng.integers(len(q)));q[idx]+=amp
    elif op=="local_bump":q+=amp*np.exp(-.5*((x-center)/width)**2)
    elif op=="early_ramp":q+=amp*np.maximum(0,1-x/.4)
    elif op=="terminal_taper":q+=amp*np.maximum(0,(x-.6)/.4)
    elif op=="local_oscillation":q+=amp*np.sin(2*np.pi*rng.integers(1,5)*(x-center))*np.exp(-.5*((x-center)/width)**2)
    elif op=="local_scale":q=.5+(q-.5)*(1+amp*np.exp(-.5*((x-center)/width)**2))
    elif op=="smooth":
        if len(q)>2:q[1:-1]=.25*q[:-2]+.5*q[1:-1]+.25*q[2:]
        else:q[:]=.5*q+.5*np.mean(q)
    elif op=="time_warp":q=np.interp(x**float(rng.uniform(.45,2.2)),x,q)
    elif op=="reverse_window":
        i,j=sorted(rng.integers(0,len(q),2));q[i:j+1]=q[i:j+1][::-1]
    elif op=="plateau":
        i,j=sorted(rng.integers(0,len(q),2));q[i:j+1]=float(rng.uniform(.03,.97))
    else:raise ValueError(op)
    b["values"]=physical(b["mode"],np.clip(q,0,1),c).tolist();return p

def _try_mutation(p,c,rng,op):
    g=grammar_config(c);h=duration(p);H=g["max_horizon_s"];lo=g["min_duration_s"];dt=g["sample_spacing_s"]
    if op in ("point","local_bump","early_ramp","terminal_taper","local_oscillation","local_scale","smooth","time_warp","reverse_window","plateau"):
        return _modify_samples(p,c,rng,op)
    if op=="global_level":
        q=copy.deepcopy(p);shift=float(rng.uniform(.07,.27)*rng.choice([-1,1]))
        for b in q["segments"]:b["values"]=physical(b["mode"],np.clip(intensity(b["mode"],b["values"],c)+shift,0,1),c).tolist()
        return q
    if op=="duration_scale":
        return resize_protocol(p,float(np.clip(h*np.exp(rng.normal(0,.35)),len(p["segments"])*lo,H)),c)
    if op=="extend":
        if H-h<lo:raise ValueError("Horizon full")
        d=float(rng.uniform(lo,min(H-h,max(lo,.4*H))));a=p["segments"][-1];m=a["mode"] if rng.random()<.65 else ("V" if a["mode"]=="I" else "I")
        q0=float(intensity(a["mode"],a["values"][-1],c));t=grid(d,c);v=np.interp(t/d,[0,1],[q0,rng.uniform(.02,.98)])
        return join([p,protocol([block(m,t,physical(m,v,c),c)])],c)
    a,z=_window(h,c,rng)
    if op=="delete_window":
        if h-(z-a)<lo:raise ValueError("Deletion too long")
        return join([slice_protocol(p,0,a,c),slice_protocol(p,z,h,c)],c)
    if op=="insert_window":
        if H-h<lo:raise ValueError("Horizon full")
        d=float(rng.uniform(lo,min(H-h,max(lo,.3*H))));m=str(rng.choice(["I","V"]));t=grid(d,c)
        v=np.interp(t/d,[0,.5,1],rng.uniform(.02,.98,3))
        return join([slice_protocol(p,0,a,c),protocol([block(m,t,physical(m,v,c),c)]),slice_protocol(p,a,h,c)],c)
    if op=="switch_mode":
        mid=slice_protocol(p,a,z,c)
        for b in mid["segments"]:
            old=b["mode"];new="V" if old=="I" else "I"
            b["values"]=physical(new,intensity(old,b["values"],c),c).tolist();b["mode"]=new
        return join([slice_protocol(p,0,a,c),mid,slice_protocol(p,z,h,c)],c)
    raise ValueError(op)

def mutate_protocol(parent,c,rng,operator=None):
    req=operator or str(rng.choice(MUTATIONS))
    try:p=proposal_parent(parent,c);repaired=protocol_key(p)!=protocol_key(parent)
    except ValueError:return sample_protocol("direct",c,rng),dict(operator="immigrant",requested_operator=req,fallback_reason="short or infeasible parent")
    for op in [req]*10+["global_level","point","duration_scale"]*6:
        try:
            q=_try_mutation(p,c,rng,op);validate_protocol(q,c)
            if protocol_key(q)==protocol_key(p):continue
            return q,dict(operator=op,requested_operator=req,parent_repaired=repaired,fallback_reason=None if op==req else "requested change infeasible or unchanged")
        except (ValueError,IndexError):pass
    return sample_protocol("direct",c,rng),dict(operator="immigrant",requested_operator=req,parent_repaired=repaired,fallback_reason="no legal changed offspring")

def _at(p,t):
    """Return physical mode and sampled value, right-continuous at switches."""
    s=0.
    for i,b in enumerate(p["segments"]):
        e=s+b["duration_s"]
        if t<e-1e-8 or i==len(p["segments"])-1:
            return b["mode"],float(np.interp(np.clip(t-s,0,b["duration_s"]),b["t_s"],b["values"]))
        s=e
    raise ValueError("empty trajectory")

def _try_cross(a,b,c,rng,op):
    A=duration(a);B=duration(b);common=min(A,B)
    x,z=_window(common,c,rng)
    if op=="single_time":
        return join([slice_protocol(a,0,x,c),slice_protocol(b,x,B,c)],c)
    if op=="window_replace":
        return join([slice_protocol(a,0,x,c),slice_protocol(b,x,z,c),slice_protocol(a,z,A,c)],c)
    if op=="alternating":
        cuts=np.r_[0.,np.sort(rng.uniform(0,common,3)),common];pieces=[]
        for i in range(4):pieces.append(slice_protocol(a if i%2==0 else b,cuts[i],cuts[i+1],c))
        pieces.append(slice_protocol(a,common,A,c));return join(pieces,c)
    if op=="fractional_splice":
        f=float(rng.uniform(.15,.85));return join([slice_protocol(a,0,A*f,c),slice_protocol(b,B*f,B,c)],c)
    if op=="blend":
        q=copy.deepcopy(a);w=float(rng.uniform(.2,.8));s=0.
        for z0 in q["segments"]:
            vals=np.asarray(z0["values"],float)
            for i,t in enumerate(z0["t_s"]):
                if s+t<=B:
                    mode,u=_at(b,s+t)
                    if mode==z0["mode"]:vals[i]=(1-w)*vals[i]+w*u
            z0["values"]=vals.tolist();s+=z0["duration_s"]
        return q
    raise ValueError(op)

def crossover_protocol(a,b,c,rng,operator=None):
    req=operator or str(rng.choice(CROSSOVERS))
    try:a=proposal_parent(a,c);b=proposal_parent(b,c)
    except ValueError:return mutate_protocol(a,c,rng,"point")[0],dict(operator="crossover_fallback_mutation",requested_operator=req,fallback_reason="short or infeasible parent")
    for op in [req]*12+["blend","single_time"]*8:
        try:
            q=_try_cross(a,b,c,rng,op);validate_protocol(q,c)
            if protocol_key(q) in (protocol_key(a),protocol_key(b)):continue
            return q,dict(operator="crossover_"+op,requested_operator=req,fallback_reason=None if op==req else "requested crossover infeasible or unchanged")
        except (ValueError,IndexError):pass
    q,m=mutate_protocol(a,c,rng,"local_bump");return q,dict(operator="crossover_fallback_"+m["operator"],requested_operator=req,fallback_reason="no legal distinct recombination")

def encode_protocol(p,c):
    """Pre-evaluation direct time-grid channels: mask, I mode, V mode,
    active I intensity, active V intensity. No simulated response leakage."""
    g=grammar_config(c);H=g["max_horizon_s"];t=np.r_[np.arange(0,H-1e-8,g["sample_spacing_s"]),H]
    arr=np.zeros((len(t),5),float);D=duration(p)
    for i,x in enumerate(t):
        if x>D+1e-9 or D<=0:continue
        m,u=_at(p,min(x,D));j=1 if m=="I" else 2
        arr[i,0]=1;arr[i,j]=1;arr[i,j+2]=float(intensity(m,u,c))
    # Include exact duration and endpoint commands even when event is off-grid.
    # DKL sees only the proposed program, never the executed SOC outcome.
    tail=np.zeros(2)
    if D>0:
        m,u=_at(p,D);tail[0 if m=="I" else 1]=float(intensity(m,u,c))
    return np.r_[arr.ravel(),D/H,tail].astype(np.float32)

def complexity(p,c):
    out=dict(mode_blocks=len(p["segments"]),control_points=0,mode_switches=max(0,len(p["segments"])-1),
             I_blocks=0,V_blocks=0,TV_I_A=0.,TV_V_V=0.,max_slew_I_A_min=0.,max_slew_V_V_min=0.,
             extrema=0,normalized_curvature=0.,spectral_entropy=0.)
    energies=[]
    for b in p["segments"]:
        m=b["mode"];t=np.asarray(b["t_s"])/60;u=np.asarray(b["values"]);q=intensity(m,u,c)
        out["control_points"]+=len(t);out[m+"_blocks"]+=1
        tag="I_A" if m=="I" else "V_V"
        out["TV_"+tag]+=float(np.abs(np.diff(u)).sum())
        out["max_slew_"+tag+"_min"]=max(out["max_slew_"+tag+"_min"],float(np.max(np.abs(np.diff(u)/np.diff(t)))))
        a=np.diff(q);sign=np.sign(a[np.abs(a)>1e-8]);out["extrema"]+=int(np.sum(sign[1:]!=sign[:-1]))
        if len(q)>2:
            v=np.diff(q)/np.diff(t);mid=(np.diff(t)[1:]+np.diff(t)[:-1])*.5
            out["normalized_curvature"]+=float(np.sum(np.diff(v)**2/mid))
        # Well-defined normalized spectral entropy on a uniform within-block
        # sample grid; duration-weighted, excluding constant commands.
        tt=np.linspace(0,t[-1],max(4,int(np.ceil(b["duration_s"]/grammar_config(c)["sample_spacing_s"]))+1))
        y=np.interp(tt,t,q);ps=np.abs(np.fft.rfft(y-y.mean()))[1:]**2
        if ps.sum()>1e-12:
            ps=ps/ps.sum();ent=-np.sum(ps[ps>0]*np.log(ps[ps>0]))/np.log(max(2,len(ps)))
            energies.append((b["duration_s"],float(ent)))
    if energies:out["spectral_entropy"]=sum(d*e for d,e in energies)/sum(d for d,e in energies)
    return out
