"""V4 matched, physically diverse initialization (no prior outcomes required).

The reference programs are piecewise linear in normalized charging intensity.
Voltage intensity grows with V; current intensity grows with -I. A hold
campaign gets a duration-preserving staircase approximation and independent
simulation. Ramp, Lagrange and Fourier campaigns share exactly converted
linear reference programs. Template labels are provenance, never DKL features.
"""
from __future__ import annotations
import copy
import numpy as np
from grammar import (grammar_config, mode_bounds, make_initial_protocols,
    validate_protocol, convert_protocol, protocol_key, segment_value, duration)

# (archetype, time fractions, normalized command at each interval's ends).
# Two modes per archetype in FULL/HEAVY. The final two alternate control modes.
TEMPLATES = (
    ("constant_moderate", [1.], [(0.43,0.43)]),
    ("early_rise_hold", [.055,.945], [(0.06,.94),(.94,.94)]),
    ("late_rise", [.88,.12], [(.20,.20),(.20,.98)]),
    ("early_fall_taper", [.09,.91], [(.98,.48),(.48,.12)]),
    ("late_fall", [.86,.14], [(.89,.89),(.89,.06)]),
    ("rise_hold_taper", [.055,.695,.25], [(.12,.97),(.97,.97),(.97,.18)]),
    ("initial_pulse_recovery", [.04,.08,.88], [(.12,.98),(.98,.15),(.15,.55)]),
    ("delayed_pulse", [.73,.12,.15], [(.13,.35),(.35,.98),(.98,.22)]),
    ("constant_high", [1.], [(.88,.88)]),
    ("alternating_peaks", [.16,.26,.22,.36], [(.20,.91),(.91,.21),(.21,.88),(.88,.25)]),
    ("mixed_rise_then_hold", [.13,.87], [(.16,.95),(.52,.52)]),
    ("mixed_hold_then_taper", [.66,.34], [(.77,.77),(.89,.14)]),
)

def init_mode(cfg):
    mode=str(cfg["search"].get("initialization","diverse")).lower()
    if mode not in {"diverse","legacy"}:
        raise ValueError("INITIALIZATION must be diverse or legacy")
    return mode

def anchor_group(cfg, family):
    return "hold" if init_mode(cfg)=="legacy" or family=="hold" else "ramp"

def anchor_groups(cfg):
    return list(dict.fromkeys(anchor_group(cfg,f) for f in cfg["grammars"]))

def _physical(mode, q, cfg):
    lo,hi=mode_bounds(mode,cfg)
    return float(lo+(hi-lo)*q if mode=="V" else hi-(hi-lo)*q)

def _intensity(mode, x, cfg):
    lo,hi=mode_bounds(mode,cfg)
    return (np.asarray(x)-lo)/(hi-lo) if mode=="V" else (hi-np.asarray(x))/(hi-lo)

def _reference_templates(cfg, seed):
    g=grammar_config(cfg); n=int(cfg["search"]["initial_size"])
    h=float(g["max_horizon_s"]); lo=float(g["min_duration_s"])
    # Separate stream from all adaptive search generators.
    rng=np.random.default_rng(np.random.SeedSequence([int(seed), 48271]))
    refs=[]
    # At 12: all archetypes, alternating first control mode. At 24: each
    # archetype is observed with both first modes. Larger custom n repeats
    # with new continuous durations and amplitude variation.
    for i in range(n):
        j=i%len(TEMPLATES); block=i//len(TEMPLATES)
        name,weights,levels=TEMPLATES[j]
        mode=("I","V")[(j+block+int(seed)%2)%2]
        k=len(weights)
        if k>int(g["max_segments"]) or k*lo>h+1e-8:
            raise ValueError("Diverse initialization needs at least four segments and four minimum-duration intervals; use legacy for smaller custom grammars.")
        # Include long and shorter proposed horizons. Constant anchors last
        # the full horizon so they span slow charge as well as fast charge.
        total=h if name.startswith("constant") else max(k*lo, h*float(rng.uniform(.62,1.)))
        w=np.asarray(weights)*rng.uniform(.80,1.20,k); w=w/w.sum()
        d=lo+max(0.,total-k*lo)*w
        # One gain and one offset per template keep extrema and ramp direction.
        gain=float(rng.uniform(.89,1.08)); offset=float(rng.uniform(-.035,.035))
        ss=[]
        for k_i,((a,b),dt) in enumerate(zip(levels,d)):
            m=mode if not name.startswith("mixed") or k_i==0 else ("V" if mode=="I" else "I")
            v=np.clip(.5+gain*(np.array([a,b])-.5)+offset,.005,.995)
            ss.append(dict(mode=m,duration_s=float(dt),coeff=[_physical(m,q,cfg) for q in v]))
        p=dict(grammar="ramp",segments=ss)
        validate_protocol(p,cfg)
        refs.append((p,dict(initial_template=name,initial_mode=mode,initial_reference_index=i,
                            initialization_strategy="diverse",initial_reference_protocol=copy.deepcopy(p))))
    return refs

def _staircase(p,cfg):
    """Partition reference intervals to minimize an integrated squared
    normalized-command approximation error with midpoint holds."""
    g=grammar_config(cfg); ss=p["segments"]; lo=float(g["min_duration_s"])
    n=np.ones(len(ss),dtype=int)
    maxn=np.maximum(1,np.floor(np.array([s["duration_s"] for s in ss])/lo+1e-10).astype(int))
    slopes=np.array([abs(float(np.diff(_intensity(s["mode"],s["coeff"],cfg))[0])) for s in ss])
    weighted=np.array([s["duration_s"] for s in ss])*slopes**2/12.
    while n.sum()<int(g["max_segments"]):
        reduction=np.where(n<maxn,weighted*(1./n**2-1./(n+1)**2),0.)
        j=int(np.argmax(reduction))
        if reduction[j]<=1e-16: break
        n[j]+=1
    out=[]
    for s,count in zip(ss,n):
        for i in range(int(count)):
            v=segment_value(s,"ramp",(i+.5)/count)
            out.append(dict(mode=s["mode"],duration_s=float(s["duration_s"]/count),coeff=[v]))
    q=dict(grammar="hold",segments=out); validate_protocol(q,cfg)
    rmse=float(np.sqrt(np.sum(weighted/n**2)/duration(p)))
    return q,rmse

def make_anchor_groups(cfg, seed):
    if init_mode(cfg)=="legacy":
        rng=np.random.default_rng(int(seed))
        return {"hold":[(p,dict(initial_template="legacy_"+str(i),
                          initial_reference_index=i,initial_mode=p["segments"][0]["mode"],
                          initialization_strategy="legacy",initial_projection_rmse=0.))
                         for i,p in enumerate(make_initial_protocols("hold",cfg,rng))]}
    refs=_reference_templates(cfg,seed); groups={}
    for group in anchor_groups(cfg):
        entries=[]
        for p,metadata in refs:
            q,err=_staircase(p,cfg) if group=="hold" else (copy.deepcopy(p),0.)
            entries.append((q,{**copy.deepcopy(metadata),"initial_projection_rmse":err}))
        if len({protocol_key(p) for p,_ in entries})!=len(entries):
            raise ValueError("Duplicate initial anchor")
        groups[group]=entries
    return groups

def initialization_checks(cfg):
    from flow import encode_actions,decode_actions,action_match
    checks=[]; errors=[]
    for seed in cfg["seeds"]:
        groups=make_anchor_groups(cfg,seed)
        for f in cfg["grammars"]:
            for p,m in groups[anchor_group(cfg,f)]:
                q,e=convert_protocol(p,f,cfg); validate_protocol(q,cfg)
                assert e<1e-9,(f,e)
                assert action_match(q,decode_actions(f,encode_actions(q,cfg),cfg)),(f,m)
                errors.append(e)
            checks.append(dict(seed=int(seed),grammar=f,anchors=len(groups[anchor_group(cfg,f)]),
                templates=sorted({m["initial_template"] for _,m in groups[anchor_group(cfg,f)]})))
    return dict(status="passed",maximum_exact_conversion_rmse=max(errors,default=0.),checks=checks)

def save_initialization_figures(cfg,seed,groups,run_dir):
    import matplotlib.pyplot as plt
    from pathlib import Path
    from matplotlib.lines import Line2D
    if init_mode(cfg)!="diverse": return
    reference=groups.get("ramp") or groups["hold"]
    n=len(reference); cols=4; rows=int(np.ceil(n/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(15,2.35*rows),sharex=True,sharey=True,squeeze=False)
    for i,ax in enumerate(axs.flat):
        if i>=n: ax.axis("off"); continue
        _,m=reference[i]
        def draw(p,style,alpha):
            t=0.
            for s in p["segments"]:
                x=np.linspace(0,1,50)
                y=_intensity(s["mode"],segment_value(s,p["grammar"],x),cfg)
                ax.plot((t+s["duration_s"]*x)/60,y,style,color="#2563eb" if s["mode"]=="I" else "#16934d",alpha=alpha,lw=1.6)
                t+=s["duration_s"]
        draw(m["initial_reference_protocol"],"-",.95)
        if "hold" in groups: draw(groups["hold"][i][0],"--",.8)
        ax.set_title(m["initial_template"].replace("_"," ")+" · "+m["initial_mode"],fontsize=9)
        ax.set_ylim(-.03,1.03); ax.grid(alpha=.2)
    fig.supxlabel("Proposed elapsed time (min)"); fig.supylabel("Normalized charging intensity, per control mode")
    fig.legend(handles=[Line2D([0],[0],color="#2563eb",label="Current"),Line2D([0],[0],color="#16934d",label="Voltage"),
                         Line2D([0],[0],color="gray",label="Reference ramp"),Line2D([0],[0],color="gray",ls="--",label="Hold approximation")],loc="upper center",ncol=4)
    fig.tight_layout(rect=(.02,.025,1,.93))
    path=Path(run_dir)/"figures"/f"initialization_seed{seed}.png"; path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=140,bbox_inches="tight"); plt.close(fig)
