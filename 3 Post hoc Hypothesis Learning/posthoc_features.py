"""Electrical post hoc features for Evolutionary_Grammar_Search schema 1.0.

Only t_s, I_A, V_V, soc, mode and segment_index enter realized predictors.
I_A follows PyBaMM: negative current charges. Damage channels are never read.
Within each native segment, signals are approximated by interval midpoints.
Duplicate boundary timestamps retain their one-sided values; no quadrature
interval crosses a segment change. Memory is integrated exactly for these
piecewise-constant interval signals. This is not an output-resolution study.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import numpy as np

FEATURE_VERSION = "1.0.0"
COMMAND_KEY_TOLERANCES = dict(time_s=0.001, current_A=0.001, voltage_V=0.0001,
                              polyline_vertical_tolerance_fraction=0.25,
                              maximum_unobserved_boundary_gap_s=0.001)
C_GRAMMAR = {
    "signals": ["charge", "reverse", "voltage38", "voltage40", "rest", "CV"],
    "signal_definitions": {"charge":"max(-I_A,0)/5 A", "reverse":"max(I_A,0)/5 A",
        "voltage38":"max(V_V-3.8 V,0)/0.4 V", "voltage40":"max(V_V-4.0 V,0)/0.2 V",
        "rest":"1(abs(I_A)<0.05 A)", "CV":"1(mode=voltage control)"},
    "reductions": ["mean", "integral"], "unary": ["square", "memory", "lag"],
    "binary": ["product"], "time_constants_s": [15, 60, 240],
    "maximum_operator_depth_before_reduction": 2,
    "receivers": ["charge", "voltage40"],
    "search": "finite enumeration; no unrestricted expression-tree evolution",
}


def _trace_intervals(trace):
    names = ("t_s", "I_A", "V_V", "soc", "mode", "segment_index")
    missing = [key for key in names if key not in trace]
    if missing:
        raise ValueError("Missing electrical trace channels: " + ", ".join(missing))
    a = {key: np.asarray(trace[key], dtype=float) for key in names}
    if any(x.ndim != 1 for x in a.values()) or len({len(x) for x in a.values()}) != 1:
        raise ValueError("Electrical trace channels must be equally sized vectors")
    if len(a["t_s"]) < 2 or not all(np.isfinite(x).all() for x in a.values()):
        raise ValueError("Need at least two finite electrical trace samples")
    if not np.isin(a["mode"], (0, 1)).all():
        raise ValueError("Control mode must be 0=current or 1=voltage")
    t = a["t_s"] - a["t_s"][0]
    delta = np.diff(t)
    seg = a["segment_index"]
    if (delta < -1e-8).any() or (np.diff(seg) < 0).any():
        raise ValueError("Trace time and segment indices must be nondecreasing")
    same = seg[1:] == seg[:-1]
    if np.any(same & (a["mode"][1:] != a["mode"][:-1])):
        raise ValueError("A native segment changes control mode internally")
    gaps = np.maximum(delta[~same], 0)
    if len(gaps) and gaps.max() > COMMAND_KEY_TOLERANCES["maximum_unobserved_boundary_gap_s"]:
        raise ValueError("Missing positive-duration interval between native segments")
    keep = same & (delta > 1e-10)
    if not keep.any():
        raise ValueError("No positive-duration within-segment intervals")
    dt = delta[keep]
    mid = lambda key: (a[key][:-1][keep] + a[key][1:][keep]) / 2
    return a, t, keep, dt, t[:-1][keep], t[1:][keep], mid


def memory_interval_average(signal, dt, tau_s):
    """Exact mean m on each interval for tau*dm/dt = x-m, with m(0)=0."""
    x, dt = np.asarray(signal, float), np.asarray(dt, float)
    if tau_s <= 0 or x.shape != dt.shape or np.any(dt <= 0):
        raise ValueError("Memory requires positive time widths and time constant")
    answer = np.empty_like(x)
    state = 0.0
    for j, (level, width) in enumerate(zip(x, dt)):
        rise = -np.expm1(-width / tau_s)
        answer[j] = level + (state - level) * tau_s * rise / width
        state += (level - state) * rise
    return answer


def _lag_interval_value(x, left, right, lag_s):
    # Zero before the charge starts; piecewise-constant values inside intervals.
    target = (left + right) / 2 - lag_s
    idx = np.searchsorted(right, target, side="right")
    bounded = np.minimum(idx, len(x) - 1)
    valid = (idx < len(x)) & (target >= 0) & (
        target >= left[bounded] - COMMAND_KEY_TOLERANCES["maximum_unobserved_boundary_gap_s"])
    return np.where(valid, x[bounded], 0.0)


def _segment_value(segment, grammar, tau):
    """Same fixed-family formulas as the producer; retain interior overshoot."""
    x = np.asarray(tau, float)
    c = np.asarray(segment["coeff"], float)
    if not np.isfinite(c).all() or not len(c):
        raise ValueError("Invalid commanded coefficients")
    if grammar == "hold" and len(c) == 1:
        return np.full_like(x, c[0])
    if grammar == "ramp" and len(c) == 2:
        return c[0] + (c[1] - c[0]) * x
    if grammar == "lagrange" and len(c) >= 2:
        nodes = (1 - np.cos(np.pi * np.arange(len(c)) / (len(c) - 1))) / 2
        result = np.zeros_like(x)
        for j, value in enumerate(c):
            term = np.ones_like(x)
            for k in range(len(c)):
                if k != j:
                    term *= (x - nodes[k]) / (nodes[j] - nodes[k])
            result += value * term
        return result
    if grammar == "fourier" and len(c) >= 2 and (len(c) - 2) % 2 == 0:
        result = c[0] + (c[1] - c[0]) * x
        for k in range(1, (len(c) - 2) // 2 + 1):
            result += c[2*k] * np.sin(2*np.pi*k*x) + c[2*k+1] * (np.cos(2*np.pi*k*x) - 1)
        return result
    raise ValueError("Unsupported grammar or coefficient count")


def command_features(protocol, config=None):
    """Predictors available before simulation; never use the realized endpoint.

    Command moments use 129 quadrature nodes per planned segment. Current and
    voltage levels are summarized separately because their units differ. Values
    beyond the target-reaching prefix remain planned, not realized, quantities.
    """
    del config  # This schema stores all actual coefficients in the protocol.
    grammar, segments = protocol["grammar"], protocol["segments"]
    if not segments:
        raise ValueError("An empty program has no command predictors")
    duration = np.asarray([s["duration_s"] for s in segments], float)
    if not np.isfinite(duration).all() or np.any(duration <= 0):
        raise ValueError("Command durations must be positive and finite")
    total = duration.sum()
    x = np.linspace(0., 1., 129)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    by_mode = {"I": [], "V": []}
    start = 0.
    jump_I, jump_V, previous = 0., 0., None
    for segment, width in zip(segments, duration):
        mode = segment["mode"]
        if mode not in by_mode:
            raise ValueError("Unknown commanded control mode")
        value = _segment_value(segment, grammar, x)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite commanded waveform")
        by_mode[mode].append((width, value, (start + width*x) / total))
        if previous is not None and mode == previous[0]:
            if mode == "I": jump_I += abs(value[0] - previous[1])
            else: jump_V += abs(value[0] - previous[1])
        previous = (mode, value[-1])
        start += width
    values = {"cmd__planned_duration_min": float(total/60), "cmd__segments": float(len(segments)),
              "cmd__mode_switches": float(sum(a["mode"] != b["mode"] for a,b in zip(segments[:-1],segments[1:]))),
              "cmd__current_jump_A": float(jump_I), "cmd__voltage_jump_V": float(jump_V)}
    units = {"planned_duration_min":"min", "segments":"count", "mode_switches":"count",
             "current_jump_A":"A", "voltage_jump_V":"V"}
    for mode, suffix, scale in (("I", "current", "A"), ("V", "voltage", "V")):
        rows = by_mode[mode]
        amount = sum(w for w, _, _ in rows)
        signals = [(w, np.maximum(-v, 0) if mode == "I" else v, u) for w,v,u in rows]
        mean = sum(w*trap(v,x) for w,v,_ in signals)/amount if amount else 0.
        second = sum(w*trap(v*v,x) for w,v,_ in signals)/amount if amount else 0.
        centroid = sum(w*trap(v*u,x) for w,v,u in signals)/max(amount*mean,1e-15) if amount else 0.
        peak = max((float(v.max()) for _,v,_ in signals), default=0.)
        summary = {f"{suffix}_fraction":amount/total, f"{suffix}_mean":mean,
                   f"{suffix}_rms":np.sqrt(max(0.,second)), f"{suffix}_peak":peak,
                   f"{suffix}_time_centroid":centroid}
        for key,val in summary.items():
            values["cmd__"+key] = float(val)
            units[key] = "1" if key.endswith(("fraction","centroid")) else scale
    catalog = [dict(name=k, group="command", family="planned_command", expression=k[5:],
                    units=units[k[5:]]) for k in values]
    return values, catalog


def extract_features(trace, protocol, config=None):
    """Return (numeric features, feature catalog, numerical diagnostics)."""
    a, t, keep, dt, left, right, midpoint = _trace_intervals(trace)
    V, I, S = midpoint("V_V"), midpoint("I_A"), midpoint("soc")
    charge, reverse = np.maximum(-I, 0), np.maximum(I, 0)
    cv = a["mode"][:-1][keep] == 1
    rest = np.abs(I) < .05
    duration = dt.sum()
    integral = lambda z: float(np.dot(np.broadcast_to(z, dt.shape), dt))
    pos = lambda z: np.maximum(z, 0.)
    values, catalog = {}, []
    def add(name, value, group, family, expression, units, **extra):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Nonfinite feature: " + name)
        values[name] = value
        catalog.append(dict(name=name, group=group, family=family, expression=expression, units=units, **extra))
    add("base__duration_min", duration/60, "baseline", "duration", "observed charging duration", "min")
    descriptors = {
        "charge_Ah":(integral(charge)/3600,"Ah"), "discharge_Ah":(integral(reverse)/3600,"Ah"),
        "rms_charge_A":(np.sqrt(integral(charge**2)/duration),"A"),
        "peak_charge_A":(np.maximum(-a["I_A"],0).max(),"A"),
        "mean_V":(integral(V)/duration,"V"), "peak_V":(a["V_V"].max(),"V"),
        "std_V":(np.sqrt(max(0.,integral((V-integral(V)/duration)**2)/duration)),"V"),
        "cv_fraction":(integral(cv)/duration,"1"), "rest_fraction":(integral(rest)/duration,"1"),
        "late_charge_Ah":(integral(charge*(S>.6))/3600,"Ah"), "mean_soc":(integral(S)/duration,"1"),
        "above4_min":(integral(V>4.)/60,"min"), "excess4_Vmin":(integral(pos(V-4.))/60,"V min"),
        "dose4_V2min":(integral(pos(V-4.)**2)/60,"V^2 min"),
        "current_dose_A2min":(integral(charge**2)/60,"A^2 min"),
        "late_current_dose_A2min":(integral(charge**2*(S>.6))/60,"A^2 min"),
    }
    baseline = {"charge_Ah","discharge_Ah","rms_charge_A","mean_V","excess4_Vmin",
                "dose4_V2min","late_current_dose_A2min","cv_fraction"}
    for key,(value,unit) in descriptors.items():
        add("desc__"+key,value,"descriptor","instantaneous_exposure",key,unit,exposure_baseline=key in baseline)
    for theta in (3.8,3.9,4.0,4.1):
        tag = str(theta).replace(".","p")
        hot = pos(V-theta)
        for kind,signal,unit in (("dwell",V>theta,"min"),("excess",hot,"V min"),("squared_dose",hot**2,"V^2 min")):
            add(f"a__{kind}_{tag}",integral(signal)/60,"A",kind,f"int({kind}(V,{theta}V))",""+unit)
        for tau in (15,60,240):
            add(f"a__memory_{tag}_{tau}",integral(hot*memory_interval_average(hot,dt,tau))/60,"A",
                "voltage_memory",f"int((V-{theta})+ * memory((V-{theta})+,{tau}s))","V^2 min")
    for threshold in (.45,.6,.7):
        tag = str(threshold).replace(".","p")
        add(f"a__late_current_{tag}",integral(charge**2*(S>threshold))/60,"A","current_placement",
            f"int(Icharge^2 * 1(SOC>{threshold}))","A^2 min")
        add(f"a__late_voltage_{tag}",integral(pos(V-4.)**2*(S>threshold))/60,"A","voltage_placement",
            f"int((V-4V)+^2 * 1(SOC>{threshold}))","V^2 min")
        add(f"a__rest_placement_{tag}",integral(rest*(S>threshold))/60,"A","rest_placement",
            f"int(1(abs(I)<0.05A) * 1(SOC>{threshold}))","min")
    add("a__cv_tail",integral(charge*cv*(V>4.))/3600,"A","CV_tail","int(Icharge * CV * 1(V>4V))","Ah")
    boundaries = np.flatnonzero(a["segment_index"][1:] != a["segment_index"][:-1])
    dv, event_t = np.diff(a["V_V"])[boundaries], t[1:][boundaries]
    for tau in (15,60,240):
        add(f"a__reverse_precursor_{tau}",integral(charge*_lag_interval_value(reverse,left,right,tau))/60,
            "A","reverse_precursor",f"int(Icharge * lag(Idischarge,{tau}s))","A^2 min")
        for direction,label in ((1,"down_up"),(-1,"up_down")):
            events = direction*dv
            strength = 0.
            for j in np.flatnonzero(events < -.01):
                later = np.flatnonzero((np.arange(len(events))>j)&(event_t<=event_t[j]+tau)&(events>.01))
                if len(later): strength += -events[j]*events[later[0]]
            add(f"a__{label}_{tau}",strength,"A",label,f"native {label} voltage edges within {tau}s","V^2")
    # B: scalar descriptors, selected squares and pair products; duration is separate.
    for key,(value,unit) in descriptors.items():
        add("b__"+key,value,"B","scalar",key,unit)
    algebra = ("rms_charge_A","mean_V","late_charge_Ah","above4_min","cv_fraction","discharge_Ah","rest_fraction")
    for key in algebra:
        value,unit=descriptors[key]
        add("b__square_"+key,value**2,"B","square",f"{key}^2",f"({unit})^2")
    for p,q in itertools.combinations(algebra,2):
        add(f"b__product_{p}__{q}",descriptors[p][0]*descriptors[q][0],"B","product",f"{p} * {q}",
            f"({descriptors[p][1]}) ({descriptors[q][1]})")
    signals = {"charge":charge/5., "reverse":reverse/5., "voltage38":pos(V-3.8)/.4,
               "voltage40":pos(V-4.)/.2, "rest":rest.astype(float), "CV":cv.astype(float)}
    for name,x in signals.items():
        add(f"c__mean_{name}",integral(x)/duration,"C","mean",f"mean({name})","1")
        add(f"c__integral_{name}",integral(x)/60,"C","integral",f"int({name})","min")
        if name not in ("rest","CV"):  # Their squares are exactly redundant.
            add(f"c__square_{name}",integral(x*x)/60,"C","square",f"int({name}^2)","min")
        for tau in C_GRAMMAR["time_constants_s"]:
            for op,transformed in (("memory",memory_interval_average(x,dt,tau)),
                                   ("lag",_lag_interval_value(x,left,right,tau))):
                for receiver in C_GRAMMAR["receivers"]:
                    add(f"c__{op}_{name}_{tau}__{receiver}",integral(transformed*signals[receiver])/60,
                        "C",op,f"int({op}({name},{tau}s)*{receiver})","min")
    planned, planned_catalog = command_features(protocol,config)
    values.update(planned); catalog.extend(planned_catalog)
    diagnostics = dict(feature_version=FEATURE_VERSION, trace_samples=len(t), valid_intervals=len(dt),
        integrated_duration_s=float(duration), trace_span_s=float(t[-1]), max_interval_s=float(dt.max()),
        excluded_boundary_gap_s=float(t[-1]-duration), executed_segments=int(len(np.unique(a["segment_index"]))),
        commanded_segments=len(protocol["segments"]), current_sign="negative charges", quadrature="within-segment midpoint",
        temporal_grammar=C_GRAMMAR, voltage_edge_count=int(len(boundaries)))
    return values,catalog,diagnostics


def executed_command_key(trace):
    """Conservative native-command equivalence key, independent of damage labels.

    Uses only applied command, control mode and elapsed time. Levels are binned
    at 1 mA / 0.1 mV and elapsed time at 1 ms. Every native point participates;
    vertical-error polyline simplification removes only deviations below one
    quarter of a level bin. Actual command jumps and mode changes break the
    polyline. Constant segment splitting does not alter the key. Bin-boundary
    neighbors and differently sampled curves can remain separate; equality is
    sampled equivalence, not proof of continuous-time equivalence. Tiny native
    boundary gaps up to 1 ms are allowed. This is for grouping, never a predictor.
    """
    a,t,_,_,_,_,_ = _trace_intervals(trace)
    command = np.asarray(trace.get("command", []),float)
    if command.shape != t.shape or not np.isfinite(command).all():
        raise ValueError("Applied command channel is required for command grouping")
    mode = a["mode"].astype(int)
    def level_scale(m):
        return COMMAND_KEY_TOLERANCES["current_A" if m==0 else "voltage_V"]
    def simplify(points, tolerance):
        points=np.asarray(points,float)
        if len(points)<3:
            return points
        retained={0,len(points)-1}; pending=[(0,len(points)-1)]
        while pending:
            lo,hi=pending.pop()
            if hi-lo<2:
                continue
            section=points[lo+1:hi]
            predicted=points[lo,1]+(points[hi,1]-points[lo,1])*(section[:,0]-points[lo,0])/(points[hi,0]-points[lo,0])
            errors=np.abs(section[:,1]-predicted)
            j=lo+1+int(np.argmax(errors))
            if errors.max()>tolerance:
                retained.add(j);pending.extend([(lo,j),(j,hi)])
        return points[sorted(retained)]
    runs=[]; points=[(t[0],command[0])]; active=int(mode[0])
    for j in range(1,len(t)):
        boundary=a["segment_index"][j]!=a["segment_index"][j-1]
        jump=boundary and abs(command[j]-command[j-1])>level_scale(active)/4
        if mode[j]!=active or jump:
            runs.append((active,points));active=int(mode[j]);points=[(t[j],command[j])]
        elif t[j]-points[-1][0] <= 1e-10:
            # Preserve significant simultaneous changes as their own event.
            if abs(command[j]-points[-1][1])>level_scale(active)/4:
                runs.append((active,points));points=[(t[j],command[j])]
            else:
                points[-1]=(points[-1][0],command[j])
        else:
            points.append((t[j],command[j]))
    runs.append((active,points))
    canonical=[]
    for m,points in runs:
        scale=level_scale(m)
        reduced=simplify(points,scale*COMMAND_KEY_TOLERANCES["polyline_vertical_tolerance_fraction"])
        canonical.append([m,[[int(round(q/COMMAND_KEY_TOLERANCES["time_s"])),int(round(z/scale))] for q,z in reduced]])
    span_bin = int(round(t[-1]/COMMAND_KEY_TOLERANCES["time_s"]))
    payload=[span_bin,canonical]
    return hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()
