"""Post-hoc physical readouts of the observed trace, not optimization constraints.

Integrals are piecewise linear within each solver segment. No interpolation
across control discontinuities. Extrema are sampled, including event endpoints.
No unavailable metric is imputed, and partial results are labeled elsewhere.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import trapezoid

def duration_above(t, x, threshold):
    """Exact duration for linearly interpolated sampled values strictly above threshold."""
    t=np.asarray(t,float); x=np.asarray(x,float)-float(threshold)
    if len(t)<2: return 0.
    dt=np.maximum(0,np.diff(t)); a=x[:-1]; b=x[1:]
    fraction=np.zeros_like(a)
    fraction[(a>0)&(b>0)]=1.
    cross=(a>0)^(b>0)
    fraction[cross]=np.maximum(a[cross],b[cross])/np.abs(b[cross]-a[cross])
    return float(dt@fraction)

def trace_diagnostics(chunks, settings):
    if not chunks: return {}
    high=float(settings["diagnostic_voltage_V"][1]); low=float(settings["diagnostic_voltage_V"][0])
    limit=float(settings["diagnostic_current_A"])
    t=[np.asarray(c["t_s"],float) for c in chunks]
    I=[np.asarray(c["I_A"],float) for c in chunks]; V=[np.asarray(c["V_V"],float) for c in chunks]
    modes=[int(c["mode"][0]) for c in chunks]
    dt=[float(q[-1]-q[0]) for q in t]; total=sum(dt)
    # I^2 and I*V integrated analytically for linear interpolation (or sampled trapezoids for clipping).
    sq=sum(float(np.sum(np.diff(q)*(x[:-1]**2+x[:-1]*x[1:]+x[1:]**2)/3)) for q,x in zip(t,I))
    gross=[float(trapezoid(c["gross_rate_mAh_s"],q)) for c,q in zip(chunks,t)]
    energy_out=sum(float(trapezoid(np.maximum(i*v,0),q))/3600 for q,i,v in zip(t,I,V))
    charge_in=sum(float(trapezoid(np.maximum(-i,0),q))/3600 for q,i in zip(t,I))
    charge_out=sum(float(trapezoid(np.maximum(i,0),q))/3600 for q,i in zip(t,I))
    def variation(xs):
        return float(sum(np.abs(np.diff(x)).sum() for x in xs)+sum(abs(b[0]-a[-1]) for a,b in zip(xs[:-1],xs[1:])))
    # |I|>limit evaluated as two disjoint threshold crossings; handles sign reversal.
    high_i=sum(duration_above(q,i,limit)+duration_above(q,-i,limit) for q,i in zip(t,I))
    high_v=sum(duration_above(q,v,high) for q,v in zip(t,V))
    low_v=sum(duration_above(q,-v,-low) for q,v in zip(t,V))
    t_v=sum(d for d,m in zip(dt,modes) if m==1)
    def fraction(x): return x/total if total>0 else np.nan
    potential=[c.get("negative_surface_potential_V") for c in chunks]
    # Net removal proxy from negative net plating rate, separate from gross deposition.
    removal=sum(float(trapezoid(np.maximum(-c["net_rate_mAh_s"],0),q)) for c,q in zip(chunks,t))
    out=dict(peak_charge_current_A=max(float(np.maximum(-i,0).max()) for i in I),
             peak_discharge_current_A=max(float(np.maximum(i,0).max()) for i in I),
             rms_current_A=np.sqrt(sq/total) if total>0 else np.nan,
             time_above_diagnostic_voltage_s=high_v,time_below_diagnostic_voltage_s=low_v,
             time_above_diagnostic_current_s=high_i,
             fraction_above_diagnostic_voltage=fraction(high_v),
             fraction_below_diagnostic_voltage=fraction(low_v),
             fraction_above_diagnostic_current=fraction(high_i),
             time_current_control_s=total-t_v,time_voltage_control_s=t_v,
             current_control_fraction=fraction(total-t_v),voltage_control_fraction_observed=fraction(t_v),
             charge_throughput_Ah=charge_in+charge_out,net_charge_in_Ah=charge_in-charge_out,
             energy_out_Wh=energy_out,
             current_total_variation_A=variation(I),voltage_total_variation_V=variation(V),
             gross_current_control_mAh=sum(v for v,m in zip(gross,modes) if m==0),
             gross_voltage_control_mAh=sum(v for v,m in zip(gross,modes) if m==1),
             net_stripping_proxy_mAh=removal,
             fraction_gross_voltage_control=sum(v for v,m in zip(gross,modes) if m==1)/sum(gross) if sum(gross)>0 else np.nan)
    if all(v is not None and np.isfinite(v).all() for v in potential):
        out["time_negative_surface_potential_below_zero_s"]=sum(duration_above(q,-np.asarray(v),0) for q,v in zip(t,potential))
    return out
