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

from ah_features import prefix_trace

PARAMETER_HYPOTHESES = ("c042", "c008", "charge_gated", "memory")
C042_AMPLITUDE = 4.497970 * 4.2559376
C008_AMPLITUDE = (2 * .0602197) ** 2


def _prior(name, bounds, distribution, unit):
    return dict(name=name, bounds=list(map(float, bounds)), distribution=distribution, unit=unit)


def default_parameter_config(profile="LIGHT"):
    full = str(profile).upper() in {"EXTENDED", "FULL"}
    return {
        "enabled": True,
        "method": "fixed_scrambled_Sobol_prior_quadrature",
        "nodes_per_hypothesis": 1024 if full else 256,
        "design_nodes_per_hypothesis": 16 if full else 8,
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
        raise ValueError("V4 preserves zero initial memory and squared current structure")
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
