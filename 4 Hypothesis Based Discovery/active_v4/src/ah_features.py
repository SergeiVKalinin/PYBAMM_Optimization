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

FEATURE_NAMES = ("c042", "c008", "charge_gated", "memory")
FEATURE_UNITS = ("mAh", "mAh", "normalized-current-squared hours", "normalized-voltage-squared hours")
LEGACY_FEATURE_NAMES = ("peak", "linear", "threshold", "time_weighted")
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(12)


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
    from ah_grammar import (admissible_program, segment_bounds, segment_value,
                            segment_integral, segment_critical_points, duration)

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
    horizon = duration(program)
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
        "feature_names": list(FEATURE_NAMES), "features": features.tolist(),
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

