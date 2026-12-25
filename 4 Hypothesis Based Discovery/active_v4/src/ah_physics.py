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
from ah_grammar import (admissible_program, command_segment_features,
                        constant_segment, phase, truncate_protocol)
from ah_features import FEATURE_NAMES, extract_hypothesis_features, diagnostic_prefixes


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
        "feature_names":list(FEATURE_NAMES),"features":[np.nan]*4,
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

