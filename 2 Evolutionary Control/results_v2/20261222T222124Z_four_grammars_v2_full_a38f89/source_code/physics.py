"""State-continuous PyBaMM evaluator for fixed mixed-control grammar searches.

Current commands follow PyBaMM's convention: negative current charges the cell.
SOC here is an explicitly calibrated negative-electrode stored-charge proxy.
The default physics profile measures plating; it does not simulate every ageing
mechanism. A solver failure is retained as a status, never invented damage.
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
from grammar import execution_segments, validate_protocol, grammar_config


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
    "upper_voltage_cutoff_V": 5.0,
    "lower_voltage_cutoff_V": 2.5,
    "diagnostic_current_A": 15.0,
    "diagnostic_voltage_V": [3.4, 4.2],
}
_CONCENTRATION = "Negative electrode volume-averaged concentration [mol.m-3]"
_TARGET_EVENT = "Target stored SOC"
_VOLTAGE_EVENT = "Current-mode voltage ceiling"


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
        sin = pybamm_module.sin if symbolic else np.sin
        cos = pybamm_module.cos if symbolic else np.cos
        out = a[0] + (a[1] - a[0]) * tau
        for k in range(1, (len(a) - 2) // 2 + 1):
            out += a[2 * k] * sin(2 * np.pi * k * tau)
            out += a[2 * k + 1] * (cos(2 * np.pi * k * tau) - 1)
        return out
    raise ValueError(f"Unknown fixed grammar: {grammar}")


def applied_command(segment, grammar, tau, vmax, pybamm_module=None):
    raw = _command_value(segment, grammar, tau, pybamm_module)
    if segment["mode"] != "V": return raw
    if pybamm_module is not None and isinstance(raw, pybamm_module.Symbol):
        return pybamm_module.minimum(raw, pybamm_module.Scalar(float(vmax)))
    return np.minimum(raw, float(vmax))

def build_physics(config):
    """Create physical metadata and calibrate the initial and target SOC states.

    The returned context contains only reusable settings/calibration; each new
    candidate starts from the same fresh-cell state. Within a candidate,
    `starting_solution` transfers the complete model state between segments.
    """
    os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    import pybamm

    pybamm.set_logging_level("ERROR")
    pybamm.settings.min_max_mode = "exact"
    settings = dict(PHYSICS_DEFAULTS)
    settings.update(config.get("physics", config))
    g=grammar_config(config)
    settings["upper_voltage_cutoff_V"]=float(g["voltage_max_V"])
    if not np.isfinite(settings["upper_voltage_cutoff_V"]) or settings["upper_voltage_cutoff_V"]<=settings["lower_voltage_cutoff_V"]:
        raise ValueError("Invalid numeric voltage domain")
    settings["max_horizon_s"]=float(g["max_horizon_s"])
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
        pybamm=pybamm, settings=settings, config=copy.deepcopy(config), calibration=calibration, mechanisms=mechanisms,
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
    raw_command = np.asarray(_command_value(segment, grammar, local_t / segment["duration_s"]), dtype=float)
    command = np.asarray(applied_command(segment, grammar, local_t / segment["duration_s"],
                       context.settings["upper_voltage_cutoff_V"]), dtype=float)
    clipping=(raw_command>context.settings["upper_voltage_cutoff_V"]+1e-9) if segment["mode"]=="V" else np.zeros(len(t),bool)
    chunk = {
        "t_s": t, "I_A": current, "V_V": voltage, "soc": soc,
        "concentration_mol_m3": concentration, "command": command, "raw_command": raw_command,
        "voltage_clipped": np.asarray(clipping,dtype=np.int8),
        "is_cv_finish": np.full(len(t),int(segment.get("stage")=="cv_finish"),dtype=np.int8),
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


def evaluate_protocol(protocol, context, candidate_id=""):
    """Simulate one candidate and return (outcome record, full/partial traces)."""
    began = time.perf_counter()
    pybamm = context.pybamm
    grammar = protocol["grammar"]
    validate_protocol(protocol,context.config)
    planned=execution_segments(protocol,context.config)
    prefix_duration=float(sum(s["duration_s"] for s in protocol["segments"]))
    vmax=float(context.settings["upper_voltage_cutoff_V"])
    chunks, step_records = [], []
    previous = None
    status, error, termination = "horizon_exhausted", "", "planned duration exhausted"
    reached = False
    for index, segment in enumerate(planned):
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
                return applied_command(_segment, _grammar, t / _duration, vmax, pybamm)

            target = pybamm.step.CustomTermination(
                _TARGET_EVENT, lambda variables: context.ct - variables[_CONCENTRATION]
            )
            # The voltage cap applies to the applied V-mode command only.
            # In I-mode an explicit solver event prevents the response exceeding
            # Vmax without silently changing the prescribed control mode.
            terminations=[target]
            if segment["mode"]=="I":
                terminations.append(pybamm.step.CustomTermination(
                    _VOLTAGE_EVENT, lambda variables: vmax-variables["Voltage [V]"]))
            constructor = pybamm.step.current if segment["mode"] == "I" else pybamm.step.voltage
            step = constructor(command, duration=duration, period=context.settings["period_s"],
                               termination=terminations, skip_ok=False)
            sim = context.make_simulation(pybamm.Experiment([step]))
            kwargs = {"initial_soc": context.settings["initial_soc"]} if previous is None else {"starting_solution": previous}
            result = sim.solve(calc_esoh=False, **kwargs)
            sol = result.cycles[-1].steps[-1]
            if isinstance(sol, pybamm.EmptySolution):
                raise RuntimeError("Simulator skipped an execution segment.")
            chunk = _extract_chunk(sol, sim, segment, grammar, index, context)
            chunks.append(chunk)
            previous = result
            termination = str(sol.termination)
            observed_duration = float(chunk["t_s"][-1] - chunk["t_s"][0])
            step_records.append({"segment_index": index, "mode": segment["mode"], "stage": segment["stage"],
                                 "planned_duration_s": duration, "observed_duration_s": observed_duration,
                                 "termination": termination})
            reached = bool(_TARGET_EVENT in termination or
                           chunk["concentration_mol_m3"][-1] >= context.ct - 1e-7 * (context.ct - context.c0))
            if reached:
                status = "target_reached"
                break
            if _VOLTAGE_EVENT in termination:
                status = "voltage_ceiling_reached"
                break
            if observed_duration < duration - max(1e-3, 1e-7 * duration):
                status = "physical_event"
                break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            initial_event = "non-positive at initial conditions" in error or "infeasible at initial conditions" in error
            status = ("voltage_ceiling_reached" if _VOLTAGE_EVENT in error and initial_event else
                      "initial_model_event" if initial_event else "numerical_failure")
            termination = error
            # Successful earlier segments are already retained. If PyBaMM has
            # exposed additional partial output from the failed solve, retain it.
            partial = getattr(sim, "solution", None) if sim is not None else None
            if partial is not None:
                try:
                    sol = partial.cycles[-1].steps[-1]
                    chunk = _extract_chunk(sol, sim, segment, grammar, index, context)
                    if len(chunk["t_s"]) and (not chunks or chunk["t_s"][-1] > chunks[-1]["t_s"][-1] + 1e-8):
                        chunks.append(chunk)
                        step_records.append({"segment_index": index, "mode": segment["mode"], "stage": segment["stage"],
                                             "planned_duration_s": float(segment["duration_s"]),
                                             "observed_duration_s": float(chunk["t_s"][-1] - chunk["t_s"][0]),
                                             "termination": "partial output before " + error})
                except Exception:
                    pass
            break

    record = {
        "candidate_id": str(candidate_id), "grammar": grammar, "status": status,
        "completed": reached, "target_reached": reached, "error": error,
        "termination": termination, "segments_planned": len(planned),
        "segments_used": len(chunks), "planned_duration_s": float(sum(s["duration_s"] for s in planned)),
        "exploratory_segments_planned": len(protocol["segments"]),
        "exploratory_duration_planned_s": prefix_duration,
        "finish_voltage_V": float(protocol["finish_voltage_V"]),
        "finish_budget_s": float(planned[-1]["duration_s"]),
        "exploratory_duration_executed_s": float(sum(c["t_s"][-1]-c["t_s"][0] for c in chunks if not c["is_cv_finish"][0])),
        "finish_duration_executed_s": float(sum(c["t_s"][-1]-c["t_s"][0] for c in chunks if c["is_cv_finish"][0])),
        "finish_entered": any(bool(c["is_cv_finish"][0]) for c in chunks),
        "finish_start_time_s": next((float(c["t_s"][0]) for c in chunks if c["is_cv_finish"][0]),np.nan),
        "voltage_ceiling_V": vmax,
        "clipped_voltage_samples": int(sum(c["voltage_clipped"].sum() for c in chunks)),
        "clipped_voltage_duration_sampled_s": float(sum(trapezoid(c["voltage_clipped"].astype(float), c["t_s"]) for c in chunks)),
        "max_raw_voltage_command_V": max((float(c["raw_command"].max()) for c in chunks if c["mode"][0]==1),default=np.nan),
        "max_applied_voltage_command_V": max((float(c["command"].max()) for c in chunks if c["mode"][0]==1),default=np.nan),
        "step_records": step_records,
        "initial_soc": context.settings["initial_soc"], "target_soc": context.settings["target_soc"],
        "t_target_s": np.nan, "time_to_target_s": np.nan, "time_min": np.nan,
        "elapsed_s": 0.0, "final_soc": context.settings["initial_soc"], "progress": 0.0,
        "gross_mAh": np.nan, "peak_mAh": np.nan, "dead_mAh": np.nan,
        "exposure_mAh_min": np.nan, "final_plated_mAh": np.nan,
        "balance_residual_mAh": np.nan, "max_A": np.nan, "min_V": np.nan, "max_V": np.nan,
        "within_diagnostic_window": None, "window_flags": [], "partial_metrics": not reached,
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
        v_observed_max, vmin = float(trace["V_V"].max()), float(trace["V_V"].min())
        imax = float(np.abs(trace["I_A"]).max())
        diagnostic_low, diagnostic_high = context.settings["diagnostic_voltage_V"]
        if imax > context.settings["diagnostic_current_A"] + 1e-5:
            flags.append("current_above_diagnostic_limit")
        if v_observed_max > diagnostic_high + 1e-5:
            flags.append("voltage_above_diagnostic_limit")
        if vmin < diagnostic_low - 1e-5:
            flags.append("voltage_below_diagnostic_limit")
        exposure = sum(trapezoid(np.maximum(c["plated_mAh"], 0), c["t_s"]) / 60 for c in chunks)
        record.update({
            "elapsed_s": elapsed, "final_soc": float(trace["soc"][-1]),
            "progress": float((trace["concentration_mol_m3"][-1] - context.c0) / (context.ct - context.c0)),
            "gross_mAh": gross_offset, "peak_mAh": float(max(0, q.max())),
            "dead_mAh": float(max(0, d[-1] - d[0])), "exposure_mAh_min": float(exposure),
            "final_plated_mAh": float(q[-1]),
            "balance_residual_mAh": float(net_offset - (q[-1] + d[-1] - q[0] - d[0])),
            "max_A": imax, "min_V": vmin, "max_V": v_observed_max,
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
        # A tolerance violation indicates inconsistent cap tracking, not a success.
        if vmax+1e-5 < float(trace["V_V"].max()):
            record.update(status="voltage_ceiling_violation", termination="response exceeded Vmax",
                          completed=False,target_reached=False,partial_metrics=True)
            reached=False
        if reached:
            record.update(t_target_s=elapsed, time_to_target_s=elapsed, time_min=elapsed / 60)
        if "negative_surface_potential_V" in trace:
            record["min_negative_surface_potential_V"] = float(trace["negative_surface_potential_V"].min())
        if "sei_capacity_loss_Ah" in trace:
            record["delta_sei_capacity_loss_mAh"] = float(1000 * (trace["sei_capacity_loss_Ah"][-1] - trace["sei_capacity_loss_Ah"][0]))
    record["wall_s"] = float(time.perf_counter() - began)
    return record, trace
