"""Create a clearly SYNTHETIC native-schema archive for integration tests.

No PyBaMM code is imported or executed. These fabricated electrical traces and
endpoints test joins, caching, censoring, and analysis plumbing only. They are
not battery simulations and must never be reported as scientific results.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


FAMILIES = ("hold", "ramp", "lagrange", "fourier")
METHODS = ("Random", "GA", "DKL-GA")


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(_clean(value), indent=2, sort_keys=True) + "\n")


def _jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(_clean(r), sort_keys=True) + "\n" for r in rows))


def _coeff(family, value, change=0.0):
    if family == "hold":
        return [float(value)]
    if family == "ramp":
        return [float(value), float(value + change)]
    if family == "lagrange":
        return (value + change * (1 - np.cos(np.arange(4) * np.pi / 3)) / 2).tolist()
    return [float(value), float(value + change), .12 * change, -.08 * change, .03 * change, 0.0]


def _value(segment, family, x):
    c = segment["coeff"]
    if family == "hold":
        return np.zeros_like(x) + c[0]
    if family == "ramp":
        return c[0] + (c[1] - c[0]) * x
    if family == "lagrange":
        nodes = (1 - np.cos(np.arange(len(c)) * np.pi / (len(c) - 1))) / 2
        result = np.zeros_like(x)
        for j, cj in enumerate(c):
            basis = np.ones_like(x)
            for k in range(len(c)):
                if k != j:
                    basis *= (x - nodes[k]) / (nodes[j] - nodes[k])
            result += cj * basis
        return result
    result = c[0] + (c[1] - c[0]) * x
    for k in range(1, (len(c) - 2) // 2 + 1):
        result += c[2*k] * np.sin(2*np.pi*k*x) + c[2*k+1] * (np.cos(2*np.pi*k*x)-1)
    return result


def _physical_key(protocol):
    family = protocol["grammar"]
    segments = []
    for s in protocol["segments"]:
        c = list(map(float, s["coeff"]))
        const = family == "hold" or (family in ("ramp", "lagrange") and all(x == c[0] for x in c)) or (
            family == "fourier" and c[0] == c[1] and all(x == 0 for x in c[2:]))
        segments.append([s["mode"], float(s["duration_s"]), "constant" if const else family, [c[0]] if const else c])
    return hashlib.sha256(json.dumps(segments, separators=(",", ":")).encode()).hexdigest()


def _fake_evaluate(protocol, cid, complete=True):
    """An analytical fixture, deliberately not an electrochemical model."""
    pieces = []
    offset = 0.0
    for j, s in enumerate(protocol["segments"]):
        x = np.linspace(0, 1, 21)
        t = offset + x * s["duration_s"]
        command = _value(s, protocol["grammar"], x)
        if s["mode"] == "I":
            current = command.copy()
            voltage = 3.72 + .02 * np.abs(current) + .12 * x + .025 * j
        else:
            voltage = command.copy()
            current = -(1.0 + 25 * np.maximum(voltage-3.7, 0)) * (1-.35*x)
        pieces.append(dict(t_s=t, I_A=current, V_V=voltage, command=command,
                           mode=np.full(len(x), int(s["mode"] == "V"), dtype=np.int8),
                           segment_index=np.full(len(x), j, dtype=np.int16)))
        offset = t[-1]
    tr = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    t = tr["t_s"]
    if not complete:
        keep = np.arange(len(t)) < max(3, int(.6 * len(t)))
        tr = {key: arr[keep] for key, arr in tr.items()}
        t = tr["t_s"]
    tr["soc"] = .2 + .6 * t / offset
    tr["concentration_mol_m3"] = 10000 + 10000 * (tr["soc"]-.2)/.6
    rate = .0005 + .04 * np.maximum(tr["V_V"]-3.8, 0)**2 + .0001 * tr["I_A"]**2
    dt = np.diff(t)
    increments = dt * (rate[1:]+rate[:-1]) / 2
    increments[tr["segment_index"][1:] != tr["segment_index"][:-1]] = 0
    gross = np.r_[0., np.cumsum(increments)]
    tr.update(gross_rate_mAh_s=rate, net_rate_mAh_s=rate,
              gross_mAh=gross, net_plating_mAh=gross,
              plated_mAh=.8*gross, dead_mAh=.2*gross,
              local_plating_peak_mol_m3=100*gross)
    trap = getattr(np, "trapezoid", np.trapz)
    elapsed = float(t[-1]-t[0])
    rec = dict(candidate_id=cid, grammar=protocol["grammar"],
               status="target_reached" if complete else "horizon_exhausted",
               completed=complete, target_reached=complete, error="", termination="SYNTHETIC FIXTURE",
               initial_soc=.2, target_soc=.8, segments_planned=len(pieces),
               segments_used=int(tr["segment_index"].max()+1),
               planned_duration_s=offset, t_target_s=elapsed if complete else None,
               time_to_target_s=elapsed if complete else None, time_min=elapsed/60 if complete else None,
               elapsed_s=elapsed, final_soc=float(tr["soc"][-1]), progress=float((tr["soc"][-1]-.2)/.6),
               gross_mAh=float(gross[-1]), peak_mAh=float(.8*gross[-1]), dead_mAh=float(.2*gross[-1]),
               exposure_mAh_min=float(trap(tr["plated_mAh"], t)/60), final_plated_mAh=float(.8*gross[-1]),
               balance_residual_mAh=0.0, max_A=float(np.abs(tr["I_A"]).max()),
               min_V=float(tr["V_V"].min()), max_V=float(tr["V_V"].max()),
               within_diagnostic_window=bool(np.abs(tr["I_A"]).max() <= 15 and tr["V_V"].min() >= 3.4 and tr["V_V"].max() <= 4.2),
               partial_metrics=not complete, model_profile="SYNTHETIC_NOT_PYBAMM",
               physical_program_key=_physical_key(protocol), cache_hit=False, actual_simulation=True,
               protocol=copy.deepcopy(protocol), trace_path=f"traces/{cid}.npz", wall_s=0.0)
    return rec, tr


def make_fixture(destination, per_family=6, seeds=(11, 22, 33), status="completed"):
    """Return a complete native-schema run directory; never modifies real data."""
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    (root / "traces").mkdir()
    config = dict(schema_version="1.0", notebook_version="fixture", run_id=root.name,
                  profile="SYNTHETIC_TEST_ONLY", fixture=True,
                  physics=dict(initial_soc=.2, target_soc=.8, temperature_K=298.15,
                               model="SYNTHETIC_NOT_PYBAMM", parameter_set="none",
                               mesh_points=0, period_s=5., diagnostic_current_A=15., diagnostic_voltage_V=[3.4,4.2]),
                  grammar=dict(lagrange_degree=3, fourier_harmonics=2, current_bounds_A=[-15,0], voltage_bounds_V=[3.4,4.2]),
                  grammars=list(FAMILIES), methods=list(METHODS), seeds=list(seeds))
    _json(root / "config.json", config)
    _json(root / "environment.json", {"fixture": True, "warning": "Fabricated test data; not scientific results."})
    records, protocols, proposals, histories, cache = [], [], [], [], {}

    def add(record, trace, protocol):
        key = record["physical_program_key"]
        if key in cache:
            parent_record, parent_trace = cache[key]
            identity = {k: record[k] for k in ("candidate_id", "grammar", "method", "seed", "generation", "protocol", "trace_path")}
            record = {**copy.deepcopy(parent_record), **identity, "cache_hit":True,
                      "actual_simulation":False, "cached_from":parent_record["candidate_id"]}
            trace = copy.deepcopy(parent_trace)
        else:
            cache[key] = (copy.deepcopy(record), copy.deepcopy(trace))
        records.append(record)
        protocols.append(dict(candidate_id=record["candidate_id"], protocol=protocol))
        np.savez_compressed(root / record["trace_path"], **trace)
        return record

    for seed in seeds:
        initials = []
        for j in range(2):
            p = dict(grammar="hold", segments=[dict(mode="I",duration_s=900+60*j,coeff=[-3.-j])])
            cid = f"shared_seed{seed}_initial{j:03d}"
            r,tr = _fake_evaluate(p,cid)
            r.update(method="initial",seed=seed,generation=0,selection_reason="shared_initial",sourceStage="initial")
            initials.append(add(r,tr,p))
        for family in FAMILIES:
            for method in METHODS:
                for r in initials:
                    p = copy.deepcopy(r["protocol"]);p["grammar"] = family
                    for s in p["segments"]:
                        s["coeff"] = _coeff(family,s["coeff"][0])
                    histories.append({**r,"grammar":family,"method":method,"protocol":p,"evaluation_reused":True})
            rng = np.random.default_rng(seed + 1000*FAMILIES.index(family))
            for j in range(per_family):
                method = METHODS[j % len(METHODS)]
                cid = f"{family}_{method}_{seed}_g001_p{j:03d}"
                p = dict(grammar=family,segments=[
                    dict(mode="I",duration_s=float(rng.uniform(120,600)),coeff=_coeff(family,-rng.uniform(2,9),rng.uniform(-1,1))),
                    dict(mode="V",duration_s=float(rng.uniform(120,600)),coeff=_coeff(family,rng.uniform(3.8,4.08),rng.uniform(-.04,.04))),
                    dict(mode="I",duration_s=float(rng.uniform(120,600)),coeff=_coeff(family,-rng.uniform(2,9),rng.uniform(-1,1)))])
                r,tr = _fake_evaluate(p,cid,complete=(j != per_family-1))
                r.update(method=method,seed=seed,generation=1,selection_reason="evolutionary_offspring",
                         parents=[initials[0]["candidate_id"]],operator="levels",approximation_rmse=0.)
                r=add(r,tr,p);histories.append(r)
                proposals.append({**{k:r[k] for k in ("candidate_id","grammar","method","seed","generation","parents","operator","protocol")},
                                  "selected":True,"selection_reason":r["selection_reason"],"duration_bounds_applied":False,"approximation_rmse":0.})
    _jsonl(root / "evaluations.jsonl", records)
    _jsonl(root / "protocols.jsonl", protocols)
    _jsonl(root / "proposals.jsonl", proposals)
    csv_rows=[]
    for r in histories:
        csv_rows.append({k:json.dumps(_clean(v)) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    pd.DataFrame(csv_rows).to_csv(root / "campaign_history.csv",index=False)
    _json(root / "mechanisms.json", {"fixture":True,"warning":"All data fabricated for integration tests."})
    (root / "README.md").write_text("# SYNTHETIC TEST FIXTURE\n\nNo PyBaMM simulations were run. These are fabricated integration-test data.\n")
    artifacts=[]
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data=path.read_bytes()
            artifacts.append(dict(path=path.relative_to(root).as_posix(),bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    _json(root / "manifest.json",dict(schema_version=1,run_id=root.name,status=status,fixture=True,
                                      created_utc="2000-01-01T00:00:00+00:00",updated_utc="2000-01-01T00:00:00+00:00",
                                      evaluation_records=len(records),logical_campaign_records=len(histories),
                                      actual_candidate_simulator_calls=sum(r["actual_simulation"] for r in records),
                                      artifacts=artifacts,total_artifact_bytes=sum(a["bytes"] for a in artifacts)))
    return root


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination")
    args=parser.parse_args()
    print(make_fixture(args.destination))
