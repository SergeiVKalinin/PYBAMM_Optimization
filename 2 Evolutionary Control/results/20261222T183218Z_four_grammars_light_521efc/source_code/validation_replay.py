"""Replay the original targeted physical checks; this is not an optimization run.

Requires the existing physics.py module and the notebook's pinned dependencies.
The protocol genotypes and physical configurations are embedded below, so this
script does not depend on another data file. Keep physics.py importable beside
this script or on PYTHONPATH.

Examples:
    python validation_replay.py --profile light
    python validation_replay.py --profile full
    python validation_replay.py --profile both --output-dir replay_results

The original evidence files are not overwritten. Each requested profile writes
validation_replay_<profile>.json under --output-dir (default current directory).
"""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pybamm
from physics import build_physics, evaluate_protocol

VALIDATION = json.loads(r'''
{
  "schema_version": 1,
  "purpose": "Exact protocol genotypes from the already executed physical validation scripts; not search winners or a campaign.",
  "pybamm_version": "26.3.0",
  "current_convention": "PyBaMM: negative current charges the cell.",
  "fourier_convention": "coeff=[a0,a1,b1,c1,...]; a0+(a1-a0)*tau + sum b_k*sin(2*pi*k*tau)+c_k*(cos(2*pi*k*tau)-1).",
  "lagrange_convention": "coeff are nodal values at Chebyshev-Lobatto nodes on [0,1].",
  "protocols": {
    "hold_mixed": {
      "grammar": "hold",
      "segments": [
        {
          "mode": "I",
          "duration_s": 1800,
          "coeff": [
            -3
          ]
        },
        {
          "mode": "V",
          "duration_s": 9000,
          "coeff": [
            4.1
          ]
        }
      ]
    },
    "ramp_mixed": {
      "grammar": "ramp",
      "segments": [
        {
          "mode": "I",
          "duration_s": 600,
          "coeff": [
            -3,
            -4
          ]
        },
        {
          "mode": "V",
          "duration_s": 9000,
          "coeff": [
            3.95,
            4.2
          ]
        }
      ]
    },
    "lagrange_mixed": {
      "grammar": "lagrange",
      "segments": [
        {
          "mode": "I",
          "duration_s": 600,
          "coeff": [
            -3,
            -2,
            -4,
            -3
          ]
        },
        {
          "mode": "V",
          "duration_s": 9000,
          "coeff": [
            3.95,
            4.0,
            4.15,
            4.2
          ]
        }
      ]
    },
    "fourier_mixed": {
      "grammar": "fourier",
      "segments": [
        {
          "mode": "I",
          "duration_s": 600,
          "coeff": [
            -3,
            -4,
            0.4,
            0.1
          ]
        },
        {
          "mode": "V",
          "duration_s": 9000,
          "coeff": [
            3.95,
            4.2,
            0.01,
            0.005
          ]
        }
      ]
    },
    "whole_current": {
      "grammar": "hold",
      "segments": [
        {
          "mode": "I",
          "duration_s": 10800,
          "coeff": [
            -3
          ]
        }
      ]
    },
    "split_current": {
      "grammar": "hold",
      "segments": [
        {
          "mode": "I",
          "duration_s": 600,
          "coeff": [
            -3
          ]
        },
        {
          "mode": "I",
          "duration_s": 10200,
          "coeff": [
            -3
          ]
        }
      ]
    },
    "incomplete": {
      "grammar": "hold",
      "segments": [
        {
          "mode": "I",
          "duration_s": 60,
          "coeff": [
            -1
          ]
        }
      ]
    },
    "partial_failure": {
      "grammar": "hold",
      "segments": [
        {
          "mode": "I",
          "duration_s": 600,
          "coeff": [
            -3
          ]
        },
        {
          "mode": "V",
          "duration_s": 9000,
          "coeff": [
            5.0
          ]
        }
      ]
    }
  },
  "runs": {
    "light": {
      "protocol_names": [
        "hold_mixed",
        "ramp_mixed",
        "lagrange_mixed",
        "fourier_mixed",
        "whole_current",
        "split_current",
        "incomplete",
        "partial_failure"
      ],
      "physics": {
        "model": "DFN",
        "parameter_set": "OKane2022",
        "initial_soc": 0.2,
        "target_soc": 0.8,
        "temperature_K": 298.15,
        "period_s": 5.0,
        "rtol": 1e-06,
        "atol": 1e-08,
        "mesh_points": 12,
        "upper_voltage_cutoff_V": 4.21,
        "lower_voltage_cutoff_V": 2.5,
        "diagnostic_current_A": 15.0,
        "diagnostic_voltage_V": [
          3.4,
          4.2
        ]
      },
      "source_result_file": "physics_validation.json",
      "candidate_simulator_calls": 8,
      "calibration_simulator_calls": 2
    },
    "full": {
      "protocol_names": [
        "hold_mixed",
        "ramp_mixed",
        "lagrange_mixed",
        "fourier_mixed"
      ],
      "physics": {
        "model": "DFN",
        "parameter_set": "OKane2022",
        "initial_soc": 0.2,
        "target_soc": 0.8,
        "temperature_K": 298.15,
        "period_s": 2.0,
        "rtol": 1e-06,
        "atol": 1e-08,
        "mesh_points": 20,
        "upper_voltage_cutoff_V": 4.21,
        "lower_voltage_cutoff_V": 2.5,
        "diagnostic_current_A": 15.0,
        "diagnostic_voltage_V": [
          3.4,
          4.2
        ]
      },
      "source_result_file": "physics_validation_full.json",
      "candidate_simulator_calls": 4,
      "calibration_simulator_calls": 2
    }
  }
}
''')


def plain(value):
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_profile(profile):
    spec = VALIDATION["runs"][profile]
    context = build_physics({"physics": dict(spec["physics"])})
    records, checks = {}, {}
    mixed_names = set(VALIDATION["runs"]["full"]["protocol_names"])
    for name in spec["protocol_names"]:
        protocol = VALIDATION["protocols"][name]
        record, trace = evaluate_protocol(protocol, context, name + "_" + profile + "_replay")
        records[name] = record
        check = {"status": record["status"], "target_reached": record["target_reached"]}
        if name in mixed_names:
            assert record["target_reached"], (name, record)
            assert abs(record["final_soc"] - context.settings["target_soc"]) < 1e-6, (name, record)
            assert record["segments_used"] == 2, (name, record)
            assert record["max_soc_boundary_jump"] < 1e-6, (name, record)
            assert record["max_plated_boundary_jump_mAh"] < 1e-5, (name, record)
            assert record["max_current_command_error_A"] < 1e-5, (name, record)
            assert record["max_voltage_command_error_V"] < 1e-5, (name, record)
            current_control = trace["mode"] == 0
            assert np.all(trace["I_A"][current_control] < 0), (name, record)
            check.update(
                target_error=float(abs(record["final_soc"] - context.settings["target_soc"])),
                current_control_negative_A=True,
                current_command_error_A=record["max_current_command_error_A"],
                voltage_command_error_V=record["max_voltage_command_error_V"],
                soc_boundary_jump=record["max_soc_boundary_jump"],
                plated_boundary_jump_mAh=record["max_plated_boundary_jump_mAh"],
                dead_boundary_jump_mAh=record["max_dead_boundary_jump_mAh"],
            )
            if profile == "full":
                assert abs(record["balance_residual_mAh"]) / max(record["gross_mAh"], 1e-12) < .01, (name, record)
        if name == "incomplete":
            assert not record["target_reached"] and np.isnan(record["time_to_target_s"])
            assert record["elapsed_s"] >= 59.999
        if name == "partial_failure":
            assert not record["target_reached"] and record["elapsed_s"] >= 600
            assert len(trace["t_s"]) > 2
        checks[name] = check
        print(profile, name, {key: record.get(key) for key in
              ("status", "time_min", "gross_mAh", "balance_residual_mAh", "final_soc", "wall_s")}, flush=True)
    if profile == "light":
        assert abs(records["whole_current"]["time_to_target_s"] - records["split_current"]["time_to_target_s"]) < .1
        assert abs(records["whole_current"]["gross_mAh"] - records["split_current"]["gross_mAh"]) < .02
    return {
        "purpose": "Replay of targeted physical validation; not an optimization campaign",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "pybamm_version": pybamm.__version__,
        "physics": context.settings,
        "calibration": context.calibration,
        "protocols": {name: VALIDATION["protocols"][name] for name in spec["protocol_names"]},
        "records": records,
        "checks": checks,
        "candidate_simulator_calls": len(records),
        "calibration_simulator_calls": 2,
        "passed": True,
    }


def compare_resolutions(light, full):
    fields = ("time_to_target_s", "time_min", "gross_mAh", "peak_mAh", "dead_mAh",
              "exposure_mAh_min", "balance_residual_mAh")
    comparisons = {}
    for name, full_record in full["records"].items():
        light_record = light["records"][name]
        comparisons[name] = {}
        for field in fields:
            lv, fv = float(light_record[field]), float(full_record[field])
            comparisons[name][field] = {
                "light": lv, "full": fv, "full_minus_light": fv - lv,
                "relative_change": (fv - lv) / abs(lv) if abs(lv) > 1e-15 else None,
            }
        comparisons[name]["balance_residual_relative_to_gross"] = {
            "light": abs(light_record["balance_residual_mAh"]) / max(abs(light_record["gross_mAh"]), 1e-12),
            "full": abs(full_record["balance_residual_mAh"]) / max(abs(full_record["gross_mAh"]), 1e-12),
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("light", "full", "both"), default="light")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if pybamm.__version__ != VALIDATION["pybamm_version"]:
        raise RuntimeError(f"Original checks used PyBaMM {VALIDATION['pybamm_version']}; found {pybamm.__version__}.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profiles = ("light", "full") if args.profile == "both" else (args.profile,)
    results = {}
    for profile in profiles:
        result = run_profile(profile)
        results[profile] = result
        if profile == "full" and "light" in results:
            result["resolution_deltas"] = compare_resolutions(results["light"], result)
        target = args.output_dir / f"validation_replay_{profile}.json"
        target.write_text(json.dumps(plain(result), indent=2, allow_nan=False) + "\n")
        print("Passed and saved:", target, flush=True)


if __name__ == "__main__":
    main()
