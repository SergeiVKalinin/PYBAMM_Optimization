"""Execute the actual visible V7 notebook definitions in a local CPU validation.

This external test harness acts as a notebook kernel. No dynamic source loader
is present in the delivered notebook. Only GitHub transport is disabled here;
all LIGHT scientific, search, physics and experiment-count settings are intact.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "Active_Hypothesis_GA_DKL_v7.ipynb"
NOTEBOOK_BYTES = PATH.read_bytes()
NOTEBOOK = json.loads(NOTEBOOK_BYTES)
CELLS = ["".join(cell["source"]) for cell in NOTEBOOK["cells"]
         if cell["cell_type"] == "code" and "".join(cell["source"]).startswith("# V7 implementation: ")]
MODULE = ModuleType("_v7_visible_notebook_validation")
sys.modules[MODULE.__name__] = MODULE
NAMESPACE = MODULE.__dict__
for cell in CELLS:
    exec(compile(cell, cell.splitlines()[0], "exec"), NAMESPACE)
NAMESPACE["get_ipython"] = lambda: SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=["", *CELLS]))
SOURCE = NAMESPACE["capture_notebook_code"]()
RUN = ROOT / "validation_v7" / "physical_light"
CONFIG = NAMESPACE["make_config"]("LIGHT", run_id="v7_inline_light_validation")
CONFIG["github"]["mode"] = "off"
NAMESPACE["validate_config"](CONFIG)
START = time.perf_counter()
checks = {"algebra": NAMESPACE["algebra_checks"](CONFIG, repetitions=2),
          "inference": NAMESPACE["inference_checks"](CONFIG),
          "functional_parameters": NAMESPACE["parameter_learning_checks"](CONFIG),
          "joint_information": NAMESPACE["joint_information_checks"](CONFIG)}
NAMESPACE["prepare_run"](CONFIG, RUN, notebook_code=SOURCE)
physical = NAMESPACE["physical_checks"](CONFIG, RUN / "validation")
NAMESPACE["save_json"](RUN / "validation" / "preflight_checks.json", checks)
RESULT = NAMESPACE["execute_study"](CONFIG, RUN, notebook_code=SOURCE)
records = RESULT["records"]
selected = [row for row in records if row.get("stage") == "active"]
physical_records = [row for row in records if row.get("actual_simulation")]
decomposition_error = max(abs(row["acquisition"] - row["predicted_validity"] *
    (row["expected_design_information_nats"] + CONFIG["search"]["parameter_information_weight"] *
     row["expected_parameter_information_nats"])) for row in selected)
assert RESULT["manifest"]["status"] == "completed"
assert len(selected) == 32
assert len(physical_records) == 64
assert decomposition_error < 1e-10
assert all(np.isfinite(row["expected_parameter_information_nats"]) for row in selected)
assert any(row["expected_parameter_information_nats"] > 0 for row in selected)
assert (RUN / "functional_parameter_phase_summary.csv").exists()
assert (RUN / "figures" / "parameters" / "prior_initial_final.png").exists()
assert (RUN / "figures" / "progress_acquisition_decomposition.png").exists()
integrity = NAMESPACE["verify_integrity"](RUN)
summary = {"validation_role": "Full LIGHT scientific profile from the visible notebook cells; GitHub transport off only for this local validation",
           "status": RESULT["manifest"]["status"],
           "completion_reason": RESULT["manifest"].get("completion_reason"),
           "wall_seconds_including_preflight": time.perf_counter() - START,
           "scientific_wall_seconds": RESULT["manifest"].get("wall_seconds"),
           "notebook_sha256": hashlib.sha256(NOTEBOOK_BYTES).hexdigest(),
           "visible_implementation_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
           "visible_implementation_cells": len(CELLS),
           "physical_attempts": len(physical_records), "adaptive_attempts": len(selected),
           "eligible_physical_outcomes": sum(bool(row.get("eligible_damage")) for row in physical_records),
           "adaptive_positive_parameter_information": sum(row["expected_parameter_information_nats"] > 0 for row in selected),
           "maximum_acquisition_decomposition_error": decomposition_error,
           "selected_readout_times_s": sorted({row["observation_time_s"] for row in selected}),
           "transport_note": "Local end-to-end test; network publication and recovery additionally exercised by GitHub transport regression fixtures",
           "preflight_checks": checks, "physical_preflight": physical,
           "integrity_check": integrity}
NAMESPACE["save_json"](ROOT / "validation_v7" / "inline_light_validation.json", summary)
print(json.dumps(summary, indent=2, default=str), flush=True)
