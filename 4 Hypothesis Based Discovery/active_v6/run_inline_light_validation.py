"""Validate the actual visible notebook cells in an isolated IPython namespace.

This development runner uses no ah_* imports. GitHub transport is tested
separately; all physics, inference, GA, DKL, and reporting here are real.
"""
import os
os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import ast
import builtins
import hashlib
import json
from pathlib import Path
import sys
import time

import nbformat
from IPython.core.interactiveshell import InteractiveShell

root = Path(__file__).resolve().parent
notebook_name = "Active_Hypothesis_GA_DKL_v6.ipynb"
project = root if (root / notebook_name).is_file() else root.parent
validation = project / "validation_v6" / "inline_notebook"
validation.mkdir(parents=True, exist_ok=True)
notebook_path = project / notebook_name
notebook_bytes = notebook_path.read_bytes()
notebook = nbformat.reads(notebook_bytes.decode("utf-8"), as_version=4)
nbformat.validate(notebook)
cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
implementation = [cell for cell in cells if cell.source.startswith("# V6 implementation: ")]
for index, cell in enumerate(cells):
    compile(cell.source, "notebook_cell_" + str(index), "exec")
    for node in ast.walk(ast.parse(cell.source)):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("ah_"), ast.dump(node)
        if isinstance(node, ast.Import):
            assert all(not name.name.startswith("ah_") for name in node.names)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"exec", "eval", "compile"}, ast.dump(node)
assert all(not cell.metadata.get("collapsed") for cell in cells)
assert all(not cell.metadata.get("jupyter", {}).get("source_hidden") for cell in cells)
assert "_EMBEDDED_SOURCE" not in notebook_bytes.decode("utf-8")
assert not any(name.startswith("ah_") for name in sys.modules)

# Forbid all custom-project imports even if an accidental local path exists.
real_import = builtins.__import__
blocked_import_attempts = []
def no_project_import(name, *args, **kwargs):
    if name.split(".")[0].startswith("ah_"):
        blocked_import_attempts.append(name)
        raise AssertionError("The notebook tried a custom-project import: " + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = no_project_import

shell = InteractiveShell.instance()
for index, cell in enumerate(implementation):
    outcome = shell.run_cell(cell.source, store_history=True, silent=False)
    if not outcome.success:
        raise outcome.error_in_exec or outcome.error_before_exec
    print("CELL_OK", index + 1, cell.source.splitlines()[0], flush=True)
ns = shell.user_ns
notebook_code = ns["capture_notebook_code"]()
assert notebook_code == "\n\n".join(cell.source.strip() + "\n" for cell in implementation)
assert not blocked_import_attempts
assert not any(name.startswith("ah_") for name in sys.modules)

profile_checks = {}
for profile in ("LIGHT", "MEDIUM", "FULL", "HEAVY"):
    config = ns["make_config"](profile, run_id="inline_configuration_check")
    ns["validate_config"](config)
    profile_checks[profile] = ns["budget_summary"](config)

run_dir = validation / "physical_light"
cfg = ns["make_config"]("LIGHT", run_id=run_dir.name)
cfg["github"]["mode"] = "off"
cfg["resolved_budget"] = ns["budget_summary"](cfg)
started = time.perf_counter()
checks = {
    "algebra": ns["algebra_checks"](cfg, repetitions=2),
    "inference": ns["inference_checks"](cfg),
    "parameters": ns["parameter_learning_checks"](cfg),
}
ns["save_json"](validation / "mechanism_checks.json", checks)
physical = ns["physical_checks"](cfg, validation)
result = ns["execute_study"](cfg, run_dir, notebook_code=notebook_code)
assert not blocked_import_attempts
assert not any(name.startswith("ah_") for name in sys.modules)
assert (run_dir / "source_code" / "ah_notebook.py").read_text() == notebook_code
receipt = {
    "scope": "Actual ordinary notebook cells in IPython; complete real LIGHT; ah_* imports blocked; GitHub transport disabled and tested separately",
    "notebook_sha256": hashlib.sha256(notebook_bytes).hexdigest(),
    "total_cells": len(notebook.cells),
    "code_cells": len(cells),
    "implementation_cells": len(implementation),
    "all_source_visible": True,
    "custom_module_imports": blocked_import_attempts,
    "profile_checks": profile_checks,
    "manifest": result["manifest"],
    "summary": result["summary"],
    "wall_seconds_including_preflight": time.perf_counter() - started,
    "physical_preflight": physical,
    "figure_count": len(list(run_dir.rglob("*.png"))),
    "source_hashes": json.loads((run_dir / "source_hashes.json").read_text()),
}
ns["save_json"](validation / "physical_light_check.json", receipt)
print("INLINE_VALIDATION_COMPLETE", json.dumps({
    key: receipt[key] for key in (
        "wall_seconds_including_preflight", "figure_count", "total_cells",
        "code_cells", "implementation_cells", "custom_module_imports")}), flush=True)
