"""Verify the recovery notebook's setup against a local copy of its checkpoint.

This runs notebook cells only through configuration. It performs no simulation,
search or remote write. Supply an untouched local copy of the pinned checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--notebook", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()
nb = nbformat.read(args.notebook, as_version=4)
started = time.perf_counter()
with tempfile.TemporaryDirectory(prefix="recovery_notebook_setup_") as folder:
    target = Path(folder) / "checkpoint_copy"
    shutil.copytree(args.checkpoint, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    original_evaluations = (target / "evaluations.jsonl").read_bytes()
    original_plans = (target / "planned_experiments.jsonl").read_bytes()
    old_config = json.loads((target / "config.json").read_text())
    shell = InteractiveShell.instance()
    executed = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        if cell.get("id") == "execution":
            break
        code = cell.source
        if cell.get("id") == "settings":
            code += ('\nINSTALL_DEPENDENCIES = False\nGITHUB_MODE = "off"\n'
                     'RUN_PROFILE = "LIGHT"\nRESUME_RUN_DIR = ' + repr(str(target)) + '\n')
        with capture_output(stdout=True, stderr=True, display=True):
            result = shell.run_cell(code, store_history=False, silent=False)
        error = result.error_before_exec or result.error_in_exec
        if error:
            raise error
        executed.append(cell.get("id"))
    values = shell.user_ns
    from ah_run import _science_signature
    config = values["CONFIG"]
    assert config["profile"] == "FULL"
    assert _science_signature(config) == _science_signature(old_config)
    assert config["search"]["rounds"] == 80
    assert config["search"]["initial_size"] == 32
    assert (target / "evaluations.jsonl").read_bytes() == original_evaluations
    assert (target / "planned_experiments.jsonl").read_bytes() == original_plans
    hashes = json.loads((target / "source_hashes.json").read_text())
    assert hashes == nb.metadata.active_hypothesis_discovery.source_sha256
    assert values["repair_receipt"]["status"] == "completed"
    report = {"status": "passed", "scope": "Recovery notebook setup through configuration only",
              "notebook": args.notebook.name,
              "notebook_sha256": hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
              "executed_cell_ids": executed, "executed_code_cells": len(executed),
              "loaded_saved_full_settings": True, "scientific_signature_preserved": True,
              "evaluations_unchanged": True, "plans_unchanged": True,
              "observations_preserved": len(original_evaluations.splitlines()),
              "source_sha256": hashes, "migration_status": values["repair_receipt"]["status"],
              "new_simulations": 0, "remote_writes": False,
              "wall_seconds": time.perf_counter() - started}
args.report.parent.mkdir(parents=True, exist_ok=True)
args.report.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ["status", "executed_code_cells", "observations_preserved", "wall_seconds"]}))
