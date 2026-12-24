"""Extract this notebook's embedded modules and run its meaningful checks.

Usage from a local checkout: python validation/run_checks.py [--real]
The --real option also runs physical DFN/current-voltage checks. No network
publication is performed; exporter tests use an in-memory repository fixture.
"""
from pathlib import Path
import argparse
import json
import os
import runpy
import sys
import tempfile
import unittest

parser = argparse.ArgumentParser()
parser.add_argument("--real", action="store_true", help="Include physical DFN and mixed-grammar smoke checks")
args = parser.parse_args()
os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
here = Path(__file__).resolve().parent
notebook_path = here.parent / "Exploratiory" / "Active_Hypothesis_GA_DKL.ipynb"
notebook = json.loads(notebook_path.read_text())
with tempfile.TemporaryDirectory(prefix="active_hypothesis_checks_") as folder:
    modules = Path(folder)
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else cell.get("source", "")
        if cell.get("cell_type") == "code" and source.startswith("%%writefile "):
            line, body = source.split("\n", 1)
            name = line.rsplit("/", 1)[-1]
            if name.startswith("ah_") and name.endswith(".py"):
                (modules/name).write_text(body)
    sys.path.insert(0, str(modules))
    suite = unittest.defaultTestLoader.discover(str(here/"tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    sys.argv = ["test_physics_features.py"] + (["--real", "--mixed"] if args.real else [])
    runpy.run_path(str(here/"tests/test_physics_features.py"), run_name="__main__")
print("All requested checks passed.")
