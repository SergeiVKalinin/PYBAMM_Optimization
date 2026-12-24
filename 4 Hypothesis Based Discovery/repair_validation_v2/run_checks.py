"""Run the offline checks against source embedded in the published v2 notebook.

From the repository checkout:
    python "4 Hypothesis Based Discovery/repair_validation_v2/run_checks.py"

Use the notebook's installed environment, plus pytest. For a fresh environment:
    python -m pip install "numpy>=2,<3" "scipy>=1.13,<2" "torch>=2.2,<3" "pytest>=8,<10"

The checks include two targeted FULL-resolution PyBaMM probes, synthetic inference
checks, durable-plan resume, source-migration preservation, and mocked GitHub transport.
They do not run a full campaign or publish to GitHub.
Only the standard library is imported before the dependency check and extraction.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = HERE.parent / "Active_Hypothesis_GA_DKL_v2.ipynb"
DEPENDENCIES = ("numpy", "scipy", "torch", "pytest", "pybamm", "pandas", "matplotlib")
REQUIRED_MODULES = {
    "ah_actions.py", "ah_features.py", "ah_grammar.py", "ah_physics.py",
    "ah_hypotheses.py", "ah_search.py", "ah_reporting.py", "ah_github.py", "ah_run.py", "ah_recovery.py",
}
INSTALL = ('python -m pip install "numpy>=2,<3" "scipy>=1.13,<2" '
           '"torch>=2.2,<3" "pytest>=8,<10" "pybamm==26.3.0" "pandas>=2,<4" "matplotlib>=3.8,<4"')


def extract_modules(notebook_path: Path, destination: Path) -> dict[str, str]:
    """Extract only the notebook's declared writefile modules, without executing cells."""
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    if notebook.get("nbformat") != 4:
        raise ValueError("Expected a version-4 Jupyter notebook")
    expected = notebook.get("metadata", {}).get("active_hypothesis_discovery", {}).get("source_sha256", {})
    destination.mkdir(parents=True, exist_ok=True)
    found = {}
    for entry in notebook.get("cells", []):
        if entry.get("cell_type") != "code":
            continue
        source = entry.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        first, separator, body = source.partition("\n")
        match = re.fullmatch(r"%%writefile\s+\{SOURCE_DIR\}/(ah_[A-Za-z0-9_]+\.py)\s*", first)
        if not match:
            continue
        name = match.group(1)
        if not separator or name in found:
            raise ValueError(f"Empty or duplicate embedded module: {name}")
        ast.parse(body, filename=name)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if name in expected and expected[name] != digest:
            raise ValueError(f"Embedded source hash differs from notebook metadata: {name}")
        (destination / name).write_text(body, encoding="utf-8")
        found[name] = digest
    missing = REQUIRED_MODULES - found.keys()
    if missing:
        raise ValueError("Missing embedded modules: " + ", ".join(sorted(missing)))
    if expected and set(expected) != set(found):
        raise ValueError("Embedded module names differ from the source manifest")
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK,
                        help="Default: the sibling active v2 notebook")
    parser.add_argument("--tests", type=Path, default=HERE / "tests",
                        help="Default: this validation directory's tests folder")
    parser.add_argument("--report", type=Path,
                        help="Optional JSON report containing source hashes, environment, and test totals")
    args = parser.parse_args(argv)
    notebook_path = args.notebook.expanduser().resolve()
    tests_path = args.tests.expanduser().resolve()
    if not notebook_path.is_file():
        parser.error(f"Notebook not found: {notebook_path}")
    if not tests_path.is_dir() or not list(tests_path.glob("test_*.py")):
        parser.error(f"No test files found: {tests_path}")
    missing = [name for name in DEPENDENCIES if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing test dependencies:", ", ".join(missing), file=sys.stderr)
        print("Install them in this Python environment, then rerun:\n" + INSTALL, file=sys.stderr)
        return 2
    versions = {name: importlib.metadata.version(name) for name in DEPENDENCIES}
    print("Notebook:", notebook_path, flush=True)
    print("Environment:", json.dumps(versions, sort_keys=True), flush=True)
    print("Scope: targeted FULL physical probes and recovery checks; no full campaign or GitHub publication.", flush=True)
    with tempfile.TemporaryDirectory(prefix="active_hypothesis_v2_checks_") as directory:
        root = Path(directory)
        source_dir, staged_tests = root / "src", root / "tests"
        hashes = extract_modules(notebook_path, source_dir)
        # Relative path setup in older tests must resolve only to this fresh source.
        # Staging also prevents a developer checkout from silently overriding it.
        shutil.copytree(tests_path, staged_tests,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"))
        env = os.environ.copy()
        env.update(PYTHONPATH=str(source_dir), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                   PYBAMM_DISABLE_TELEMETRY="true", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        junit = root / "pytest_results.xml"
        started = time.perf_counter()
        completed = subprocess.run([sys.executable, "-m", "pytest", "-q", str(staged_tests),
                                    "--color=no", "--junitxml", str(junit)], cwd=root, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", check=False)
        print(completed.stdout, end="", flush=True)
        seconds = time.perf_counter() - started
        totals = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
        if junit.exists():
            xml = ET.parse(junit).getroot()
            suites = [xml] if xml.tag == "testsuite" else list(xml.findall("testsuite"))
            for suite in suites:
                for key in totals:
                    totals[key] += int(suite.attrib.get(key, 0))
        report = {
            "validation_scope": "Checks against exact notebook-embedded source; two targeted FULL-resolution probes, recovery integration, no full campaign and no remote writes",
            "notebook_filename": notebook_path.name,
            "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
            "source_sha256": hashes,
            "python": sys.version,
            "dependencies": versions,
            "pytest_exit_code": completed.returncode,
            "wall_seconds": seconds,
            "test_totals": totals,
            "junit_totals_include_subtests": True,
            "pytest_summary": next((line for line in reversed(completed.stdout.splitlines())
                                    if re.match(r"^\d+ (?:passed|failed|skipped|error)", line)), ""),
            "passed": totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"],
        }
        if args.report:
            report_path = args.report.expanduser().resolve()
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print("Report:", report_path, flush=True)
        return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
