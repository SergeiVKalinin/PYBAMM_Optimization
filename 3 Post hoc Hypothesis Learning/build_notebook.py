"""Rebuild the self-contained Colab notebook from the reviewed Python modules."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text, hidden=False):
    cell = nbformat.v4.new_code_cell(text.strip() + "\n")
    if hidden:
        cell.metadata.update({"jupyter": {"source_hidden": True}, "tags": ["implementation"]})
    cells.append(cell)


md("""
# Hypothesis learning from saved evolutionary charging results

This notebook reads the data produced by **2 Evolutionary Control / Evolutionary_Grammar_Search.ipynb**.
It fits hypotheses after the evolutionary campaign, using its saved trajectories and outcomes.
It starts **no PyBaMM simulations**.

**Run all in Colab.** The default source is the newest run under the repository's Evolutionary
Control/results* folders, including results2. If that newest run is still marked started,
the notebook reports that it is awaiting the final upload and fits no models. To select an
older run, set RUN_ID explicitly.

The analysis compares declared electrical functionals (A), scalar equations (B), and temporal
functionals (C). It also models charging time from planned-command features and reports observed
parent-child changes. The present source model is isothermal and supports four plating endpoints.
""")
code("""
# Configuration
DATA_SOURCE = "github"       # "github", "local", or "zip"
REPOSITORY = "SergeiVKalinin/PYBAMM_Optimization"
DATA_REF = "main"            # Resolved to one immutable commit before reading
RUN_ID = None               # Newest run; or an exact run ID/full repository run path
LOCAL_PATH = ""              # Used only for a local run folder or producer ZIP
CACHE_DIR = ".posthoc_archive_cache"
OUTPUT_ROOT = "posthoc_results"
ALLOW_PARTIAL = False       # Explicitly enable for a failed/interrupted local archive
ANALYZE_DIAGNOSTIC_SUBSET = True
FIT_CHARGING_TIME = True
DOWNLOAD_ZIP = False        # Set True to download the completed analysis bundle in Colab

MODEL_CONFIG = {
    "targets": ["gross_mAh", "peak_mAh", "dead_mAh", "exposure_mAh_min"]
               + (["time_min"] if FIT_CHARGING_TIME else []),
    "cohorts": ["all_target_reached"]
               + (["within_diagnostic_window"] if ANALYZE_DIAGNOSTIC_SUBSET else []),
    "ridge_alpha": 1.0,
    "min_train": 12, "min_test": 4,
    "min_inner_train": 8, "min_inner_test": 3, "min_inner_folds": 2,
}
""")
md("""
## 1. Analysis environment

Only the numerical analysis and plotting packages below are needed. This notebook does not
install PyBaMM, Torch, JAX, CasADi, or Julia and does not change the simulation environment.
Actual analysis-package versions are recorded in each output bundle.
""")
code("""
import importlib.util
import subprocess
import sys
from pathlib import Path

requirements = {
    "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib",
}
missing = [package for module, package in requirements.items()
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])

import pandas as pd
from IPython.display import Image, Markdown, display
print("Analysis environment ready. No simulator will be called.")
""")
md("""
## 2. What is learned and how it is evaluated

| Analysis | Search space | Comparison |
|---|---|---|
| A | 43 declared threshold, dose, placement, memory and edge functionals | Duration plus one selected functional |
| B | 44 scalar descriptors, squares and pair products | Duration plus one selected algebraic term |
| C | 88 expressions from a declared temporal grammar of depth at most two | Ordinary exposure baseline plus one temporal term |
| Charging time | 15 planned-command descriptors | Mean, command ridge and selected one-term equation |

Each search also includes its baseline-only null. A uses **grouped validation selection**,
not Bayesian probabilities. B and C are bounded dictionary searches; this version does not run PySR.
Eight ordinary exposure descriptors plus duration form C's comparison baseline. A term already
in that baseline's training span is ineligible as a new temporal explanation.

The outer evaluation prefers independent run/seed groups when at least three are present;
otherwise it holds out one waveform grammar at a time. Inner groups select the equations.
Shared controls and cached observations are not repeated as independent measurements.
With one source seed, grammar transfer is the available evaluation; it does not establish
independent-seed uncertainty or generalization across cells.

The following implementation cells embed the exact reader, feature definitions and fitting
code, so this notebook can run by itself. They are also maintained as ordinary Python files.
""")
code("""
import tempfile
import importlib.util

MODULE_DIR = Path(tempfile.mkdtemp(prefix="pybamm_posthoc_code_"))
def _install_embedded(name, source):
    path = MODULE_DIR / (name + ".py")
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
""", hidden=True)
for name in ("posthoc_archive", "posthoc_features", "posthoc_models", "posthoc_analysis"):
    source = (ROOT / (name + ".py")).read_text()
    if "'''" in source:
        raise ValueError("Module contains the notebook's embedding delimiter: " + name)
    variable = name.upper() + "_SOURCE"
    code(variable + " = r'''\n" + source + "\n'''\n" +
         name + " = _install_embedded(" + repr(name) + ", " + variable + ")", hidden=True)

md("""
## 3. Read the saved run and fit the hypotheses

The reader searches both results and results2 (and other results* roots), freezes the GitHub
commit, verifies the source manifest, and loads the measurement ledger, protocols and traces.
The source data are read-only. A completed local directory or ZIP uses the same analysis path.

The newest run's startup metadata does not contain scientific measurements. If it is still
running, a clear status report is saved and the later cells remain inactive. Rerun after the
producer finishes its final publication. A completed run with too few independent cases reports
which fits were skipped.
""")
code("""
RESULT = posthoc_analysis.run_analysis(
    source=DATA_SOURCE, repository=REPOSITORY, ref=DATA_REF, run_id=RUN_ID,
    local_path=LOCAL_PATH or None, cache_dir=CACHE_DIR, output_root=OUTPUT_ROOT,
    allow_partial=ALLOW_PARTIAL, model_config=MODEL_CONFIG,
)
print("Status:", RESULT["status"])
if not RESULT["inventory"].empty:
    display(RESULT["inventory"])
if RESULT.get("dataset") is not None:
    display(pd.DataFrame([RESULT["dataset"]["source"]]).T.rename(columns={0: "value"}))
""")
md("""
## 4. Cohort and data audit

The primary damage cohort includes every target-reaching command with valid electrical traces.
Diagnostic current/voltage flags remain visible; they do not automatically define failed charging.
Incomplete or failed simulations retain their source records and exclusion reasons.

Aliases are collapsed using exact physical-program identity and conservative native executed-command
equivalence. All traces retain the producer's negative-current-for-charging convention.
Damage rates and inventories never enter the electrical predictor dictionary.
""")
code("""
if RESULT.get("dataset") is not None:
    dataset = RESULT["dataset"]
    print("Independent commands:", len(dataset["frame"]))
    if not dataset["exclusions"].empty:
        display(dataset["exclusions"].groupby("reason").size().rename("count").to_frame())
    if not dataset["frame"].empty:
        display(dataset["frame"].groupby(["grammar", "method"]).size().rename("count").to_frame())
    display(RESULT["models"]["tables"]["endpoint_support"])
    display(RESULT["models"]["tables"]["fold_coverage"])
""")
md("""
## 5. Held-out prediction and incremental temporal information

Compare models on the same held-out protocols. A positive MAE improvement favors the candidate
over its stated baseline. A memory model improving over duration alone does not isolate history;
the comparison to the exposure baseline is the stronger check.
If some methods skip unsupported folds, their overall prediction counts can differ; the paired
comparison table restricts each comparison to common held-out observations.
""")
code("""
if RESULT.get("models") is not None:
    tables = RESULT["models"]["tables"]
    display(tables["metrics"].round(6))
    comparison = tables["paired_comparisons"]
    display(comparison[(comparison.method == "C_temporal") &
                       (comparison.baseline == "exposure_ridge")].round(6))
    for image_path in RESULT.get("figures", []):
        display(Image(filename=image_path))
""")
md("""
## 6. Extracted hypothesis cards

Each row below gives the selected family/term, equation, coefficient direction, and outer fold.
The coefficients are in the endpoint's physical units per feature unit. They describe conditional
associations in this simulator. Selection frequencies across overlapping folds are descriptive
stability measures, not probabilities that a physical mechanism is true.
""")
code("""
if RESULT.get("models") is not None:
    display(RESULT["cards"])
    display(RESULT["models"]["tables"]["selection_stability"])
    display(RESULT["models"]["tables"]["feature_redundancy"].head(30))
    skipped = RESULT["models"]["tables"]["method_status"]
    display(skipped[skipped.status != "completed"])
""")
md("""
## 7. Charging time and evolutionary-operation responses

Time models use the planned waveform only, including requested segment durations and coefficients.
Realized charge duration is excluded from their predictors. This task therefore differs from
explaining damage from the completed electrical trace.

Parent-child differences are local observed responses. Crossover and compound edits do not isolate
a single operation. Parents whose simulations did not reach the target are retained in the table,
but no common-service difference is assigned to those pairs.
""")
code("""
if RESULT.get("models") is not None:
    metrics = RESULT["models"]["tables"]["metrics"]
    display(metrics[metrics.target == "time_min"].round(6))
    display(RESULT["operations"].head(40))
""")
md("""
## 8. Report and portable analysis bundle

The output directory contains a readable report, hypothesis cards, frozen fold models, feature
definitions, selected candidates, source snapshot, exclusions, split assignments and predictions.
The ZIP contains the analysis and its exact source code; the original simulator archive remains
identified by its source run and commit. It is not duplicated in the analysis ZIP.

To share results for interpretation, provide the analysis ZIP or its report and held-out prediction
tables. The notebook can be rerun on the same source snapshot without restarting the evolutionary
search. A future source run can be selected by RUN_ID.
""")
code("""
report_path = Path(RESULT["outdir"]) / "report.md"
display(Markdown(report_path.read_text()))
print("Analysis directory:", RESULT["outdir"])
if RESULT.get("zip"):
    print("Analysis ZIP:", RESULT["zip"])
    if DOWNLOAD_ZIP:
        try:
            from google.colab import files
        except ImportError:
            print("Use the Jupyter file browser to download the ZIP.")
        else:
            files.download(RESULT["zip"])
""")

notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
    "colab": {"provenance": []},
})
nbformat.validate(notebook)
destination = ROOT / "Evolutionary_Archive_Hypothesis_Learning.ipynb"
nbformat.write(notebook, destination)
print(destination)
