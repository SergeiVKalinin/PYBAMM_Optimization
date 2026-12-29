"""Build the self-contained V7 Colab notebook from its reviewed source modules.

Usage: python build_notebook.py --source-dir src --output ../Active_Hypothesis_GA_DKL_v7.ipynb
The notebook contains ordinary Python definitions. It neither loads project modules
nor executes packaged source strings. Development modules are flattened only here.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path

NAME = "Active_Hypothesis_GA_DKL_v7.ipynb"
COLAB = "https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/" + NAME


# Only these module-level constants have different meanings across sections.
# Every scientific function/class retains its original readable name.
CONSTANT_NAMES = {
    "ah_grammar": {"FEATURE_NAMES": "COMMAND_FEATURE_NAMES"},
    "ah_features": {"FEATURE_NAMES": "HYPOTHESIS_FEATURE_NAMES"},
    "ah_reporting": {"NAMES": "REPORT_HYPOTHESIS_NAMES", "COLORS": "REPORT_COLORS"},
    "ah_v3_reports": {"NAMES": "DISCOVERY_HYPOTHESIS_NAMES", "COLORS": "DISCOVERY_COLORS"},
}
SECTIONS = [
    ("ah_grammar", "Waveform algebra", "Typed Hold, Ramp, Lagrange, and Fourier programs; exact restrictions, continuous bounds, and cached identities."),
    ("ah_actions", "Causal experimental actions", "Prescheduled readouts, duplicate-prefix identities, and the command encoder."),
    ("ah_features", "Electrical response functionals", "Features computed only from realized voltage, current, and their causal histories."),
    ("ah_hypotheses", "Bayesian hypothesis evidence", "Positive calibration, discrepancy, predictive distributions, and epsilon-mixture information."),
    ("ah_parameters", "Learned functional parameters", "Declared priors, numerical support, and parameter-dependent waveform functionals."),
    ("ah_parametric", "Joint hypothesis and parameter inference", "Full-grid posterior updates; separate information rewards for hypothesis identity and structural parameters."),
    ("ah_parameter_io", "Parameter checkpoints", "Durable parameter features, complete posterior weights, and integrity checks."),
    ("ah_physics", "Battery simulation", "The PyBaMM physical model, scheduled current/voltage programs, and observed deposition."),
    ("ah_search", "Joint DKL and genetic search", "Response forecasting, active epsilon-mixture scores, GA operators, and independent finalist reranking."),
    ("ah_reporting", "Reports and parameter evolution", "Observation journals, held-out assessment, physical diagnostics, and parameter-trajectory figures."),
    ("ah_v3_reports", "Exploration-path diagnostics", "Scientific probabilities, design attention, selected waveforms, and actual hypothesis contributions."),
    ("ah_github", "Incremental GitHub saving", "Runtime credentials, bounded tree updates, compressed data journals, and verified publication."),
    ("ah_restore", "Checkpoint recovery", "Verified restoration of observations, parameters, source provenance, and frozen forecasts."),
    ("ah_validation", "Preflight checks", "Waveform, inference, and physical checks used before a new study."),
    ("ah_run", "Four profiles and study execution", "LIGHT, MEDIUM, FULL, HEAVY; balanced campaigns, prospective selection, and the elapsed-time boundary."),
]


def inline_source(module_name, source):
    """Remove project imports and disambiguate constants at build time.

    AST positions identify actual names/imports; edits preserve comments,
    equations, formatting and numerical literals in the readable source.
    """
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets, total = [], 0
    for line in lines:
        offsets.append(total)
        total += len(line)

    def offset(line_number, byte_column):
        text = lines[line_number - 1]
        return offsets[line_number - 1] + len(text.encode("utf-8")[:byte_column].decode("utf-8"))

    renames = dict(CONSTANT_NAMES.get(module_name, {}))
    removals = []
    # A conditional that only imports already-visible definitions has no work
    # left to perform. Only remove a plain-name condition (no side effects).
    import_only_blocks = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
        and not node.orelse and all(
            isinstance(item, ast.ImportFrom) and item.module
            and item.module.startswith("ah_") for item in node.body
        )
    ]
    for node in import_only_blocks:
        begin = offsets[node.lineno - 1]
        end = offsets[node.end_lineno - 1] + len(lines[node.end_lineno - 1])
        removals.append((begin, end, "\n" * (node.end_lineno - node.lineno + 1)))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ah_"):
            for item in node.names:
                if item.asname or item.name == "*":
                    raise ValueError("Explicitly resolve custom import aliases before building: " + ast.unparse(node))
                target = CONSTANT_NAMES.get(node.module, {}).get(item.name, item.name)
                if target != item.name:
                    previous = renames.setdefault(item.name, target)
                    if previous != target:
                        raise ValueError("Conflicting cross-section binding: " + item.name)
            begin = offsets[node.lineno - 1]
            end = offsets[node.end_lineno - 1] + len(lines[node.end_lineno - 1])
            if not any(left <= begin < right for left, right, _ in removals):
                removals.append((begin, end, "\n" * (node.end_lineno - node.lineno + 1)))
    edits = list(removals)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in renames:
            begin, end = offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset)
            if not any(left <= begin < right for left, right, _ in removals):
                edits.append((begin, end, renames[node.id]))
    if module_name == "ah_features":
        # The original local import is used once as a function, then `duration`
        # becomes a numeric loop variable. Preserve both meanings explicitly.
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "known_current_gate")
        calls = [node.func for node in ast.walk(function)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "duration"]
        if len(calls) != 1:
            raise ValueError("Recheck the known-current duration binding")
        call = calls[0]
        edits.append((offset(call.lineno, call.col_offset), offset(call.end_lineno, call.end_col_offset), "protocol_duration"))
        insertion = offsets[function.lineno - 1]
        edits.append((insertion, insertion, "# Preserve the command-duration function while segment durations are local values.\nprotocol_duration = duration\n\n\n"))
    for begin, end, replacement in sorted(edits, reverse=True):
        source = source[:begin] + replacement + source[end:]
    remaining = ast.parse(source)
    if any(isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ah_") for node in ast.walk(remaining)):
        raise AssertionError("A project import remains in the notebook")
    return source


def code_chunks(source, target_lines=180):
    """Split only between complete top-level statements, preserving comments."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    boundaries = [0]
    previous = 0
    for node in tree.body:
        start = min([node.lineno] + [item.lineno for item in getattr(node, "decorator_list", [])]) - 1
        if start - previous >= target_lines:
            boundaries.append(start)
            previous = start
    boundaries.append(len(lines))
    chunks = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        text = "".join(lines[left:right]).strip()
        if not text:
            continue
        # Future annotations apply to each independently executable notebook cell.
        if "from __future__ import annotations" not in text:
            text = "from __future__ import annotations\n\n" + text
        chunks.append(text)
    return chunks


def build(source_dir: Path, output: Path):
    modules = {path.name: path.read_text(encoding="utf-8") for path in sorted(source_dir.glob("ah_*.py"))}
    if len(modules) != 15:
        raise ValueError("V7 requires all 15 reviewed source modules")
    cells = []

    def add(kind, source, marker=None):
        source = source.strip() + "\n"
        cell = {"cell_type": kind, "id": f"v7-{len(cells):02d}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if marker:
                cell["source"] = ("# V7 implementation: " + marker + "\n" + source).splitlines(keepends=True)
                cell["metadata"]["tags"] = ["v7-implementation"]
        cells.append(cell)

    add("markdown", f"""# Active hypothesis and parameter discovery · V7

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

**Choose a profile below, then select Runtime → Run all.** Start with **LIGHT**.
The workflow is GA + joint deep kernel learning + **epsilon-mixture experimental design**.
Each new waveform is scored for both **hypothesis separation** and **learning the numerical parameters inside the hypotheses**. All four hypotheses and their parameters update after every eligible observation.

Before running, add a Colab secret named **GITHUB_TOKEN** with repository **Contents: read and write** permission, and enable this notebook's access to the secret. Results are saved to the existing `SergeiVKalinin/PYBAMM_Optimization` repository. A CPU runtime is sufficient.

| Profile | Execution budget | Seeds | Generations per family/seed | Planned physical attempts |
|---|---:|---:|---:|---:|
| LIGHT | 30 minutes | 1 | 8 | 64 |
| MEDIUM | 2 hours | 3 | 20 | 480 |
| FULL | 12 hours | 3 | 120 | 1,680 |
| HEAVY | 24 hours | 3 | 240 | 3,120 |

Each profile covers Hold, Ramp, Lagrange, and Fourier. One experimental generation selects and simulates one waveform, then updates the hypotheses. Generations are interleaved across campaigns. The run finishes at its generation target or stops active exploration early to reserve time for validation and saving. Budgets are approximate execution limits; installation is additional. HEAVY is resumable across runtime sessions.
""")
    add("code", '''# Change only the profile for a new study.
RUN_PROFILE = "LIGHT"  # @param ["LIGHT", "MEDIUM", "FULL", "HEAVY"]
RESUME_CHECKPOINT = ""  # @param {type:"string"}
# Leave blank for a new run. To resume, paste its verified GitHub results URL
# or its existing local run directory. A resume keeps the saved profile.

import os
os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
''')
    add("markdown", """## 1. Install the pinned simulation environment

Setup uses the existing Torch installation when available and installs CPU Torch otherwise. The resolved package versions are saved with the run. If setup replaces an already imported package, restart the runtime once and select Run all again.
""")
    add("code", '''import sys, subprocess, importlib, importlib.util, importlib.metadata
from pathlib import Path
from datetime import datetime, timezone
import uuid, json, hashlib

PINNED = {"pybamm": "26.3.0", "pybammsolvers": "0.6.0", "casadi": "3.7.2"}
needed = []
for package, version in PINNED.items():
    try:
        installed = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != version:
        needed.append(f"{package}=={version}")
for package in ("numpy", "scipy", "pandas", "matplotlib"):
    if importlib.util.find_spec(package) is None:
        needed.append(package)
if needed:
    already_imported = any(item.split("==")[0] in sys.modules for item in needed)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])
    importlib.invalidate_caches()
    if already_imported:
        raise RuntimeError("Setup updated an imported package. Restart the runtime and Run all.")
if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch",
                           "--index-url", "https://download.pytorch.org/whl/cpu"])
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from IPython.display import display, Markdown, Image, FileLink
print({name: importlib.metadata.version(name) for name in [*PINNED, "numpy", "scipy", "torch"]})
''')
    add("markdown", """## 2. Readable implementation

The following cells contain the complete implementation as ordinary Python functions, classes, and imports. Run them in order with **Runtime → Run all**. The notebook does not load project modules or decode source payloads. The sections are visible and editable.
""")
    implementation_markers = []
    for module_name, title, description in SECTIONS:
        source = inline_source(module_name, modules[module_name + ".py"])
        add("markdown", "### " + title + "\n\n" + description)
        for index, chunk in enumerate(code_chunks(source), 1):
            marker = module_name.removeprefix("ah_") + f"-{index:02d}"
            implementation_markers.append(marker)
            add("code", chunk, marker=marker)
    implementation_markers.append("notebook-provenance")
    add("markdown", """### Record the code that was actually run

This helper records the visible implementation cells as plain-text run provenance. The saved text is an output artifact; it is never executed or imported to run the notebook.
""")
    provenance = "IMPLEMENTATION_CELL_ORDER = " + repr(implementation_markers) + "\n\n" + r'''
def capture_notebook_code():
    """Save the latest executed version of every visible implementation cell."""
    shell = get_ipython()
    history = getattr(getattr(shell, "history_manager", None), "input_hist_raw", None)
    if history is None:
        history = shell.user_ns.get("In", [])
    latest = {}
    prefix = "# V7 implementation: "
    for cell in history:
        first_line = str(cell).splitlines()[0] if str(cell).splitlines() else ""
        if first_line.startswith(prefix):
            marker = first_line[len(prefix):].strip()
            if marker in IMPLEMENTATION_CELL_ORDER:
                latest[marker] = str(cell).strip() + "\n"
    missing = [marker for marker in IMPLEMENTATION_CELL_ORDER if marker not in latest]
    if missing:
        raise RuntimeError("Run all implementation cells before preparing the study. Missing: " + ", ".join(missing))
    return "\n\n".join(latest[marker] for marker in IMPLEMENTATION_CELL_ORDER)
'''
    add("code", provenance, marker="notebook-provenance")
    add("markdown", r"""## 3. Prepare the study and verify saving

The response is gross deposited lithium at a readout time chosen before simulation. The four competing functional families are **C042**, **C008**, **charge-gated current exposure**, and **causal voltage memory**. Their onset voltages, zeros, rate scales, charge threshold, and memory time are learned with calibration and discrepancy.

Scientific posterior weights $p_h$ and design weights $q_h$ remain separate: **$q_h=0.8p_h+0.05$**. The default acquisition is

$$A(u,T)=P(\mathrm{eligible}\mid u,T)\,\mathbb{E}_{F\sim\mathrm{DKL}}\left[I_q(H;Y\mid F)+0.25\sum_hq_h I(\theta_h;Y\mid H=h,F)\right].$$

The first term rewards distinguishing the four families. The second rewards narrowing uncertainty in each family's structural parameters, including onset voltages, charge threshold, and memory time. Calibration slope and discrepancy are integrated out as nuisance parameters. The coefficient **0.25** is a declared starting tradeoff in information units, not a fraction of experiments or a claim of optimality. One waveform produces one eligible evidence row; no pairwise experiments or additional selection policies are introduced.

All **1,024** prior nodes per hypothesis contribute to observed-data evidence. **Eight posterior representatives** approximate candidate ranking. Both information components, their weighted sum, and their contributions by hypothesis are saved. Priors are unchanged from V6. Fixed-grid effective sample size and boundary diagnostics remain essential: a concentrated grid posterior alone does not establish continuous-parameter convergence.

The readout choices are **30, 60, 150, 300, 450, and 600 seconds**. Segments may be as short as **30 seconds**, and electrical traces are sampled every **1 second**, with exact requested readouts included. Two early-time initial waveforms use the existing initial budget. This expands the available timing contrasts without forcing a particular hypothesis or changing the 600-second scheduled horizon. Hypotheses use only voltage, current, and their causal histories.

A fresh held-out set uses a new declared random stream and is reserved before learning. Its four physical regimes follow the existing assessment design; its outcomes are opened only after every relevant campaign model is frozen. LIGHT checks the connected workflow; a high posterior probability in LIGHT is not a validated physical conclusion.
""")
    add("code", '''NOTEBOOK_CODE = capture_notebook_code()

RESUMING = bool(RESUME_CHECKPOINT.strip())
if RESUMING:
    location = RESUME_CHECKPOINT.strip()
    if location.startswith("https://github.com/"):
        destination = Path.cwd() / "restored_active_v7" / location.rstrip("/").split("/")[-1]
        if not (destination / "manifest.json").exists():
            restore_from_github_url(location, destination, notebook_code=NOTEBOOK_CODE)
        RUN_DIR = destination
    else:
        RUN_DIR = Path(location).expanduser().resolve()
    CONFIG = json.loads((RUN_DIR / "config.json").read_text())
    if CONFIG.get("schema_version") != "active-hypotheses-7.0":
        raise ValueError("Use a V7 checkpoint here. Earlier runs keep their archived notebook.")
    print("Resuming saved profile:", CONFIG["profile"])
else:
    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_active_v7_" + RUN_PROFILE.lower() + "_" + uuid.uuid4().hex[:6]
    RUN_DIR = Path.cwd() / "results_v7" / RUN_ID
    CONFIG = make_config(RUN_PROFILE, run_id=RUN_ID)
validate_config(CONFIG)
CONFIG["resolved_budget"] = budget_summary(CONFIG)
BUDGET = CONFIG["resolved_budget"]
display(pd.DataFrame([{
    "Profile": CONFIG["profile"], "Seeds": len(CONFIG["seeds"]),
    "Campaigns": BUDGET["campaigns"], "Generations/campaign": CONFIG["search"]["rounds"],
    "Planned physical attempts": BUDGET["planned_candidate_attempts"],
    "Execution budget (hours)": CONFIG["runtime"]["budget_seconds"] / 3600,
    "Parameter information weight": CONFIG["search"]["parameter_information_weight"],
}]))
prior_rows = [{"Hypothesis": hypothesis, "Parameter": prior["name"],
               "Prior": prior["distribution"], "Lower": prior["bounds"][0],
               "Upper": prior["bounds"][1], "Unit": prior["unit"]}
              for hypothesis, priors in CONFIG["functional_parameters"]["priors"].items()
              for prior in priors]
display(pd.DataFrame(prior_rows))
PREPARATION = prepare_run(CONFIG, RUN_DIR, notebook_code=NOTEBOOK_CODE, resume=RESUMING)
print("GitHub preflight:", PREPARATION["publication"].get("status"))
print("Local run:", RUN_DIR)
''')
    add("markdown", """## 4. Run the fixed preflight checks

New runs check waveform algebra, epsilon-mixture inference, learned parameters, and five short physical probes. These checks are recorded separately from the study's physical-attempt budget. A resumed run keeps its existing validation.
""")
    add("code", '''if not RESUMING:
    validation_dir = RUN_DIR / "validation"
    validation_dir.mkdir(exist_ok=True)
    checks = {"algebra": algebra_checks(CONFIG, repetitions=2),
              "inference": inference_checks(CONFIG),
              "functional_parameters": parameter_learning_checks(CONFIG),
              "joint_information": joint_information_checks(CONFIG)}
    save_json(validation_dir / "mechanism_validation.json", checks)
    physical = physical_checks(CONFIG, validation_dir)
    display(pd.DataFrame(physical["cases"]))
    print("All preflight checks passed.")
else:
    print("Resuming with the saved preflight checks.")
''')
    add("markdown", """## 5. Execute the campaign

Every selected experiment and posterior update is saved locally. GitHub checkpoints are incremental and run about every five minutes at safe boundaries; the output identifies the last verified publication. The notebook rotates across waveform families and seeds, then reserves time for held-out evaluation, plots, and final saving.

The 29 December 2026 publication repair refreshes the branch after blob transfer and retries concurrent updates with bounded backoff, preserving unrelated commits. It also recognizes a successful update whose response was lost. Scientific settings are unchanged. For a run paused in an older copy, keep that runtime open and follow [GitHub checkpoint recovery](https://github.com/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/active_v7/GITHUB_RECOVERY.md); exact-source recovery requires the notebook version that started the run.

For recovery after a runtime reset, copy the last **verified results URL** into `RESUME_CHECKPOINT` above and select Run all. Completed experiments are restored and verified before the campaign continues.
""")
    add("code", '''RESULT = execute_study(CONFIG, RUN_DIR, notebook_code=NOTEBOOK_CODE, resume=RESUMING)
print("Execution:", RESULT["manifest"]["status"])
print("Completion reason:", RESULT["manifest"].get("completion_reason", "see manifest"))
print("GitHub publication:", RESULT["publication"].get("status"))
if RESULT.get("summary"):
    display(pd.DataFrame(RESULT["summary"]["campaigns"]))
if RESULT["publication"].get("results_url"):
    display(Markdown("[Verified results on GitHub](" + RESULT["publication"]["results_url"] + ")"))
''')
    add("markdown", """## 6. Inspect the results

The gallery shows scientific probabilities, design attention, the hypothesis/parameter acquisition split, every learned functional parameter, selected waveforms, held-out checks, and the physical SOC/deposition front. Parameter bands are conditional 95% credible intervals within each hypothesis. The prior-to-initial-to-final comparison complements the adaptive-generation plots. Search seeds describe algorithmic sensitivity; their posteriors remain separate.

Complete per-campaign figures, candidate scores, parameter histories, realized traces, timing, configuration, and source snapshots are in the verified GitHub results folder.
""")
    add("code", '''first_seed = str(CONFIG["seeds"][0])
figure_names = [
    "figures/progress_probabilities.png",
    "figures/progress_acquisition_decomposition.png",
    "figures/discovery_v7/hold_seed" + first_seed + "_epsilon_mixture_acquisition_decomposition.png",
    "figures/discovery_v7/hold_hypothesis_influence.png",
    "figures/selected_waveforms.png",
    "figures/discovery_v7/physical_fronts_600s.png",
    "figures/heldout_predictions.png",
    "figures/parameters/prior_initial_final.png",
    *["figures/parameters/epsilon_mixture_seed" + first_seed + "_" + name + "_functional_parameters.png"
      for name in ("c042", "c008", "charge_gated", "memory")],
]
for name in figure_names:
    path = RUN_DIR / name
    if path.exists():
        print(path.name)
        display(Image(filename=str(path)))
for name in ("campaign_summary.csv", "heldout_metrics.csv", "parameter_resolution_history.csv",
             "discovery_decisions.csv", "functional_parameter_phase_summary.csv"):
    path = RUN_DIR / name
    if path.exists():
        print(name)
        try:
            display(pd.read_csv(path).tail(16))
        except pd.errors.EmptyDataError:
            print("No eligible rows.")
print("Local archive:")
display(FileLink(str(RESULT["archive"])))
''')
    add("markdown", """### Saved outputs and continuation

- `scientific_and_design_history.csv` and `discovery_decisions.csv`: how hypothesis preference shaped the selected experiments.
- `progress_acquisition_decomposition.csv` and acquisition figures: hypothesis, structural-parameter, and weighted combined design information.
- `functional_parameter_history.csv` and `calibration_parameter_history.csv`: all learned coefficients, uncertainty intervals, and their generation-by-generation evolution.
- `functional_parameter_phase_summary.csv`: prior, initialized and latest conditional parameter summaries in declared prior coordinates.
- `parameter_resolution_history.csv`: finite-grid effective sample size and boundary diagnostics.
- `heldout_metrics.csv`, `adequacy.json`, and `summary.json`: reserved predictive assessment and the resulting conclusion.
- `progress.json` and checkpoint figures: interpretable progress before the final report.
- `candidate_pools`, `traces`, and `parameter_posteriors`: complete numerical provenance.

V7 starts new studies in `4 Hypothesis Based Discovery/results_v7`. V6 is archived under `Exploratiory/v6_hypothesis_information`; its results remain at their existing paths. Resume an older run through its matching archived notebook. Select **MEDIUM** for a fresh two-hour study after reviewing the LIGHT results.
""")
    notebook = {
        "cells": cells,
        "metadata": {"colab": {"name": NAME, "provenance": [], "toc_visible": True},
                     "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return notebook


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=base / ("src" if (base / "src").is_dir() else "active_v7"))
    parser.add_argument("--output", type=Path, default=base.parent / NAME)
    args = parser.parse_args()
    notebook = build(args.source_dir, args.output)
    print(f"Wrote {args.output}: {len(notebook['cells'])} cells, {sum(cell['cell_type'] == 'code' for cell in notebook['cells'])} code cells")

