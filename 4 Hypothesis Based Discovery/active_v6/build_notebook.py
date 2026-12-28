"""Build the self-contained V6 Colab notebook from its reviewed source modules.

Usage: python build_notebook.py --source-dir src --output ../Active_Hypothesis_GA_DKL_v6.ipynb
The notebook embeds exact source bytes; runtime does not fetch another notebook.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

NAME = "Active_Hypothesis_GA_DKL_v6.ipynb"
COLAB = "https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/4%20Hypothesis%20Based%20Discovery/" + NAME


def build(source_dir: Path, output: Path):
    modules = {path.name: path.read_text(encoding="utf-8") for path in sorted(source_dir.glob("ah_*.py"))}
    if len(modules) != 15:
        raise ValueError("V6 requires all 15 reviewed source modules")
    bundle = base64.b64encode(zlib.compress(json.dumps(modules, sort_keys=True).encode(), level=9)).decode()
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in modules.items()}
    cells = []

    def add(kind, source, folded=False):
        source = source.strip() + "\n"
        cell = {"cell_type": kind, "id": f"v6-{len(cells):02d}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if folded:
                cell["metadata"].update(collapsed=True, jupyter={"source_hidden": True})
        cells.append(cell)

    add("markdown", f"""# Active hypothesis discovery · V6

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

**Choose a profile below, then select Runtime → Run all.** Start with **LIGHT**.
The workflow is GA + joint deep kernel learning + **epsilon-mixture hypothesis selection**.
All four hypotheses learn their numerical functional parameters after each eligible observation.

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
import tempfile, uuid, json, hashlib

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
    add("markdown", """## 2. Load the self-contained implementation

This collapsed cell restores the exact source packaged with the notebook. The readable modules are also in the repository's `active_v6/src` folder. Their checksums are stored with every run.
""")
    add("code", f'''import base64, zlib
_EMBEDDED_SOURCE = {bundle!r}
_SOURCE_HASHES = {hashes!r}
_SOURCE_TEXT = json.loads(zlib.decompress(base64.b64decode(_EMBEDDED_SOURCE)))
SOURCE_DIR = Path(tempfile.mkdtemp(prefix="active_hypothesis_v6_modules_"))
for filename, source in _SOURCE_TEXT.items():
    if hashlib.sha256(source.encode()).hexdigest() != _SOURCE_HASHES[filename]:
        raise ValueError("Embedded source checksum mismatch: " + filename)
    (SOURCE_DIR / filename).write_text(source, encoding="utf-8")
    sys.modules.pop(Path(filename).stem, None)
sys.path.insert(0, str(SOURCE_DIR))
print(f"V6 source loaded: {{len(_SOURCE_TEXT)}} verified modules")
''', folded=True)
    add("markdown", r"""## 3. Prepare the study and verify saving

The response is gross deposited lithium at a readout time chosen before simulation. The four competing functional families are **C042**, **C008**, **charge-gated current exposure**, and **causal voltage memory**. Their onset voltages, zeros, rate scales, charge threshold, and memory time are learned with calibration and discrepancy.

Scientific posterior weights $p_h$ and design weights $q_h$ remain separate: **$q_h=0.8p_h+0.05$**. All 1,024 prior nodes per hypothesis contribute to observed-data evidence. Eight posterior representatives per hypothesis approximate candidate ranking. Hypotheses use only voltage, current, and their causal histories.

A held-out set is reserved before learning. Its outcomes are opened only after every relevant campaign model is frozen. LIGHT checks the connected workflow; a high posterior probability in LIGHT is not a validated physical conclusion.
""")
    add("code", '''from ah_run import make_config, validate_config, budget_summary, prepare_run, execute_study
from ah_reporting import save_json, environment_info
from ah_restore import restore_from_github_url

RESUMING = bool(RESUME_CHECKPOINT.strip())
if RESUMING:
    location = RESUME_CHECKPOINT.strip()
    if location.startswith("https://github.com/"):
        destination = Path.cwd() / "restored_active_v6" / location.rstrip("/").split("/")[-1]
        if not (destination / "manifest.json").exists():
            restore_from_github_url(location, destination, source_dir=SOURCE_DIR)
        RUN_DIR = destination
    else:
        RUN_DIR = Path(location).expanduser().resolve()
    CONFIG = json.loads((RUN_DIR / "config.json").read_text())
    if CONFIG.get("schema_version") != "active-hypotheses-6.0":
        raise ValueError("Use a V6 checkpoint here. Earlier runs keep their archived notebook.")
    print("Resuming saved profile:", CONFIG["profile"])
else:
    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_active_v6_" + RUN_PROFILE.lower() + "_" + uuid.uuid4().hex[:6]
    RUN_DIR = Path.cwd() / "results_v6" / RUN_ID
    CONFIG = make_config(RUN_PROFILE, run_id=RUN_ID)
validate_config(CONFIG)
CONFIG["resolved_budget"] = budget_summary(CONFIG)
BUDGET = CONFIG["resolved_budget"]
display(pd.DataFrame([{
    "Profile": CONFIG["profile"], "Seeds": len(CONFIG["seeds"]),
    "Campaigns": BUDGET["campaigns"], "Generations/campaign": CONFIG["search"]["rounds"],
    "Planned physical attempts": BUDGET["planned_candidate_attempts"],
    "Execution budget (hours)": CONFIG["runtime"]["budget_seconds"] / 3600,
}]))
prior_rows = [{"Hypothesis": hypothesis, "Parameter": prior["name"],
               "Prior": prior["distribution"], "Lower": prior["bounds"][0],
               "Upper": prior["bounds"][1], "Unit": prior["unit"]}
              for hypothesis, priors in CONFIG["functional_parameters"]["priors"].items()
              for prior in priors]
display(pd.DataFrame(prior_rows))
PREPARATION = prepare_run(CONFIG, RUN_DIR, source_dir=SOURCE_DIR, resume=RESUMING)
print("GitHub preflight:", PREPARATION["publication"].get("status"))
print("Local run:", RUN_DIR)
''')
    add("markdown", """## 4. Run the fixed preflight checks

New runs check waveform algebra, epsilon-mixture inference, learned parameters, and five short physical probes. These checks are recorded separately from the study's physical-attempt budget. A resumed run keeps its existing validation.
""")
    add("code", '''from ah_validation import algebra_checks, inference_checks, physical_checks
from ah_parametric import parameter_learning_checks

if not RESUMING:
    validation_dir = RUN_DIR / "validation"
    validation_dir.mkdir(exist_ok=True)
    checks = {"algebra": algebra_checks(CONFIG, repetitions=2),
              "inference": inference_checks(CONFIG),
              "functional_parameters": parameter_learning_checks(CONFIG)}
    save_json(validation_dir / "mechanism_validation.json", checks)
    physical = physical_checks(CONFIG, validation_dir)
    display(pd.DataFrame(physical["cases"]))
    print("All preflight checks passed.")
else:
    print("Resuming with the saved preflight checks.")
''')
    add("markdown", """## 5. Execute the campaign

Every selected experiment and posterior update is saved locally. GitHub checkpoints are incremental and run about every five minutes at safe boundaries; the output identifies the last verified publication. The notebook rotates across waveform families and seeds, then reserves time for held-out evaluation, plots, and final saving.

For recovery after a runtime reset, copy the last **verified results URL** into `RESUME_CHECKPOINT` above and select Run all. Completed experiments are restored and verified before the campaign continues.
""")
    add("code", '''RESULT = execute_study(CONFIG, RUN_DIR, source_dir=SOURCE_DIR, resume=RESUMING)
print("Execution:", RESULT["manifest"]["status"])
print("Completion reason:", RESULT["manifest"].get("completion_reason", "see manifest"))
print("GitHub publication:", RESULT["publication"].get("status"))
if RESULT.get("summary"):
    display(pd.DataFrame(RESULT["summary"]["campaigns"]))
if RESULT["publication"].get("results_url"):
    display(Markdown("[Verified results on GitHub](" + RESULT["publication"]["results_url"] + ")"))
''')
    add("markdown", """## 6. Inspect the results

The gallery shows scientific probabilities, design attention, every learned functional parameter, selected waveforms, held-out checks, and the physical SOC/deposition front. Parameter bands are conditional 95% credible intervals within each hypothesis. Search seeds describe algorithmic sensitivity; their posteriors remain separate.

Complete per-campaign figures, candidate scores, parameter histories, realized traces, timing, configuration, and source snapshots are in the verified GitHub results folder.
""")
    add("code", '''first_seed = str(CONFIG["seeds"][0])
figure_names = [
    "figures/progress_probabilities.png",
    "figures/discovery_v6/hold_hypothesis_influence.png",
    "figures/selected_waveforms.png",
    "figures/discovery_v6/physical_fronts_600s.png",
    "figures/heldout_predictions.png",
    *["figures/parameters/epsilon_mixture_seed" + first_seed + "_" + name + "_functional_parameters.png"
      for name in ("c042", "c008", "charge_gated", "memory")],
]
for name in figure_names:
    path = RUN_DIR / name
    if path.exists():
        print(path.name)
        display(Image(filename=str(path)))
for name in ("campaign_summary.csv", "heldout_metrics.csv", "parameter_resolution_history.csv"):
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
- `functional_parameter_history.csv` and `calibration_parameter_history.csv`: all learned coefficients, uncertainty intervals, and their generation-by-generation evolution.
- `parameter_resolution_history.csv`: finite-grid effective sample size and boundary diagnostics.
- `heldout_metrics.csv`, `adequacy.json`, and `summary.json`: reserved predictive assessment and the resulting conclusion.
- `progress.json` and checkpoint figures: interpretable progress before the final report.
- `candidate_pools`, `traces`, and `parameter_posteriors`: complete numerical provenance.

V6 starts new studies in `4 Hypothesis Based Discovery/results_v6`. Archived V5 results remain intact and use the archived V5 notebook for recovery. Select **MEDIUM** for a fresh two-hour study after reviewing the LIGHT results.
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
    parser.add_argument("--source-dir", type=Path, default=base / ("src" if (base / "src").is_dir() else "active_v6"))
    parser.add_argument("--output", type=Path, default=base.parent / NAME)
    args = parser.parse_args()
    notebook = build(args.source_dir, args.output)
    print(f"Wrote {args.output}: {len(notebook['cells'])} cells, {sum(cell['cell_type'] == 'code' for cell in notebook['cells'])} code cells")
