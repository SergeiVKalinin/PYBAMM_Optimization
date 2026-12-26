from pathlib import Path
import json
import hashlib
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'
OUT=ROOT/'deliverable'
OUT.mkdir(exist_ok=True)
NAME='Active_Hypothesis_GA_DKL_v5.ipynb'
REPO='https://github.com/SergeiVKalinin/PYBAMM_Optimization'
PATH='4%20Hypothesis%20Based%20Discovery/'+NAME
COLAB='https://colab.research.google.com/github/SergeiVKalinin/PYBAMM_Optimization/blob/main/'+PATH
modules=['ah_grammar','ah_actions','ah_features','ah_physics','ah_hypotheses','ah_parameters','ah_parametric','ah_parameter_io','ah_search',
         'ah_v3_reports','ah_reporting','ah_restore','ah_github','ah_validation','ah_run']
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nbf.v4.new_code_cell(s.strip()+'\n'))

md(f'''# Active hypothesis discovery V5 — epsilon-mixture design

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

**Self-contained: open in Colab, choose LIGHT, EXTENDED or FULL, then Run all.** A genetic algorithm uses the new waveform algebra with exact segment restriction, while joint deep kernel learning forecasts the electrical descriptors. Global information under epsilon-mixture design weights selects one waveform per physical round. Every eligible observation updates the internal numerical parameters and scientific evidence of all four hypothesis families.

The default is **EXTENDED**, with **40 adaptive experimental generations per campaign, three seeds and epsilon = 0.20**. V5 runs **epsilon-mixture selection only**, retaining FULL-quality waveform, search, parameter-integration and validation settings. Across all four waveform grammars it requests **720 physical candidate attempts**. **LIGHT uses 8 generations / one seed / 64 attempts; FULL retains 160 generations / three seeds and uses 2,160 attempts.** All four hypothesis families still compete, and their onset/zero voltages, rate scales, charge threshold and memory time continue learning. Priors, physical settings, seeds and per-campaign numerical controls are unchanged from V4. EXTENDED and FULL use five inner-GA offspring generations per selected physical waveform. Shared initialization and reserved tests are counted once per seed. Validation and calibration are additional and separately recorded.

V5 focuses the experimental budget on hypothesis discovery. It does not run separate posterior-only-information or random-policy campaigns. The saved same-pool counterfactual rankings are diagnostics of existing candidates and do not add physical experiments. The three-policy V4 notebook is [archived](Exploratiory/v4_three_policy_benchmark/Active_Hypothesis_GA_DKL_v4.ipynb), with its results and recovery path preserved.

## Run

1. Keep `RUN_PROFILE = "EXTENDED"` for the 40-generation, three-seed study. Choose `"LIGHT"` for a short check or `"FULL"` for the unchanged 160-generation study (`"HEAVY"` remains an alias for FULL).
2. In Colab's **Secrets** sidebar, add `GITHUB_TOKEN` and enable notebook access. Use a fine-grained token for this repository with **Contents: Read and write**. Keep credentials out of notebook cells and outputs.
3. Keep `GITHUB_MODE = "required"` to verify publication access before physical evaluations.
4. Select **Runtime → Run all**. The final cells show commit-specific results and a portable ZIP.
5. To continue a **V5** checkpoint, set `RESUME_GITHUB_URL` to its GitHub results-directory URL, or set `RESUME_RUN_DIR` to an existing local directory. Use the same notebook revision and environment as the checkpoint. V5 starts a fresh epsilon-only study; use the archived V4 notebook to continue a V4 checkpoint. Publication retry never repeats physical experiments.

These are deterministic DFN simulations and comparisons of approximate electrical damage laws. Scientific probabilities, design weights, and physical deposition measurements are reported separately.''')

code('''# USER SETTINGS
RUN_PROFILE = "EXTENDED"               # "LIGHT", "EXTENDED", "FULL"; "HEAVY" aliases FULL
DESIGN_EPSILON = 0.20
GRAMMARS = ["hold", "ramp", "lagrange", "fourier"]
SEEDS = None                            # None: LIGHT [42]; EXTENDED/FULL [42, 123, 2026]
GITHUB_MODE = "required"                # required / auto / off
GITHUB_REPOSITORY = "SergeiVKalinin/PYBAMM_Optimization"
GITHUB_BRANCH = "main"
GITHUB_RESULTS_PATH = "4 Hypothesis Based Discovery/results_v5"
RESUME_RUN_DIR = ""                     # local results directory
RESUME_GITHUB_URL = ""                  # GitHub results directory URL
VALIDATE_MECHANISM = True
VALIDATE_PHYSICS = True                  # 5 FULL-order smoke probes, separately counted
RUN_SYNTHETIC_VALIDATION = True          # abstract feature-oracle tests, not PyBaMM
DISPLAY_ALL_FIGURES = False
FUNCTIONAL_PARAMETER_OVERRIDES = {}      # optional recursive overrides of the declared priors

import os
os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
RUN_PROFILE = RUN_PROFILE.upper()
if RUN_PROFILE == "HEAVY": RUN_PROFILE = "FULL"
if RUN_PROFILE not in {"LIGHT", "EXTENDED", "FULL"}: raise ValueError("Choose LIGHT, EXTENDED or FULL")
if RESUME_RUN_DIR and RESUME_GITHUB_URL: raise ValueError("Choose one resume location")
print("Profile:", RUN_PROFILE, "| Policy: epsilon_mixture | Design epsilon:", DESIGN_EPSILON)''')

md('''## 1. Environment

PyBaMM, its solver and CasADi use the tested pinned versions. The notebook supports a CPU runtime. All installed versions are saved. If a numerical package was already imported and setup changes its version, restart the runtime once and Run all again.''')
code('''import sys, subprocess, importlib, importlib.util, importlib.metadata
from pathlib import Path
from datetime import datetime, timezone
import tempfile, uuid, json, shutil, hashlib

exact = {"pybamm":"26.3.0", "pybammsolvers":"0.6.0", "casadi":"3.7.2"}
install = []
for package, version in exact.items():
    try: current = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: current = None
    if current != version: install.append(package+"=="+version)
for package in ["numpy", "scipy", "pandas", "matplotlib", "torch"]:
    if importlib.util.find_spec(package) is None: install.append(package)
if install:
    imported = any(p.split("==")[0] in sys.modules for p in install)
    subprocess.check_call([sys.executable,"-m","pip","install","-q",*install])
    importlib.invalidate_caches()
    if imported: raise RuntimeError("Setup changed an imported package. Restart the runtime, then Run all.")
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from IPython.display import display, Markdown, Image, FileLink
print({p:importlib.metadata.version(p) for p in [*exact,"numpy","scipy","pandas","torch"]})''')

md(r'''## 2. Scientific question and the design mixture

The scientific bank contains **C042**, **C008**, **charge-gated exposure**, and **causal voltage memory**. Each functional uses only realized voltage, current, and time. Internal plating variables supply the measured response, not explanatory variables in a hypothesis. The main response is gross deposited lithium capacity at a prescheduled readout, in mAh.

The scientific weights and design weights are distinct:

\[
p_{t,h}=P(H_h\mid\mathcal D_t),\qquad
q_{t,h}=(1-\epsilon)p_{t,h}+\epsilon/4.
\]

At epsilon 0.20, a concentrated scientific posterior gives design weights approximately 0.85, 0.05, 0.05, 0.05. This does **not** mean that 20% of experiments are random. All four hypotheses enter every information score.

For each predicted electrical-feature vector, the design predictive density is \(m_q(y\mid F)=\sum_h q_hm_h(y\mid F)\). Candidate fitness is predicted validity times the expected log density ratio between each hypothesis and that mixture. Hypothetical information updates use q consistently; actual measurements update p. Internal functional parameters, calibration slopes and discrepancy uncertainty are integrated within every hypothesis. The epsilon-mixture objective still discriminates the four functional families; no additional parameter-information reward is introduced.

The working models use \(y=\log(1+D/(1\,\mathrm{mAh}))\), one positive slope on \(\log(1+F_h[\theta_h]/s_h)\), and zero intercept. The four fixed scales are [1 mAh, 1 mAh, 0.1, 0.1]. Unlike V3, the charge gate, voltage onsets, memory time and selected rate coefficients have within-family posterior distributions. The same declared priors are used in every campaign. The Gaussian discrepancy is a working model, not measured cell-population noise.

The positive-slope calibration/discrepancy distribution is integrated analytically conditional on each parameter node. A deterministic scrambled-Sobol prior grid integrates the internal parameters: **256 nodes per family in LIGHT and 1,024 in EXTENDED/FULL**. Every eligible unique observation updates all nodes; model evidence averages their likelihoods under the declared prior. Parameter estimates are posterior summaries, not plug-in replacements for model evidence. Inspect the saved effective sample sizes, dominant weights and prior-boundary mass for insufficient grid resolution.

The DKL surrogate forecasts the frozen reference descriptors and functionals evaluated at **8 posterior representative nodes per family in LIGHT / 16 in EXTENDED/FULL**. These representatives are fixed during an inner GA and used only to approximate the parameter-marginal predictive distribution for acquisition. Actual evidence and reserved predictive assessment use the full grid. A new observation is first evaluated against the complete parameter grid, then both the within-family posterior and family probabilities update before the next round.

### Declared internal parameters

| Family | Parameters learned | Normalizations/structure retained |
| --- | --- | --- |
| C042 | Rate scale, onset voltage, second voltage zero | Linear current magnitude; positive-part and absolute-value factors |
| C008 | Rate scale and three ordered polynomial-zero voltages | Squared current and squared cubic voltage factors |
| Charge-gated | Net-charge gate in Ah | 5 A reference; squared charging current; hard gate |
| Memory | Voltage onset and relaxation time in s | 0.2 V reference; causal exponential memory; zero initial memory |

C008 roots are polynomial zeros, not hard onset thresholds. Reference units, exponents, kernel form, and initial-condition assumptions stay fixed. The complete priors and sampled grid are displayed and saved before any physical evaluations. Frozen manuscript predictions remain separate transfer diagnostics.

### Physical and observation contract

- Fresh 20% SOC reference per candidate; full physical state carries between its segments.
- Fixed 600 s program; planned readout selected from 150, 300, 450, 600 s.
- Current commands −15 to 0 A, voltage commands 3.4–4.2 V; continuous command admissibility, a 30 A response-current guard, and response-voltage guards are enforced.
- Target 80% SOC is diagnostic and does not stop a probe.
- Full-probe completion is required for a scientific observation. Failures remain in the ledger and train validity; missing damage is never replaced by a penalty or zero.
- One likelihood contribution per unique observed command prefix. Diagnostic prefixes are not independent observations.
- The four model probabilities express relative support; all four may fail predictive adequacy.''')

md('''## 3. Embedded implementation

Every module below is included in this notebook and copied into each results directory with a SHA256 hash. No older notebook or historical results are required. Exact phase restriction is used for Fourier segments. General same-mode merges can be fitted approximations, with their errors logged. New offspring are projected to the fixed horizon; recorded prefixes are never retimed. Global-duration mutation is disabled for this benchmark. Random sampling contracts shape parameters toward the admissible center when necessary; continuously inadmissible evolutionary offspring are rejected.

The whole candidate population is saved in compressed round files. Only selected rows stay in memory. Proposal journals preserve all genomes, scores and available counterfactual information diagnostics.''')
code('''SOURCE_DIR = Path(tempfile.mkdtemp(prefix="active_hypothesis_v5_modules_"))
MODULE_NAMES = '''+repr(modules)+'''
sys.path.insert(0, str(SOURCE_DIR))
for name in MODULE_NAMES: sys.modules.pop(name, None)
print("Embedded source directory:", SOURCE_DIR)''')
titles={'ah_grammar':'Waveform algebra, exact restriction and genetic operators',
'ah_actions':'Prescheduled actions, causal encoding and observation identity','ah_features':'Electrical functionals',
'ah_physics':'State-continuous physical observations','ah_hypotheses':'Analytic calibration and legacy diagnostic reference',
'ah_parameters':'Declared parameter priors and causal functional evaluation',
'ah_parametric':'Within-family parameter learning and marginal model evidence',
'ah_parameter_io':'Durable parameter-feature tensors and grid integrity',
'ah_search':'Joint DKL and global-information genetic search','ah_v3_reports':'Scientific/design and physical-path figures',
'ah_reporting':'Durable journals and predictive assessment','ah_restore':'Verified checkpoint restoration',
'ah_github':'GitHub publication and integrity','ah_validation':'Mechanism and physical verification','ah_run':'Sequential campaigns and shared budgets'}
for module in modules:
    md('### '+titles[module])
    source=(SRC/(module+'.py')).read_text()
    code('%%writefile {SOURCE_DIR}/'+module+'.py\n'+source)

md('''## 4. Resolve the profile and verify publication access

LIGHT: 16 shared initial probes + 4 grammars × 8 epsilon-mixture rounds + 16 reserved probes = **64**.

EXTENDED (default): 3 seeds × [32 shared initial probes + 4 grammars × **40** epsilon-mixture rounds + 48 reserved probes] = **720**.

FULL: 3 seeds × [32 shared initial probes + 4 grammars × **160** epsilon-mixture rounds + 48 reserved probes] = **2,160**.

| Search or waveform setting | LIGHT | EXTENDED / FULL |
| --- | ---: | ---: |
| GA population / offspring generations per round | 48 / 3 | 128 / 5 |
| DKL training steps / encoder samples per segment | 40 / 32 | 80 / 64 |
| Correlated feature draws / total predictive samples | 4 / 48 | 8 / 96 |
| Finalists / independent predictive samples | 3 / 96 | 5 / 384 |
| Full prior nodes / posterior design representatives per family | 256 / 8 | 1,024 / 16 |
| Lagrange degree / coefficients | 3 / 4 | 5 / 6 |
| Fourier harmonics / shape coefficients | 2 / 6 | 4 / 10 |
| Maximum segments / minimum proposal duration | 8 / 60 s | 8 / 60 s |

EXTENDED uses 480 adaptive attempts plus 96 shared initial and 144 shared reserved attempts, across 12 campaigns. FULL uses 1,920 adaptive attempts and the same initialization/reserved sizes. The two profiles share all numerical and physical settings; their adaptive-generation budgets differ. Calibration and validation calls are additional. Reducing grammars or seeds changes the budget shown below. Physical failures consume a round. All scientific observations still update every hypothesis family.

Before any reserved outcomes are exposed, all campaign models and prospective forecasts for the corresponding seed are frozen. Shared observations are reused by identity; they are not multiplied into pooled evidence.''')
code('''from ah_run import make_config, validate_config, budget_summary, prepare_run, execute_study
from ah_reporting import RunJournal, save_json, make_results_zip, environment_info
from ah_github import preflight_publish, publish_results

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_active_v5_"+RUN_PROFILE.lower()+"_"+uuid.uuid4().hex[:6]
RUN_DIR = Path.cwd()/"results_v5"/RUN_ID
CONFIG = make_config(RUN_PROFILE, run_id=RUN_ID)
CONFIG["grammars"] = list(GRAMMARS)
CONFIG["policies"] = ["epsilon_mixture"]
if SEEDS is not None: CONFIG["seeds"] = list(SEEDS)
CONFIG["search"]["design_epsilon"] = float(DESIGN_EPSILON)
def merge_parameter_overrides(base, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_parameter_overrides(base[key], value)
        else:
            base[key] = value
merge_parameter_overrides(CONFIG["functional_parameters"], FUNCTIONAL_PARAMETER_OVERRIDES)
CONFIG["github"].update(mode=GITHUB_MODE, repository=GITHUB_REPOSITORY,
    branch=GITHUB_BRANCH, results_path=GITHUB_RESULTS_PATH)

if RESUME_GITHUB_URL:
    from ah_restore import restore_from_github_url
    destination = Path.cwd()/"restored_active_v5"/RESUME_GITHUB_URL.rstrip("/").split("/")[-1]
    receipt = restore_from_github_url(RESUME_GITHUB_URL, destination, source_dir=SOURCE_DIR)
    RESUME_RUN_DIR = str(destination)
    print("Verified restored checkpoint:", destination)
if RESUME_RUN_DIR:
    RUN_DIR = Path(RESUME_RUN_DIR).expanduser().resolve()
    CONFIG = json.loads((RUN_DIR/"config.json").read_text())
    if CONFIG.get("schema_version") != "active-hypotheses-5.0":
        raise ValueError("V5 requires a V5 checkpoint. Continue a V4 run with the archived V4 notebook.")
    CONFIG["github"].update(mode=GITHUB_MODE, repository=GITHUB_REPOSITORY,
        branch=GITHUB_BRANCH, results_path=GITHUB_RESULTS_PATH)
    RUN_ID = CONFIG["run_id"]
    print("Resuming stored profile and scientific settings:", CONFIG["profile"])
validate_config(CONFIG)
CONFIG["resolved_budget"] = budget_summary(CONFIG)
display(pd.DataFrame([CONFIG["resolved_budget"]]))
print("Inner GA generations per physical round:", CONFIG["search"]["ga_generations"])
print("Physical rounds per campaign:", CONFIG["search"]["rounds"])
print("Selection policies:", CONFIG["policies"], "| Hypothesis families: 4")
from ah_parameters import parameter_grid_manifest
PARAMETER_GRID = parameter_grid_manifest(CONFIG)
print("Declared functional-parameter priors and quadrature:")
print(json.dumps(CONFIG["functional_parameters"], indent=2))
PRIOR_ROWS = []
for hypothesis, specs in CONFIG["functional_parameters"]["priors"].items():
    for spec in specs:
        PRIOR_ROWS.append({"hypothesis": hypothesis, "parameter": spec["name"],
                           "distribution": spec["distribution"], "lower": spec["bounds"][0],
                           "upper": spec["bounds"][1], "unit": spec["unit"]})
display(pd.DataFrame(PRIOR_ROWS))
print("Parameter-grid identity:", PARAMETER_GRID.get("grid_id", PARAMETER_GRID.get("parameter_grid_id", "see saved manifest")))
PREPARATION = prepare_run(CONFIG, RUN_DIR, source_dir=SOURCE_DIR, resume=bool(RESUME_RUN_DIR))
print("GitHub preflight:",PREPARATION["publication"].get("status"))''')

md('''## 5. Validate before research execution

The algebra tests exercise **both LIGHT and FULL orders**, including causal identity and exact Fourier restriction. The inference checks distinguish scientific and design weights. Additional V5 checks use electrical trajectories to confirm updating of internal thresholds/times and separation of within-family evidence from acquisition compression. Synthetic recovery uses epsilon-mixture selection with an abstract, independently varied feature oracle and five planted cases (four hypotheses plus a missing law); its feature combinations are not asserted to be physically realizable and it makes no DKL-accuracy claim.

Physical smoke checks use FULL coefficient orders and the same physical resolution as the study. Their solver calls are saved separately from the 64/720/2,160 campaign budget. On resume, prior validation results are preserved and these extra evaluations are skipped.''')
code('''from ah_validation import algebra_checks, inference_checks, synthetic_recovery, physical_checks
from ah_parametric import parameter_learning_checks
VALIDATION = {}
if not RESUME_RUN_DIR:
    validation_dir = RUN_DIR/"validation"
    validation_dir.mkdir(exist_ok=True)
    if VALIDATE_MECHANISM:
        VALIDATION["algebra"] = algebra_checks(CONFIG)
        VALIDATION["inference"] = inference_checks(CONFIG)
        VALIDATION["functional_parameters"] = parameter_learning_checks(CONFIG)
        save_json(validation_dir/"mechanism_validation.json",VALIDATION)
        print("Algebra and mixture checks passed")
    if RUN_SYNTHETIC_VALIDATION:
        VALIDATION["synthetic"] = synthetic_recovery(CONFIG,validation_dir)
        display(pd.DataFrame(VALIDATION["synthetic"]["cases"]))
    if VALIDATE_PHYSICS:
        VALIDATION["physical"] = physical_checks(CONFIG,validation_dir)
        display(pd.DataFrame(VALIDATION["physical"]["cases"]))
else:
    print("Resume: preserving existing validation; no repeated smoke experiments.")''')

md('''## 6. Execute the study

This is the research cell. Each inner GA searches under a fixed scientific posterior, fixed design weights, and fixed surrogate. A single selected action is saved before execution. Its actual electrical history is evaluated over the full declared prior grid; the observed damage updates both the internal-parameter distributions and all four family probabilities before the next physical round. Each waveform grammar receives the same per-campaign attempt budget under epsilon-mixture selection.

Publication checkpoints preserve completed work. A lost runtime can lose observations after the latest verified checkpoint; use the printed checkpoint link for restoration. A scientific error and a publication error are recorded separately.''')
code('''RESULT = execute_study(CONFIG, RUN_DIR, source_dir=SOURCE_DIR, resume=bool(RESUME_RUN_DIR))
display(pd.DataFrame(RESULT["summary"]["campaigns"]))
print("Scientific execution:",RESULT["manifest"]["status"])
print("GitHub publication:",RESULT["publication"].get("status"))
if RESULT["publication"].get("results_url"):
    display(Markdown("[Verified results on GitHub]("+RESULT["publication"]["results_url"]+")"))''')

md('''## 7. Inspect the learning path and physical results

The scientific probability and design-weight panels are separate. The parameter figures show posterior means and 95% credible intervals for the internal coefficients, including onset voltage, charge gate and memory time, from one **experimental generation** to the next. One experimental generation selects and evaluates one waveform. Parameters stay frozen during the three LIGHT or five EXTENDED/FULL inner-GA offspring generations, then update after an eligible physical observation. Generation 0 follows shared initialization. Their bands are conditional within-family uncertainty; they are not variability pooled across search seeds. Design information is not reported as realized scientific information. The curves summarize independent search seeds; they are not pooled Bayesian probabilities.

The fixed-time physical front compares SOC and deposition at **600 s**, using learning observations only. Reserved outcomes never enter the reported learning front. Counts and coefficient capacities describe waveform complexity, but do not penalize it in the selection objective.''')
code('''figure_dir=RUN_DIR/"figures"/"discovery_v5"
files=sorted(figure_dir.glob("*.png"))
if not DISPLAY_ALL_FIGURES:
    files=[p for p in files if p.name in {"hold_scientific_vs_design.png","hold_exploration_path.png","hold_hypothesis_influence.png","physical_fronts_600s.png"}]
for path in files:
    print(path.name);display(Image(filename=str(path)))
parameter_dir = RUN_DIR/"figures"/"parameters"
parameter_files = sorted(parameter_dir.glob("*.png"))
if not DISPLAY_ALL_FIGURES:
    first = str(CONFIG["seeds"][0])
    parameter_files = [p for p in parameter_files if p.name in {
        "epsilon_mixture_seed"+first+"_c042_functional_parameters.png",
        "epsilon_mixture_seed"+first+"_c008_functional_parameters.png",
        "epsilon_mixture_seed"+first+"_charge_gated_functional_parameters.png",
        "epsilon_mixture_seed"+first+"_memory_functional_parameters.png",
        "epsilon_mixture_seed"+first+"_calibration_parameters.png"}]
for path in parameter_files:
    print(path.name); display(Image(filename=str(path)))
print("Parameter evolution is shown for every internal coefficient in the default epsilon-mixture campaigns. Set DISPLAY_ALL_FIGURES=True for every seed and individual waveform campaign.")
for name in ["policy_comparison.csv","functional_parameter_history.csv","parameter_resolution_history.csv","heldout_metrics.csv","dkl_response_metrics.csv","dkl_parameter_response_metrics.csv"]:
    path=RUN_DIR/name
    if path.exists():
        print(name)
        try: display(pd.read_csv(path).head(20))
        except pd.errors.EmptyDataError: print("No eligible rows.")''')

md('''## 8. Publication, ZIP and recovery

The run includes exact sources, environment, complete compressed candidate populations, prospective plans, observations, posterior histories, functional-parameter trajectories, full posterior particle weights, exact parameter-feature tensors, all physical traces, selected-waveform lineage, figures and numerical tables. GitHub publication includes integrity information and a receipt. The ZIP is an additional portable copy.

The exporter preserves unrelated repository paths and never force-pushes. Retrying publication does not run the research cell. A restored checkpoint must match the recorded scientific settings, source and supported environment.''')
code('''print(json.dumps({k:v for k,v in RESULT["manifest"].items()
                  if k in {"status","actual_simulator_calls","observations","proposals","wall_seconds"}},indent=2))
archive_path=make_results_zip(RUN_DIR)
display(FileLink(str(archive_path)))
print(json.dumps(RESULT["publication"],indent=2))''')
code('''# Optional: run this cell alone to retry publication or download the ZIP.
RETRY_PUBLICATION = False
DOWNLOAD_ZIP = False
if RETRY_PUBLICATION:
    receipt=publish_results(RUN_DIR,CONFIG,stage="completed")
    print(json.dumps(receipt,indent=2))
if DOWNLOAD_ZIP:
    archive_path=make_results_zip(RUN_DIR)
    try:
        from google.colab import files
        files.download(str(archive_path))
    except ImportError:
        display(FileLink(str(archive_path)))''')

md('''## Interpretation

LIGHT checks the mechanism and connected execution, not a physical winner. EXTENDED and FULL assess the four hypotheses using epsilon-mixture experiments and independently reserved predictions at their declared 40- and 160-generation budgets. A high posterior weight establishes only relative support within the declared bank. The report may conclude that no candidate is adequate or that eligible validation coverage is insufficient. A concentrated posterior on a few parameter nodes can also reveal inadequate numerical resolution; inspect the parameter diagnostics before interpreting a narrow interval.

V5 does not estimate a performance advantage over alternative selection policies. Its same-pool counterfactual scores describe how the design weights affected candidate rankings. Search seeds quantify algorithmic variability, not independent cell replicates. Prospective DKL forecasts and hypothesis calibration are assessed separately.

The scientific bank is intentionally fixed for this study. The epsilon mixture maintains exploratory attention; it cannot guarantee that an adequate model exists in the bank. A revised bank or variable-duration physical domain requires a separately versioned study and a fresh reserved assessment.''')

nb=nbf.v4.new_notebook(cells=cells)
nb.metadata.update(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                   language_info=dict(name='python',version='3.12'),
                   colab=dict(name=NAME,provenance=[]),
                   active_hypothesis_version='5.0.0')
nbf.validate(nb)
nbf.write(nb,OUT/NAME)
print(json.dumps({'notebook':str(OUT/NAME),'cells':len(cells),'bytes':(OUT/NAME).stat().st_size,
                  'sha256':hashlib.sha256((OUT/NAME).read_bytes()).hexdigest(),'colab_url':COLAB},indent=2))

