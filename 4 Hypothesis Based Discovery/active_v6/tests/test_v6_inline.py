"""Regression checks for the ordinary-code notebook, without a battery solve.

The important translation risks are shared global names, local-import scoping,
definition order, and capturing the visible cells for inert run provenance.
"""
from __future__ import annotations

import ast
import builtins
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

BUILD = Path(__file__).resolve().parents[1]
SOURCE = BUILD / "active_v6"
if not SOURCE.is_dir():
    SOURCE = BUILD / "src"


@pytest.fixture(scope="module")
def built_notebook(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("_v6_inline_builder", BUILD / "build_notebook.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    path = tmp_path_factory.mktemp("inline-notebook") / builder.NAME
    notebook = builder.build(SOURCE, path)
    return notebook, path


def implementation_cells(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            and "".join(cell["source"]).startswith("# V6 implementation: ")]


@pytest.fixture(scope="module")
def inline_namespace(built_notebook):
    module = ModuleType("_v6_inline_definitions")
    sys.modules[module.__name__] = module
    try:
        for source in implementation_cells(built_notebook[0]):
            exec(compile(source, source.splitlines()[0], "exec"), module.__dict__)
        yield module.__dict__
    finally:
        sys.modules.pop(module.__name__, None)


def test_notebook_contains_visible_definitions_without_source_bootstrap(built_notebook):
    notebook, path = built_notebook
    import nbformat
    nbformat.validate(nbformat.read(path, as_version=4))
    visible_names = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, cell["id"], "exec")
        tree = ast.parse(source)
        visible_names.update(node.name for node in tree.body
                             if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
        assert not cell["metadata"].get("collapsed")
        assert not cell["metadata"].get("jupyter", {}).get("source_hidden")
        assert "%%writefile" not in source
        assert "_EMBEDDED_SOURCE" not in source
        assert "_SOURCE_HASHES" not in source
        # GitHub's API encodes result-file blobs as base64. Decoding those data
        # is legitimate; a source bootstrap would need dynamic execution.
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("ah_")
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("ah_") for alias in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"exec", "eval", "compile"}
    assert {"execute_study", "propose_informative", "fit_response_dkl",
            "ParametricHypothesisBank", "evaluate_protocol", "publish_results",
            "capture_notebook_code"} <= visible_names


def test_no_project_modules_are_required_in_an_isolated_interpreter(built_notebook):
    # The harness executes the visible code cells, exactly as a notebook kernel
    # does. There is no source execution helper inside the generated notebook.
    script = r'''
import builtins, json, sys
notebook = json.load(open(sys.argv[1]))
original_import = builtins.__import__
def import_external(name, *args, **kwargs):
    if name.startswith("ah_"):
        raise AssertionError("Notebook tried to import a project module: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = import_external
namespace = {"__name__": "__main__"}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        code = "".join(cell["source"])
        if code.startswith("# V6 implementation: "):
            exec(compile(code, cell["id"], "exec"), namespace)
config = namespace["make_config"]("LIGHT")
namespace["validate_config"](config)
namespace["algebra_checks"](config, repetitions=1)
namespace["inference_checks"](config)
assert namespace["parameter_learning_checks"](config)["passed"]
assert not any(name.startswith("ah_") for name in sys.modules)
print("All ordinary cells and core mechanism checks passed without project imports")
'''
    result = subprocess.run([sys.executable, "-I", "-c", script, str(built_notebook[1])],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "without project imports" in result.stdout


def test_collision_resolution_and_duration_shadowing_preserve_functionals(inline_namespace):
    ns = inline_namespace
    assert ns["COMMAND_FEATURE_NAMES"] == ("peak", "linear", "threshold", "time")
    assert ns["HYPOTHESIS_FEATURE_NAMES"] == ("c042", "c008", "charge_gated", "memory")
    assert ns["REPORT_HYPOTHESIS_NAMES"] == ns["DISCOVERY_HYPOTHESIS_NAMES"]
    config = ns["make_config"]("LIGHT")
    for family in config["grammars"]:
        protocol = ns["normalize_program"]({"grammar": family, "segments": [
            ns["constant_segment"]("I", 300., -6., family, config),
            ns["constant_segment"]("I", 300., -12., family, config)]}, config)
        protocol["observation_time_s"] = 600.
        # 0.5 Ah then 1.0 Ah: the gate is reached only at the endpoint.
        assert ns["known_current_gate"](protocol, config) == pytest.approx(0., abs=1e-12)
        config["experiment"]["charge_gate_Ah"] = .75
        # The second segment reaches the threshold after 75 seconds.
        expected = (12. / 5.) ** 2 * 225. / 3600.
        assert ns["known_current_gate"](protocol, config) == pytest.approx(expected, abs=1e-12)
        config["experiment"]["charge_gate_Ah"] = 1.5
    trace = {"t_s": np.array([0., 300., 600.]), "I_A": np.array([-6., -9., -12.]),
             "V_V": np.array([3.7, 3.95, 4.1])}
    result = ns["extract_hypothesis_features"](trace, config)
    assert result["feature_names"] == list(ns["HYPOTHESIS_FEATURE_NAMES"])
    assert np.isfinite(result["features"]).all()


def test_inline_parameter_posteriors_match_development_modules(inline_namespace, monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE))
    from ah_parametric import ParametricHypothesisBank
    ns = inline_namespace
    config = ns["make_config"]("LIGHT")
    config["functional_parameters"]["nodes_per_hypothesis"] = 128
    features = np.random.default_rng(7).lognormal(-1., .6, size=(9, 4, 128))
    outcomes = 1.2 * np.log1p(features[:, 2, 31] / .1)
    reference = ParametricHypothesisBank(config).fit(features, outcomes)
    # Also reject any late imports while using the notebook definitions.
    original_import = builtins.__import__
    def import_external(name, *args, **kwargs):
        if name.startswith("ah_"):
            raise AssertionError("A visible function still requires a project module")
        return original_import(name, *args, **kwargs)
    with monkeypatch.context() as guard:
        guard.setattr(builtins, "__import__", import_external)
        actual = ns["ParametricHypothesisBank"](config).fit(features, outcomes)
    np.testing.assert_array_equal(actual.weights, reference.weights)
    np.testing.assert_array_equal(actual.parameter_weights, reference.parameter_weights)
    np.testing.assert_array_equal(actual.design_indices, reference.design_indices)
    np.testing.assert_array_equal(actual.design_weights(.2), reference.design_weights(.2))


@pytest.mark.parametrize("profile,hours,rounds,attempts", [
    ("LIGHT", .5, 8, 64), ("MEDIUM", 2, 20, 480),
    ("FULL", 12, 120, 1680), ("HEAVY", 24, 240, 3120),
])
def test_inline_profiles_preserve_budgets(inline_namespace, profile, hours, rounds, attempts):
    ns = inline_namespace
    config = ns["make_config"](profile)
    ns["validate_config"](config)
    assert config["runtime"]["budget_seconds"] == hours * 3600
    assert config["search"]["rounds"] == rounds
    assert config["policies"] == ["epsilon_mixture"]
    assert ns["budget_summary"](config)["planned_candidate_attempts"] == attempts


def test_history_capture_records_latest_cells_as_inert_text(built_notebook, inline_namespace, monkeypatch):
    ns = inline_namespace
    cells = implementation_cells(built_notebook[0])
    markers = [cell.splitlines()[0].removeprefix("# V6 implementation: ") for cell in cells]
    assert markers == ns["IMPLEMENTATION_CELL_ORDER"]
    changed = cells[2].rstrip() + "\n# An executed user edit belongs in provenance.\n"
    history = ["", "print('unrelated setup')", *cells, changed]
    shell = SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=history))
    monkeypatch.setitem(ns, "get_ipython", lambda: shell)
    result = ns["capture_notebook_code"]()
    assert result.count("# An executed user edit belongs in provenance.") == 1
    assert "print('unrelated setup')" not in result
    expected = [source.strip() + "\n" for source in cells]
    expected[2] = changed.strip() + "\n"
    assert result == "\n\n".join(expected)


def test_history_capture_requires_every_executed_definition(built_notebook, inline_namespace, monkeypatch):
    ns = inline_namespace
    cells = implementation_cells(built_notebook[0])
    shell = SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=cells[1:]))
    monkeypatch.setitem(ns, "get_ipython", lambda: shell)
    with pytest.raises(RuntimeError, match="Missing: grammar-01"):
        ns["capture_notebook_code"]()
    # A kernel exposing only In still supports the same plain history contract.
    shell = SimpleNamespace(user_ns={"In": cells})
    assert ns["capture_notebook_code"]() == "\n\n".join(cell.strip() + "\n" for cell in cells)
