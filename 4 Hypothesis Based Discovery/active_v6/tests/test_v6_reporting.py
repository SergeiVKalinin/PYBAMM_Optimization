"""Reporting regression checks use synthetic functionals, not battery results."""
from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd

BUILD = Path(__file__).resolve().parents[1]
SOURCE = BUILD / 'active_v6'
if not SOURCE.is_dir():
    SOURCE = BUILD / 'src'
sys.path.insert(0, str(SOURCE))
from ah_parametric import ParametricHypothesisBank
from ah_reporting import write_progress
from ah_v3_reports import extended_report


def _fixture(tmp_path):
    from ah_run import make_config
    cfg = make_config('LIGHT')
    cfg['resolved_budget'] = {'planned_candidate_attempts': 64}
    journal = SimpleNamespace(run_dir=tmp_path, records=[], proposals=[], history=[], manifest={'status': 'running'})
    (tmp_path / 'figures').mkdir()
    rng = np.random.default_rng(12)
    features = rng.lognormal(-1., .6, (10, 4, 1024))
    y = np.log1p(features[:, 2, 0])
    for family in cfg['grammars']:
        campaign = family + '_seed42_epsilon_mixture'
        for generation in (0, 1, 2):
            count = 6 + generation
            bank = ParametricHypothesisBank(cfg).fit(features[:count], y[:count])
            row = bank.snapshot()
            row.update(campaign=campaign, round=generation, n_learning=count)
            journal.history.append(row)
            if not generation:
                continue
            selection = dict(selected=True, campaign=campaign, round=generation, candidate_id=campaign + '_proposal' + str(generation),
                             acquisition=.1, predicted_validity=.9, selection_reason='expected_design_hypothesis_information',
                             design_information_contributions=dict(zip(bank.names, [.01, .02, .03, .04])),
                             scientific_weights_before=bank.weights.tolist(), design_weights_before=bank.design_weights(.2).tolist())
            journal.proposals.append(selection)
            journal.records.append(dict(candidate_id=campaign + '_round' + str(generation),
                                        campaign=campaign, campaign_grammar=family, grammar=family, seed=42,
                                        policy='epsilon_mixture', stage='active', round=generation,
                                        eligible_damage=True, actual_simulation=False, status='synthetic_reporting_fixture',
                                        protocol={'grammar': family, 'segments': [{'mode': 'I', 'duration_s': 600., 'coeff': [-4.]}]},
                                        selection=selection, final_soc=.5 + generation / 10,
                                        gross_observation_mAh=.1 * generation, gross_mAh=.1 * generation,
                                        realized_information_nats=.01, observation_time_s=600.))
    summary = {'campaigns': [{'campaign': family + '_seed42_epsilon_mixture', 'leading_hypothesis': 'charge_gated',
                             'conclusion_status': 'synthetic_reporting_fixture',
                             'relative_model_probabilities': dict(zip(bank.names, bank.weights.tolist()))}
                            for family in cfg['grammars']]}
    return cfg, journal, summary


def test_progress_empty_and_then_all_parameters_without_mutation(tmp_path):
    cfg, journal, _ = _fixture(tmp_path)
    state = copy.deepcopy((journal.records, journal.proposals, journal.history))
    progress = write_progress(journal, cfg)
    assert len(progress['campaigns']) == 4
    assert {row['generation'] for row in progress['campaigns']} == {2}
    assert all((tmp_path / name).stat().st_size > 1000 for name in progress['figures'])
    table = pd.read_csv(tmp_path / 'progress_parameter_history.csv')
    assert len(table[['hypothesis', 'parameter']].drop_duplicates()) == 10
    assert len(table['campaign'].unique()) == 4
    assert (table['low95'] <= table['high95']).all()
    assert state == (journal.records, journal.proposals, journal.history)
    empty = SimpleNamespace(run_dir=tmp_path, records=[], proposals=[], history=[], manifest={'status': 'prepared'})
    result = write_progress(empty, cfg)
    assert result['campaigns'] == [] and result['figures'] == []


def test_active_only_decision_report_keeps_hypothesis_contributions(tmp_path):
    cfg, journal, summary = _fixture(tmp_path)
    result = extended_report(journal, cfg, summary)
    decisions = pd.read_csv(tmp_path / result['decisions'])
    assert not any('counterfactual' in name for name in decisions)
    assert len(decisions) == 8
    np.testing.assert_allclose(decisions[['design_contribution_' + name for name in ('c042', 'c008', 'charge_gated', 'memory')]].sum(axis=1), .1)
    np.testing.assert_allclose(decisions[['q_before_' + name for name in ('c042', 'c008', 'charge_gated', 'memory')]].sum(axis=1), 1.)
    assert (tmp_path / 'campaign_summary.csv').is_file()
    assert not (tmp_path / 'policy_comparison.csv').exists()
    assert len(result['figures']) == 13
    assert all((tmp_path / result['figure_folder'] / name).stat().st_size > 1000 for name in result['figures'])


def test_built_notebook_is_light_by_default_and_self_contained(tmp_path):
    spec = importlib.util.spec_from_file_location('v6_builder', BUILD / 'build_notebook.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    output = tmp_path / module.NAME
    notebook = module.build(SOURCE, output)
    import nbformat
    nbformat.validate(nbformat.read(output, as_version=4))
    code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    for cell in code_cells:
        compile(''.join(cell['source']), cell['id'], 'exec')
        assert cell['execution_count'] is None and cell['outputs'] == []
    implementation = [cell for cell in code_cells
                      if ''.join(cell['source']).startswith('# V6 implementation: ')]
    assert len(implementation) >= 15
    assert all(not cell['metadata'].get('collapsed', False) for cell in code_cells)
    settings = ''.join(code_cells[0]['source'])
    assert 'RUN_PROFILE = "LIGHT"' in settings
    assert '["LIGHT", "MEDIUM", "FULL", "HEAVY"]' in settings
    assert 'EXTENDED' not in settings
    assert 'RUN_COMPARISONS' not in settings and 'DESIGN_EPSILON' not in settings
    visible_code = '\n'.join(''.join(cell['source']) for cell in code_cells)
    assert '_EMBEDDED_SOURCE' not in visible_code
    assert 'from ah_' not in visible_code and 'import ah_' not in visible_code
    assert 'class ParametricHypothesisBank(HypothesisBank)' in visible_code
    assert 'def execute_study(' in visible_code
    assert 'NOTEBOOK_CODE = capture_notebook_code()' in visible_code
