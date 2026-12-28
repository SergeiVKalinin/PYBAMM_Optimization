"""Selection audit and parameter-phase graphics from synthetic saved records."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'active_v7'))
from ah_reporting import _parameter_phase_comparison, write_progress
from ah_v3_reports import decision_history, extended_report
from test_v7_parameter_design import config_fixture, JointBank, JointForecast, program, NAMES
from ah_search import _design_scores, _design_row_fields


def reporting_fixture(tmp_path):
    cfg = config_fixture(); cfg.update(profile='LIGHT', seeds=[42], grammars=['hold'], resolved_budget={})
    journal = SimpleNamespace(run_dir=tmp_path, records=[], proposals=[], history=[], manifest={'status': 'synthetic_test'})
    (tmp_path/'figures').mkdir()
    bank = JointBank()
    campaign = 'hold_seed42_epsilon_mixture'
    for generation in [0, 1, 2]:
        journal.history.append(dict(campaign=campaign, round=generation, n_learning=6+generation,
                                    weights=bank.weights.tolist(), design_weights=bank.design_weights(.2).tolist(), models=[]))
        if generation == 0:
            continue
        p = program(3.+generation)
        scored = _design_scores([p], JointForecast(), bank, cfg, information_seed=7+generation, response_seed=20)
        selected = _design_row_fields(scored, 0)
        selected.update(campaign=campaign, round=generation, candidate_id='choice'+str(generation), selected=True,
                        selection_reason='expected_weighted_hypothesis_parameter_information', screening_hypothesis_only_pool_rank=3)
        journal.proposals.append(selected)
        journal.records.append(dict(campaign=campaign, campaign_grammar='hold', grammar='hold', seed=42,
                                    round=generation, candidate_id='evaluated'+str(generation), stage='active',
                                    selection=selected, selection_reason=selected['selection_reason'], protocol=p,
                                    eligible_damage=True, status='synthetic_reporting_fixture', observation_time_s=600.,
                                    final_soc=.5+generation/10, gross_observation_mAh=.1*generation,
                                    gross_mAh=.1*generation, realized_information_nats=.01))
    summary = {'campaigns': [dict(campaign=campaign, leading_hypothesis='memory', conclusion_status='synthetic_test',
                                 relative_model_probabilities=dict(zip(NAMES, bank.weights)))]}
    return cfg, journal, summary


def test_decision_audit_keeps_hypothesis_parameter_and_combined_terms_separate(tmp_path):
    cfg, journal, summary = reporting_fixture(tmp_path)
    before = copy.deepcopy((journal.records, journal.proposals, journal.history))
    result = extended_report(journal, cfg, summary)
    frame = pd.read_csv(tmp_path/result['decisions'])
    np.testing.assert_allclose(frame.expected_design_information_nats, frame.expected_hypothesis_information_nats)
    np.testing.assert_allclose(frame.expected_combined_design_information_nats,
                               frame.expected_hypothesis_information_nats+frame.weighted_expected_parameter_information_nats)
    np.testing.assert_allclose(frame.acquisition, frame.predicted_validity*frame.expected_combined_design_information_nats)
    np.testing.assert_allclose(frame[['parameter_contribution_'+h for h in NAMES]].sum(axis=1)+frame.parameter_information_clipping_delta_nats,
                               frame.expected_parameter_information_nats)
    np.testing.assert_allclose(frame[['combined_design_contribution_'+h for h in NAMES]].sum(axis=1)+frame.combined_information_clipping_delta_nats,
                               frame.expected_combined_design_information_nats)
    images = [name for name in result['figures'] if name.endswith('_acquisition_decomposition.png')]
    assert len(images) == 1
    image = Image.open(tmp_path/result['figure_folder']/images[0]).convert('RGB')
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert 'not a physically evaluated' in result['same_pool_rank_note']
    assert before == (journal.records, journal.proposals, journal.history)


def test_checkpoint_keeps_joint_decomposition_and_does_not_fit_or_change_evidence(tmp_path):
    cfg, journal, _ = reporting_fixture(tmp_path)
    before = copy.deepcopy(journal.history)
    result = write_progress(journal, cfg)
    assert 'figures/progress_acquisition_decomposition.png' in result['figures']
    frame = pd.read_csv(tmp_path/result['acquisition_components'])
    assert len(frame) == 2
    assert (frame.weighted_expected_parameter_information_nats > 0).all()
    assert journal.history == before


def test_phase_comparison_includes_prior_and_transforms_summary_positions(tmp_path):
    folder = tmp_path/'figures'; folder.mkdir()
    rows = []
    values = [('charge_gated', 'charge_gate_Ah', 'Ah', 'uniform', 0., 2.5,
               [(1.25, 1.25, .0625, 2.4375), (.07, .065, .015, .13), (.061, .06, .02, .10)]),
              ('memory', 'memory_tau_s', 's', 'loguniform', 15., 1200.,
               [(270., 134., 16.7, 1074.), (24., 21., 15.2, 50.), (19., 17., 15.2, 30.)])]
    for grammar in ['hold', 'ramp']:
        for h, parameter, unit, distribution, low, high, states in values:
            for generation, state in zip([-1, 0, 3], states):
                rows.append(dict(campaign=grammar+'_seed42_epsilon_mixture', grammar=grammar, seed=42, policy='epsilon_mixture',
                                 hypothesis=h, parameter=parameter, generation=generation, round=generation,
                                 unit=unit, prior_distribution=distribution, prior_low=low, prior_high=high,
                                 mean=state[0], median=state[1], low95=state[2], high95=state[3]))
    parameters = pd.DataFrame(rows); before = parameters.copy(deep=True)
    names = _parameter_phase_comparison(parameters, folder, tmp_path)
    assert names == ['prior_initial_final.png']
    frame = pd.read_csv(tmp_path/'functional_parameter_phase_summary.csv')
    assert set(frame.phase) == {'Prior', 'Initialization', 'Latest'}
    assert len(frame) == 12
    memory = frame[(frame.parameter == 'memory_tau_s') & (frame.phase == 'Latest')]
    np.testing.assert_allclose(memory.prior_coordinate_mean, np.log(19./15.)/np.log(1200./15.))
    np.testing.assert_allclose(memory.prior_coordinate_median, np.log(17./15.)/np.log(1200./15.))
    assert (memory.prior_coordinate_mean > memory.prior_coordinate_median).all()
    assert Image.open(folder/names[0]).convert('RGB').getpixel((0, 0)) == (255, 255, 255)
    pd.testing.assert_frame_equal(parameters, before)

