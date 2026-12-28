"""Joint-acquisition integration tests; synthetic forecasts, no battery solves."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'active_v7'))
from ah_hypotheses import categorical_entropy
from ah_search import _design_scores, _design_row_fields, propose_informative, search_config

INDICES = np.tile(np.arange(2), (4, 1))
NAMES = ['c042', 'c008', 'charge_gated', 'memory']


def config_fixture(weight=.25):
    return {'functional_parameters': {'enabled': True},
            'experiment': {'probe_duration_s': 600., 'current_ref_A': 5., 'time_ref_s': 600.,
                           'threshold': 1., 'charge_gate_Ah': 1.5, 'readout_times_s': [150., 300., 600.]},
            'grammar': {'max_segments': 4, 'min_duration_s': 60., 'max_duration_s': 600.,
                        'max_horizon_s': 600., 'current_bounds_A': [-15., 0.], 'voltage_bounds_V': [3.4, 4.2]},
            'search': {'population_size': 6, 'ga_generations': 1, 'batch_size': 1, 'response_draws': 2,
                       'info_samples': 16, 'finalist_count': 2, 'finalist_info_samples': 32,
                       'finalist_response_draws': 3, 'design_epsilon': .2, 'parameter_information_weight': weight}}


def program(value=4., readout=600.):
    return {'grammar': 'hold', 'segments': [{'mode': 'I', 'duration_s': 600., 'coeff': [-value]}],
            'observation_time_s': readout}


class JointForecast:
    parameter_design_indices = INDICES.copy()
    parameter_grid_id = 'joint-design-fixture'
    _last_projection_fraction = 0.

    def __init__(self, varying_draws=False):
        self.varying_draws = varying_draws

    def predict(self, programs):
        return np.zeros((len(programs), 4)), np.ones((len(programs), 4))

    def valid_probability(self, programs):
        return np.full(len(programs), .7)

    def novelty(self, programs):
        return np.array([p['observation_time_s']/600. for p in programs])

    def sample_parameter_features(self, programs, n_draws, rng):
        # Distinct parameter nodes and optional distinct joint response draws.
        out = np.empty((len(programs), n_draws, 4, 2))
        for i, p in enumerate(programs):
            amplitude = abs(float(p['segments'][0]['coeff'][0]))
            out[i, :, :, :] = .1
            out[i, :, 0, 0] = .8 / (1. + amplitude)
            out[i, :, 3, 1] = amplitude / 5. + .1
            if self.varying_draws:
                out[i] *= np.arange(1, n_draws+1)[:, None, None]
        return out


class JointBank:
    design_indices = INDICES.copy()
    grid_id = 'joint-design-fixture'
    weights = np.array([.1, .2, .3, .4])

    def __init__(self):
        self.received = []

    def design_weights(self, epsilon):
        return (1-epsilon)*self.weights + epsilon/4.

    def information_gain(self, F, rng, n_samples, design_weights, return_details,
                         parameter_information_weight=None):
        F = np.asarray(F)
        assert F.shape[1:] == (4, 2)
        self.received.append(F.copy())
        weight = 0. if parameter_information_weight is None else parameter_information_weight
        hypothesis_raw = F[:, 0, 0]**2
        hypothesis = hypothesis_raw.copy()
        parameter_raw = (F[:, 3, 1]**2 - .02)*(n_samples/16.) if weight else np.zeros(len(F))
        parameter = np.maximum(parameter_raw, 0.)
        terms = hypothesis_raw[:, None]*np.asarray(design_weights)[None, :]
        pterms = parameter_raw[:, None]*np.asarray(design_weights)[None, :]
        return dict(information_nats=hypothesis, raw_information_nats=hypothesis_raw,
                    per_hypothesis_contributions_nats=terms,
                    parameter_information_nats=parameter, raw_parameter_information_nats=parameter_raw,
                    per_hypothesis_parameter_contributions_nats=pterms,
                    per_hypothesis_parameter_information_nats=np.broadcast_to(parameter_raw[:, None], (len(F), 4)),
                    combined_information_nats=hypothesis+weight*parameter,
                    parameter_information_evaluated=bool(weight), parameter_entropy_nats=np.log(2.),
                    per_hypothesis_parameter_entropy_nats=[float(np.log(2.))]*4,
                    combined_information_upper_bound_nats=categorical_entropy(design_weights)+weight*np.log(2.),
                    scientific_weights=self.weights.tolist(), design_weights=np.asarray(design_weights).tolist(),
                    scientific_entropy_nats=categorical_entropy(self.weights), design_entropy_nats=categorical_entropy(design_weights),
                    sample_counts=[n_samples//4]*4, n_samples_requested=n_samples, n_samples_used=n_samples)


class LegacyBank(JointBank):
    def information_gain(self, F, rng, n_samples, design_weights, return_details):
        return super().information_gain(F, rng, n_samples, design_weights, return_details)


def test_joint_scoring_averages_nonlinear_information_after_each_joint_draw():
    cfg = config_fixture(); bank = JointBank(); response = JointForecast(varying_draws=True)
    scored = _design_scores([program(1.), program(10.)], response, bank, cfg, information_seed=7, response_seed=9)
    F = bank.received[0].reshape(2, 2, 4, 2)
    expected_h = np.mean(F[:, :, 0, 0]**2, axis=1)
    expected_parameter = np.maximum(F[:, :, 3, 1]**2-.02, 0.).mean(axis=1)
    np.testing.assert_allclose(scored['active']['information'], expected_h)
    np.testing.assert_allclose(scored['active']['parameter_information'], expected_parameter)
    assert not np.allclose(expected_h, F[:, :, 0, 0].mean(1)**2)
    np.testing.assert_allclose(scored['active']['acquisition'], .7*(expected_h+.25*expected_parameter))
    assert np.argmax(expected_h) == 0
    assert np.argmax(scored['active']['acquisition']) == 1  # Parameter learning can change the choice.
    for i in range(2):
        row = _design_row_fields(scored, i)
        assert row['expected_design_information_nats'] == row['expected_hypothesis_information_nats']
        assert row['expected_combined_design_information_nats'] == pytest.approx(
            row['expected_hypothesis_information_nats']+row['weighted_expected_parameter_information_nats'])
        assert sum(row['parameter_information_contributions'].values())+row['parameter_information_clipping_delta_nats'] == pytest.approx(row['expected_parameter_information_nats'])
        assert sum(row['combined_design_information_contributions'].values())+row['combined_information_clipping_delta_nats'] == pytest.approx(row['expected_combined_design_information_nats'])
        json.dumps(row, allow_nan=False)


def test_zero_weight_preserves_legacy_acquisition_and_call_contract():
    cfg = config_fixture(0.); bank = LegacyBank(); before = bank.weights.copy()
    scored = _design_scores([program(1.), program(10.)], JointForecast(), bank, cfg, information_seed=7, response_seed=9)
    for i in range(2):
        row = _design_row_fields(scored, i)
        assert row['acquisition'] == pytest.approx(.7*row['expected_information_nats'])
        assert row['expected_parameter_information_nats'] == 0.
        assert row['expected_combined_design_information_nats'] == row['expected_information_nats']
        assert not row['parameter_information_evaluated']
    np.testing.assert_array_equal(bank.weights, before)


def test_finalist_reranking_refreshes_every_joint_component():
    cfg = config_fixture(); bank = JointBank(); before = bank.weights.copy()
    _, rows = propose_informative([], set(), JointForecast(), bank, 'hold', cfg, 42, 1)
    finalists = [row for row in rows if row['finalist_reranked']]
    assert len(finalists) == 2
    for row in finalists:
        assert row['information_samples_requested'] == 32
        assert row['response_feature_draws'] == 3
        assert row['expected_parameter_information_nats'] == pytest.approx(2*row['screening_expected_parameter_information_nats'])
        for key in ['expected_hypothesis_information_nats', 'expected_parameter_information_nats',
                    'parameter_information_raw_nats', 'combined_information_raw_nats',
                    'parameter_information_contributions', 'combined_design_information_contributions']:
            assert row[key] == row['finalist_diagnostics'][key]
        assert row['acquisition'] == pytest.approx(.7*row['expected_combined_design_information_nats'])
    chosen = next(row for row in rows if row['selected'])
    assert chosen['selection_reason'] == 'expected_weighted_hypothesis_parameter_information'
    assert 'not a separately run' in chosen['hypothesis_only_rank_scope']
    assert all('screening_hypothesis_only_pool_rank' in row for row in rows)
    np.testing.assert_array_equal(bank.weights, before)
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize('weight', [-.1, np.inf, np.nan])
def test_invalid_parameter_weight_is_rejected(weight):
    with pytest.raises(ValueError, match='parameter_information_weight'):
        search_config(config_fixture(weight))


def test_real_parameter_bank_integrates_with_search_without_posterior_mutation():
    from ah_parametric import ParametricHypothesisBank
    cfg = config_fixture()
    cfg['functional_parameters'].update(nodes_per_hypothesis=16, design_nodes_per_hypothesis=2)
    rng = np.random.default_rng(34)
    features = rng.lognormal(-2., .5, (8, 4, 16))
    y = np.log1p(features[:, 2, 0]/.1)
    full = ParametricHypothesisBank(cfg).fit(features, y)
    bank = full.design_view(2)
    response = JointForecast(varying_draws=True)
    response.parameter_design_indices = bank.design_indices.copy()
    response.parameter_grid_id = bank.grid_id
    before = (full.weights.copy(), full.parameter_weights.copy())
    scored = _design_scores([program(2.)], response, bank, cfg, information_seed=7, response_seed=9)
    row = _design_row_fields(scored, 0)
    assert row['parameter_information_evaluated']
    assert np.isfinite(row['expected_combined_design_information_nats'])
    assert row['acquisition'] == pytest.approx(.7*(row['expected_information_nats']+.25*row['expected_parameter_information_nats']))
    np.testing.assert_array_equal(full.weights, before[0])
    np.testing.assert_array_equal(full.parameter_weights, before[1])

