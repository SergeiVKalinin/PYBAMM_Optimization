"""Epsilon-mixture decision paths and physical diagnostics for V6."""
from __future__ import annotations
import numpy as np
import pandas as pd

NAMES = ['c042', 'c008', 'charge_gated', 'memory']
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']


def _entropy(p):
    p = np.asarray(p, float)
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def _nondominated(x):
    """Maximize endpoint SOC and minimize deposition; diagnostic only."""
    x = np.asarray(x, float)
    return np.array([not np.any((x[:, 0] >= row[0]) & (x[:, 1] <= row[1]) &
                    ((x[:, 0] > row[0]) | (x[:, 1] < row[1]))) for row in x], bool)


def extended_report(journal, cfg, summary):
    """Save the actual epsilon-mixture decisions, without unused policy panels."""
    import matplotlib.pyplot as plt
    from ah_reporting import save_json
    folder = journal.run_dir / 'figures' / 'discovery_v6'
    folder.mkdir(parents=True, exist_ok=True)
    records = journal.records
    campaign_meta = {}
    for record in records:
        campaign_meta.setdefault(record['campaign'], dict(
            grammar=record.get('campaign_grammar', record.get('grammar')),
            policy='epsilon_mixture', seed=record.get('seed')))
    history = []
    for row in journal.history:
        p = np.asarray(row['weights'], float)
        q = np.asarray(row['design_weights'], float)
        item = dict(campaign=row['campaign'], round=row['round'],
                    n_learning=row.get('n_learning'), **campaign_meta.get(row['campaign'], {}),
                    scientific_entropy_nats=_entropy(p), design_entropy_nats=_entropy(q),
                    design_epsilon=cfg['search']['design_epsilon'])
        for name, posterior, design in zip(NAMES, p, q):
            item['p_' + name], item['q_' + name] = posterior, design
        history.append(item)
    hist = pd.DataFrame(history)
    hist.to_csv(journal.run_dir / 'scientific_and_design_history.csv', index=False)
    selections = {(row['campaign'], int(row['round'])): row for row in journal.proposals if row.get('selected')}
    choices = []
    horizon = float(cfg['experiment']['probe_duration_s'])
    for record in records:
        if record.get('stage') != 'active':
            continue
        segments = record['protocol']['segments']
        selection = record.get('selection') or selections.get((record['campaign'], int(record['round'])), {})
        item = dict(campaign=record['campaign'], round=record['round'], candidate_id=record['candidate_id'],
                    **campaign_meta[record['campaign']], eligible=bool(record.get('eligible_damage')),
                    status=record.get('status'), observation_time_s=record.get('observation_time_s'),
                    segment_count=len(segments), current_segments=sum(s['mode'] == 'I' for s in segments),
                    voltage_segments=sum(s['mode'] == 'V' for s in segments),
                    shape_coefficients=sum(len(s['coeff']) for s in segments),
                    voltage_time_fraction=sum(float(s['duration_s']) for s in segments if s['mode'] == 'V') / horizon,
                    gross_observation_mAh=record.get('gross_observation_mAh'),
                    gross_600s_mAh=record.get('gross_mAh'), final_soc=record.get('final_soc'),
                    acquisition=selection.get('acquisition'), predicted_validity=selection.get('predicted_validity'),
                    realized_scientific_KL_nats=record.get('realized_information_nats'),
                    selection_reason=record.get('selection_reason'), operator=selection.get('operator'),
                    physical_observation_id=record.get('physical_observation_id', record['candidate_id']))
        for key, value in selection.items():
            if any(word in key for word in ('rank', 'information', 'epsilon')) and not isinstance(value, (dict, list)):
                item[key] = value
        for key, prefix in [('scientific_weights_before', 'p_before_'), ('design_weights_before', 'q_before_')]:
            for name, value in zip(NAMES, selection.get(key, [])):
                item[prefix + name] = value
        contributions = selection.get('design_information_contributions', [])
        if isinstance(contributions, dict):
            contributions = [contributions.get(name) for name in NAMES]
        for name, value in zip(NAMES, contributions):
            item['design_contribution_' + name] = value
        choices.append(item)
    decisions = pd.DataFrame(choices)
    for name in ['acquisition', 'predicted_validity', 'realized_scientific_KL_nats',
                 'gross_observation_mAh', 'gross_600s_mAh', 'final_soc']:
        if name in decisions:
            decisions[name] = pd.to_numeric(decisions[name], errors='coerce')
    decisions.to_csv(journal.run_dir / 'discovery_decisions.csv', index=False)
    images = []
    for family in cfg['grammars']:
        part = hist[(hist.grammar == family) & (hist['round'] >= 0)] if len(hist) else hist
        if len(part):
            fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
            for axis, prefix, label in zip(axes[:2], ('p_', 'q_'), ('Scientific probability', 'Design weight')):
                for name, color in zip(NAMES, COLORS):
                    values = part.groupby('round')[prefix + name].agg(['mean', 'min', 'max'])
                    axis.plot(values.index, values['mean'], color=color, label=name)
                    axis.fill_between(values.index, values['min'], values['max'], color=color, alpha=.12)
                axis.set(ylabel=label, ylim=(-.02, 1.02)); axis.grid(alpha=.2)
            for key, color, label in [('scientific_entropy_nats', '#333333', 'Scientific entropy'),
                                       ('design_entropy_nats', '#0072B2', 'Design entropy')]:
                values = part.groupby('round')[key].mean()
                axes[2].plot(values.index, values, color=color, label=label)
            axes[0].legend(ncol=4, fontsize=8)
            axes[2].set(xlabel='Experimental generation', ylabel='Entropy [nats]')
            axes[2].legend(fontsize=8); axes[2].grid(alpha=.2)
            fig.suptitle(f'{family}: scientific support and design attention\nMean and range across search seeds; Bayesian posteriors remain separate')
            fig.tight_layout(); name = f'{family}_scientific_vs_design.png'
            fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
        part = decisions[decisions.grammar == family] if len(decisions) else decisions
        if len(part):
            fig, axes = plt.subplots(2, 2, figsize=(11, 7))
            metrics = [('segment_count', 'Segments'), ('voltage_time_fraction', 'Voltage-controlled time fraction'),
                       ('acquisition', 'Design acquisition [nats]'), ('gross_observation_mAh', 'Measured deposition [mAh]')]
            for axis, (key, label) in zip(axes.flat, metrics):
                for seed, values in part.groupby('seed'):
                    values = values.sort_values('round')
                    axis.plot(values['round'], values[key], lw=1.2, label=f'Seed {int(seed)}')
                axis.set(xlabel='Experimental generation', ylabel=label); axis.grid(alpha=.2)
            axes[0, 0].legend(fontsize=8)
            fig.suptitle(f'{family}: selected waveform path')
            fig.tight_layout(); name = f'{family}_exploration_path.png'
            fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
            contribution_columns = ['design_contribution_' + name for name in NAMES]
            if all(key in part for key in contribution_columns):
                fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
                for name, color in zip(NAMES, COLORS):
                    values = part.groupby('round')['design_contribution_' + name].mean()
                    axes[0].plot(values.index, values, color=color, label=name)
                    weights = part.groupby('round')['q_before_' + name].mean()
                    axes[1].plot(weights.index, weights, color=color, label=name)
                axes[0].axhline(0, color='#555555', lw=.5)
                axes[0].set(ylabel='Weighted information contribution [nats]')
                axes[1].set(ylabel='Design weight before selection', xlabel='Experimental generation', ylim=(-.02, 1.02))
                for axis in axes:
                    axis.legend(ncol=4, fontsize=8); axis.grid(alpha=.2)
                fig.suptitle(f'{family}: hypothesis contributions to selected experiments\nMean across search seeds; epsilon-mixture policy only')
                fig.tight_layout(); name = f'{family}_hypothesis_influence.png'
                fig.savefig(folder / name, dpi=150); plt.close(fig); images.append(name)
    front_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, family in zip(axes.flat, cfg['grammars']):
        candidates = [record for record in records if record.get('stage') != 'heldout' and record.get('eligible_damage')
                      and record.get('campaign_grammar', record.get('grammar')) == family
                      and np.isfinite(record.get('final_soc', np.nan)) and np.isfinite(record.get('gross_mAh', np.nan))]
        unique = {record.get('physical_program_key', record['candidate_id']): record for record in candidates}
        candidates = list(unique.values())
        if candidates:
            points = np.array([[record['final_soc'], record['gross_mAh']] for record in candidates])
            mask = _nondominated(points)
            axis.scatter(points[:, 0] * 100, points[:, 1], s=12, alpha=.18)
            front = points[mask]; front = front[np.argsort(front[:, 0])]
            axis.plot(front[:, 0] * 100, front[:, 1], 'o-', ms=4)
            for record in np.asarray(candidates, dtype=object)[mask]:
                front_rows.append(dict(grammar=family, candidate_id=record['candidate_id'], final_soc=record['final_soc'],
                                       gross_600s_mAh=record['gross_mAh'], stage=record['stage'], seed=record.get('seed')))
        axis.set(title=family, xlabel='SOC at 600 s [%]', ylabel='Gross deposition at 600 s [mAh]'); axis.grid(alpha=.2)
    fig.suptitle('Observed physical fronts: learning data only\nDescriptive union across search seeds; reserved outcomes excluded')
    fig.tight_layout(); fig.savefig(folder / 'physical_fronts_600s.png', dpi=150); plt.close(fig)
    images.append('physical_fronts_600s.png')
    pd.DataFrame(front_rows).to_csv(journal.run_dir / 'physical_fronts_600s.csv', index=False)
    campaign_rows = []
    for row in summary['campaigns']:
        physical = [record for record in records if record['campaign'] == row['campaign'] and record.get('stage') == 'active']
        campaign_rows.append(dict(campaign=row['campaign'], **campaign_meta.get(row['campaign'], {}),
                                 adaptive_attempts=len(physical), eligible_adaptive=sum(bool(record.get('eligible_damage')) for record in physical),
                                 leader=row['leading_hypothesis'], conclusion=row['conclusion_status'],
                                 max_scientific_probability=max(row['relative_model_probabilities'].values()),
                                 heldout_eligible=sum(bool(record.get('eligible_damage')) for record in records
                                                      if record['campaign'] == row['campaign'] and record.get('stage') == 'heldout')))
    pd.DataFrame(campaign_rows).to_csv(journal.run_dir / 'campaign_summary.csv', index=False)
    result = dict(default_design_epsilon=cfg['search']['design_epsilon'], planned_budget=cfg.get('resolved_budget'),
                  candidate_populations='candidate_pools/*.jsonl.gz; indexed by candidate_pool_index.jsonl',
                  scientific_vs_design='scientific_and_design_history.csv', decisions='discovery_decisions.csv',
                  campaign_summary='campaign_summary.csv', figure_folder='figures/discovery_v6', figures=images,
                  observations_are='Deterministic simulator observations; search seeds are algorithmic replicates.',
                  information_note='Design information and realized scientific KL use different probability states.',
                  complexity_note='Orders are fixed; waveform complexity and physical fronts are diagnostics, not rewards.')
    save_json(journal.run_dir / 'discovery_diagnostics.json', result)
    lines = ['# V6 epsilon-mixture hypothesis discovery', '',
             'Scientific probabilities and numerical functional parameters are updated from eligible learning observations. ',
             'Design weights use q = 0.8 p + 0.05 for each hypothesis.', '',
             '| Campaign | Leader | Assessment |', '| --- | --- | --- |']
    lines += [f"| {row['campaign']} | {row['leader']} | {row['conclusion']} |" for row in campaign_rows]
    lines += ['', '## Outputs', '',
              '- scientific_and_design_history.csv: posterior probabilities and prospective design weights.',
              '- discovery_decisions.csv: acquisition contributions, waveform complexity, and measured outcomes.',
              '- campaign_summary.csv: actual generations, eligible observations, and held-out conclusions.',
              '- heldout_metrics.csv and dkl_response_metrics.csv: reserved predictive checks.',
              '- physical_fronts_600s.csv: learning-only endpoint SOC/deposition fronts.',
              '- candidate_pool_index.jsonl: complete compressed candidate populations and hashes.', '',
              'LIGHT checks execution. Relative posterior dominance alone does not establish a physical law.']
    (journal.run_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result
