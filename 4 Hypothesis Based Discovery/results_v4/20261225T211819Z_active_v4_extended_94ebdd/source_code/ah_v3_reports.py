"""Design-weight, waveform-path and matched-budget reports for active V4."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = ['c042', 'c008', 'charge_gated', 'memory']
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']


def _entropy(p):
    p = np.asarray(p, float)
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def _nondominated(x):
    # Maximize SOC, minimize deposition; no filtering by charging target.
    x = np.asarray(x, float)
    return np.array([not np.any((x[:, 0] >= r[0]) & (x[:, 1] <= r[1]) &
                    ((x[:, 0] > r[0]) | (x[:, 1] < r[1]))) for r in x], bool)


def extended_report(journal, cfg, summary):
    import matplotlib.pyplot as plt
    from ah_reporting import save_json
    folder = journal.run_dir / 'figures' / 'discovery_v4'
    folder.mkdir(parents=True, exist_ok=True)
    records, rows = journal.records, []
    campaign_meta = {}
    for r in records:
        campaign_meta.setdefault(r['campaign'], dict(
            grammar=r.get('campaign_grammar', r.get('grammar')),
            policy=r.get('policy', 'unknown'), seed=r.get('seed')))
    for r in journal.history:
        p = np.asarray(r['weights'], float)
        q = np.asarray(r.get('design_weights', p), float)
        meta = campaign_meta.get(r['campaign'], {})
        item = dict(campaign=r['campaign'], round=r['round'],
                    n_learning=r.get('n_learning'), **meta,
                    scientific_entropy_nats=_entropy(p),
                    design_entropy_nats=_entropy(q),
                    design_epsilon=r.get('design_epsilon', 0.))
        for h, a, b in zip(NAMES, p, q):
            item['p_'+h], item['q_'+h] = a, b
        rows.append(item)
    hist = pd.DataFrame(rows)
    hist.to_csv(journal.run_dir / 'scientific_and_design_history.csv', index=False)
    selected = {r.get('candidate_id'): r for r in journal.proposals}
    choices = []
    for r in records:
        if r.get('stage') != 'active':
            continue
        p = r.get('protocol', {})
        segments = p.get('segments', [])
        modes = [s['mode'] for s in segments]
        selection = r.get('selection') or selected.get(r['candidate_id'], {})
        # Selection IDs may be candidate-pool IDs while observation IDs are
        # campaign-round IDs; use the unique round identity if necessary.
        if not selection:
            selection = next((x for x in journal.proposals if x.get('selected')
                              and x.get('campaign') == r['campaign']
                              and x.get('round') == r['round']), {})
        item = dict(campaign=r['campaign'], round=r['round'], candidate_id=r['candidate_id'],
                    **campaign_meta[r['campaign']],
                    eligible=bool(r.get('eligible_damage')),
                    status=r.get('status'), observation_time_s=r.get('observation_time_s'),
                    segment_count=len(segments), current_segments=modes.count('I'),
                    voltage_segments=modes.count('V'),
                    shape_coefficients=sum(len(s.get('coeff', [])) for s in segments),
                    phase_parameters=sum(2 for s in segments if 'phase' in s),
                    voltage_time_fraction=sum(float(s['duration_s']) for s in segments if s['mode']=='V') / 600.,
                    gross_observation_mAh=r.get('gross_observation_mAh'),
                    gross_600s_mAh=r.get('gross_mAh'), final_soc=r.get('final_soc'),
                    acquisition=r.get('acquisition', selection.get('acquisition')),
                    predicted_validity=r.get('predicted_validity', selection.get('predicted_validity')),
                    realized_scientific_KL_nats=r.get('realized_information_nats'),
                    selection_reason=r.get('selection_reason'),
                    operator=selection.get('operator'),
                    physical_observation_id=r.get('physical_observation_id', r['candidate_id']))
        for key,value in selection.items():
            if ('counterfactual' in key or 'rank' in key or 'information' in key or 'epsilon' in key) and not isinstance(value, (dict,list)):
                item[key] = value
        for key in ('counterfactual_expected_information_nats', 'counterfactual_acquisition',
                    'counterfactual_pool_ranks', 'counterfactual_finalist_acquisition',
                    'counterfactual_finalist_ranks'):
            for label,value in (selection.get(key) or {}).items():
                item[key+'_'+label] = value
        for key,prefix in [('scientific_weights_before','p_before_'),('design_weights_before','q_before_')]:
            for h,value in zip(NAMES,selection.get(key,[])):
                item[prefix+h] = value
        contributions = selection.get('design_information_contributions', selection.get('information_contributions', []))
        if isinstance(contributions, dict):
            contributions = [contributions.get(h) for h in NAMES]
        if isinstance(contributions, list):
            for h,v in zip(NAMES, contributions): item['design_contribution_'+h] = v
        choices.append(item)
    decisions = pd.DataFrame(choices)
    for column in ['acquisition','predicted_validity','realized_scientific_KL_nats',
                   'gross_observation_mAh','gross_600s_mAh','final_soc']:
        if column in decisions:
            decisions[column] = pd.to_numeric(decisions[column], errors='coerce')
    decisions.to_csv(journal.run_dir / 'discovery_decisions.csv', index=False)
    images = []
    for family in cfg['grammars']:
        subhist = hist[hist.grammar == family] if len(hist) else hist
        if len(subhist):
            policies = [p for p in cfg['policies'] if p in set(subhist.policy)]
            fig, axes = plt.subplots(3, max(1,len(policies)), figsize=(5*max(1,len(policies)),9), squeeze=False)
            for j,policy in enumerate(policies):
                part = subhist[(subhist.policy == policy) & (subhist['round'] >= 0)]
                for k,prefix in enumerate(('p_', 'q_')):
                    for h,color in zip(NAMES,COLORS):
                        values = part.groupby('round')[prefix+h].agg(['mean','min','max'])
                        axes[k,j].plot(values.index, values['mean'], color=color, label=h)
                        axes[k,j].fill_between(values.index, values['min'], values['max'], color=color, alpha=.12)
                    axes[k,j].set_ylim(-.02,1.02)
                    axes[k,j].set_ylabel('Scientific probability' if k==0 else 'Design weight')
                    axes[k,j].grid(alpha=.2)
                for key,color,label in [('scientific_entropy_nats','#333333','Scientific entropy'),
                                         ('design_entropy_nats','#0072B2','Design entropy')]:
                    values=part.groupby('round')[key].mean()
                    axes[2,j].plot(values.index,values,color=color,label=label)
                axes[0,j].set_title(policy)
                axes[1,j].legend(fontsize=8,ncol=2)
                axes[2,j].set(xlabel='Physical experimental round',ylabel='Entropy [nats]')
                axes[2,j].legend(fontsize=8); axes[2,j].grid(alpha=.2)
            fig.suptitle(f'{family}: scientific support and design attention\nMean and range across search seeds; not pooled Bayesian probabilities')
            fig.tight_layout()
            name=f'{family}_scientific_vs_design.png'; fig.savefig(folder/name,dpi=150);plt.close(fig);images.append(name)
        sub=decisions[decisions.grammar==family] if len(decisions) else decisions
        if len(sub):
            fig,axes=plt.subplots(2,2,figsize=(11,7))
            metrics=[('segment_count','Segments'),('voltage_time_fraction','Voltage-controlled time fraction'),
                     ('acquisition','Design acquisition [nats]'),('gross_observation_mAh','Measured gross deposition [mAh]')]
            for ax,(key,label) in zip(axes.flat,metrics):
                for policy in cfg['policies']:
                    part=sub[sub.policy==policy]
                    if key not in part or not len(part):continue
                    means=part.groupby('round')[key].mean()
                    ax.plot(means.index,means,label=policy,lw=1.2)
                ax.set(xlabel='Physical experimental round',ylabel=label);ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8)
            fig.suptitle(f'{family}: selected waveform path (mean across search seeds)')
            fig.tight_layout();name=f'{family}_exploration_path.png';fig.savefig(folder/name,dpi=150);plt.close(fig);images.append(name)
            informative=sub[sub.policy=='epsilon_mixture']
            contribution_columns=['design_contribution_'+h for h in NAMES]
            if len(informative) and all(key in informative for key in contribution_columns):
                fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
                for h,color in zip(NAMES,COLORS):
                    values=informative.groupby('round')['design_contribution_'+h].mean()
                    axes[0].plot(values.index,values,color=color,label=h)
                axes[0].axhline(0,color='#555555',lw=.5)
                axes[0].set(ylabel='Raw weighted contribution [nats]')
                axes[0].legend(ncol=4,fontsize=8);axes[0].grid(alpha=.2)
                for label in ('epsilon0','epsilon02','uniform'):
                    key='counterfactual_pool_ranks_'+label
                    if key in informative:
                        values=informative.groupby('round')[key].mean()
                        axes[1].plot(values.index,values,'o-',label=label)
                axes[1].set(ylabel='Rank of selected candidate',xlabel='Physical experimental round')
                axes[1].invert_yaxis();axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
                fig.suptitle(f'{family}: hypothesis contributions and same-pool selection comparisons\nScreening ranks; not alternate exploration trajectories')
                fig.tight_layout();name=f'{family}_hypothesis_influence.png';fig.savefig(folder/name,dpi=150);plt.close(fig);images.append(name)

    front_rows=[]
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,family in zip(axes.flat,cfg['grammars']):
        for policy in cfg['policies']:
            candidates=[r for r in records if r.get('stage') != 'heldout' and r.get('eligible_damage')
                        and r.get('campaign_grammar',r.get('grammar'))==family and r.get('policy')==policy
                        and np.isfinite(r.get('final_soc',np.nan)) and np.isfinite(r.get('gross_mAh',np.nan))]
            unique={r.get('physical_program_key',r['candidate_id']):r for r in candidates}
            candidates=list(unique.values())
            if not candidates:continue
            points=np.array([[r['final_soc'],r['gross_mAh']] for r in candidates])
            mask=_nondominated(points)
            ax.scatter(points[:,0]*100,points[:,1],s=12,alpha=.18)
            front=points[mask];front=front[np.argsort(front[:,0])]
            ax.plot(front[:,0]*100,front[:,1],'o-',ms=4,label=policy)
            for r in np.asarray(candidates,dtype=object)[mask]:
                front_rows.append(dict(grammar=family,policy=policy,candidate_id=r['candidate_id'],
                                       final_soc=r['final_soc'],gross_600s_mAh=r['gross_mAh'],
                                       stage=r['stage'],seed=r.get('seed')))
        ax.set(title=family,xlabel='SOC at 600 s [%]',ylabel='Gross deposition at 600 s [mAh]');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Observed physical fronts: learning data only\nDescriptive union across search seeds; reserved outcomes excluded')
    fig.tight_layout();fig.savefig(folder/'physical_fronts_600s.png',dpi=150);plt.close(fig);images.append('physical_fronts_600s.png')
    pd.DataFrame(front_rows).to_csv(journal.run_dir/'physical_fronts_600s.csv',index=False)
    campaign_rows=[]
    for s in summary['campaigns']:
        meta=campaign_meta.get(s['campaign'],{})
        physical=[r for r in records if r['campaign']==s['campaign'] and r.get('stage')=='active']
        campaign_rows.append(dict(campaign=s['campaign'],**meta,adaptive_attempts=len(physical),
                eligible_adaptive=sum(bool(r.get('eligible_damage')) for r in physical),
                leader=s['leading_hypothesis'],conclusion=s['conclusion_status'],
                max_scientific_probability=max(s['relative_model_probabilities'].values()),
                heldout_eligible=sum(bool(r.get('eligible_damage')) for r in records if r['campaign']==s['campaign'] and r.get('stage')=='heldout')))
    pd.DataFrame(campaign_rows).to_csv(journal.run_dir/'policy_comparison.csv',index=False)
    result=dict(default_design_epsilon=cfg['search'].get('design_epsilon',.2),
                planned_budget=cfg.get('resolved_budget'),
                candidate_populations='candidate_pools/*.jsonl.gz; indexed by candidate_pool_index.jsonl',
                scientific_vs_design='scientific_and_design_history.csv',
                decisions='discovery_decisions.csv',policy_comparison='policy_comparison.csv',
                figure_folder='figures/discovery_v4',figures=images,
                observations_are='Deterministic simulator observations; search seeds are algorithmic replicates.',
                information_note='Design information and realized scientific KL use different probability states.',
                complexity_note='Orders are fixed within each campaign; complexity metrics are diagnostics, not rewards.')
    save_json(journal.run_dir/'v4_diagnostics.json',result)
    lines=['# Epsilon-mixture active hypothesis discovery with learned functional parameters', '',
           'Scientific probabilities are updated only from accepted measured observations. ',
           'Design weights mix those probabilities with a uniform distribution; they guide all four models jointly.', '',
           '| Campaign | Leader | Assessment |', '| --- | --- | --- |']
    lines += [f"| {r['campaign']} | {r['leader']} | {r['conclusion']} |" for r in campaign_rows]
    lines += ['', '## Outputs', '', '- scientific_and_design_history.csv: all scientific probabilities and design weights.',
              '- discovery_decisions.csv: prospective selection, waveform complexity and actual evidence updates.',
              '- heldout_metrics.csv and dkl_response_metrics.csv: reserved predictive checks.',
              '- physical_fronts_600s.csv: learning-only SOC/deposition fronts at the common endpoint.',
              '- candidate_pool_index.jsonl: complete compressed candidate populations and hashes.',
              '', 'LIGHT is an execution check. Relative model dominance alone does not establish physical truth.']
    (journal.run_dir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result
