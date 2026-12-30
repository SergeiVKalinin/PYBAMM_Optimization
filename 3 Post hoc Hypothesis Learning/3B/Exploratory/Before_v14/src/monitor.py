"""Diagnostics for the teaching example, evolutionary search and final refits.

All search panels describe newly evaluated candidates in ONE restart.
The same model can survive several rounds without being counted again.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from temporal import PARAMS, BOUNDS

NAVY, BLUE, TEAL, ORANGE = '#173c59', '#3775af', '#08766d', '#bb4e23'
GRAY, GRID, MINT = '#576d80', '#dce6ed', '#d2ebe6'
DIV = mpl.colors.LinearSegmentedColormap.from_list('contrast', [ORANGE, '#fafaf9', TEAL])
SEQ = mpl.colors.LinearSegmentedColormap.from_list('prevalence', ['#f5f8fa', MINT, '#5aafa1', '#035653'])
STYLE = {
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.spines.bottom': False, 'axes.axisbelow': True, 'axes.labelcolor': GRAY,
    'axes.titlecolor': NAVY, 'axes.titlelocation': 'left', 'axes.titleweight': 'bold',
    'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.titlesize': 11,
    'text.color': NAVY, 'xtick.color': GRAY, 'ytick.color': GRAY, 'xtick.major.size': 0,
    'ytick.major.size': 0, 'legend.frameon': False, 'legend.fontsize': 9,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.facecolor': 'white',
}


def _figure(title, note, height, width=12):
    fig = plt.figure(figsize=(width, height))
    fig.text(.025, 1-.08/height, title, weight='bold', fontsize=16, va='top')
    fig.text(.025, 1-.43/height, note, color=GRAY, fontsize=10, va='top')
    return fig


def _save(fig, folder, name):
    path = Path(folder) / (name + '.png')
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(path, dpi=150, bbox_inches='tight', pad_inches=.18)
    finally:
        plt.close(fig)
    return path


def _chart(ax, title, xlabel, ylabel):
    ax.set_title(title, pad=9)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))


def _line(ax, x, y, color, label=None, **opts):
    ax.plot(x, y, color=color, label=label, marker='o' if len(x) < 12 else None,
            ms=4, linewidth=1.65, **opts)


def _ticks(ax, values, count=8):
    inds = np.unique(np.linspace(0, len(values)-1, min(count, len(values))).round().astype(int))
    ax.set_xticks(inds, labels=np.array(values)[inds])


def _label(i, kind):
    return f'{i+1:02}  {kind.replace("_", " ")}'


@mpl.rc_context(STYLE)
def demo(history, before, after, y, folder):
    """Show learning, parameter drift, empirical response and training correlations."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = [_label(i, g[0]) for i, g in enumerate(history[0]['genes'])]
    epochs = [r['epoch'] for r in history]
    y = np.asarray(y).reshape(-1)
    paths = []
    fig = _figure('Training the analytical layer', 'Each response panel groups training waveforms by simulated deposition. Lines connect median descriptor values in equal-count bins.', 7.4)
    grid = fig.add_gridspec(3, 4, top=.82, bottom=.12, left=.075, right=.98, hspace=.81, wspace=.49)
    ax = fig.add_subplot(grid[0, :2])
    _chart(ax, 'Prediction error', 'Epoch', 'RMSE (mAh)')
    for key, color, label in [('train', BLUE, 'Train'), ('fixed', GRAY, 'Fixed · inner'), ('rmse', TEAL, 'Learned · inner')]:
        _line(ax, epochs, [r[key] for r in history], color, label)
    ax.legend(loc='best', fontsize=8)
    groups = np.array_split(np.argsort(y), min(20, len(y)))
    dose = [np.median(y[idx]) for idx in groups]
    log_x = min(dose)>0 and max(dose)>10*min(dose)
    for j, name in enumerate(names):
        ax = fig.add_subplot(grid[(j+2)//4, (j+2)%4])
        ax.set_title(name, fontsize=10.5, pad=8)
        for z, color, label in [(before, GRAY, 'Initial'), (after, TEAL, 'Fitted')]:
            vals = [np.median(np.asarray(z)[idx, j]) for idx in groups]
            ax.plot(dose, vals, color=color, lw=1.7, ls='--' if label=='Initial' else '-', label=label)
        ax.grid(axis='y', color=GRID)
        if log_x:
            ax.set_xscale('log')
            ticks = [v for ex in range(-3, 8) for v in (10**ex, 3*10**ex) if min(dose)<=v<=max(dose)]
            ax.set_xticks(ticks, labels=[f'{t:g}' for t in ticks])
            ax.minorticks_off()
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=8.5)
        ax.ticklabel_format(style='sci', scilimits=(-2, 3), axis='y', useMathText=True)
        ax.yaxis.set_offset_position('right')
    fig.legend(*ax.get_legend_handles_labels(), ncol=2, bbox_to_anchor=(.025,.007), loc='lower left')
    fig.text(.36, .029, 'Response panels   ·   simulated gross deposition (mAh)' + (' on a log scale' if log_x else ''), color=GRAY)
    paths.append(_save(fig, folder, '01_demo_training'))

    records, labels, trajectories = [], [], []
    for i, (kind, _) in enumerate(history[0]['genes']):
        for j, key in enumerate(PARAMS[kind]):
            vals = np.array([r['genes'][i][1][j] for r in history], float)
            lo, hi = BOUNDS[key]
            # Normalize by the admissible interval to compare drift across parameters.
            motion = (vals-vals[0])/(hi-lo)
            if key == 'tau_s':
                motion = np.log(vals/vals[0]) / np.log(hi/lo)
            trajectories.append(100*motion)
            labels.append(f'{names[i]}  ·  {key}')
            for ep, val, delta in zip(epochs, vals, motion):
                records.append(dict(epoch=ep, gene=i+1, family=kind, parameter=key,
                                    value=val, range_shift_pct=100*delta))
    pd.DataFrame(records).to_csv(folder/'demo_parameters.csv',index=False)
    if trajectories:
        h = 2.45 + .246*len(labels)
        fig = _figure('How far does each parameter move?', 'Color shows signed change from initialization as a percentage of the allowed range. Memory times use a logarithmic range.', h)
        ax = fig.add_axes([.202, .70/h, .557, 1-2.02/h])
        limit = max(np.abs(trajectories).max(), .01)
        im = ax.imshow(trajectories, aspect='auto', cmap=DIV, interpolation='nearest', vmin=-limit, vmax=limit)
        _ticks(ax, epochs, 12)
        ax.set_yticks(range(len(labels)), labels=labels, fontsize=9)
        ax.set_xlabel('Epoch')
        for xg, title, index in [(1.045,'Start',0), (1.175,'Last',-1)]:
            ax.text(xg, 1.035, title, transform=ax.transAxes, ha='center', weight='bold')
            for i, row in enumerate(records[index%len(epochs)::len(epochs)]):
                ax.text(xg, i, f"{row['value']:.5g}", transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=9)
        cb = fig.colorbar(im, cax=fig.add_axes([.913,.70/h,.013,1-2.02/h]), format='%.2g%%')
        cb.outline.set_visible(False)
        paths.append(_save(fig, folder, '02_demo_parameters'))

    fig = _figure('Descriptor redundancy before and after training', 'Pearson correlations on the same training histories. IDs follow the descriptor order above. A blank cell indicates zero variance.', 5.7)
    for left, data, title in [(.066, before, 'Initial bank'), (.512, after, 'Fitted bank')]:
        ax = fig.add_axes([left,.084,.363,.70])
        with np.errstate(divide='ignore',invalid='ignore'):
            corr = np.corrcoef(np.asarray(data).T)
        im = ax.imshow(corr, cmap=DIV, vmin=-1, vmax=1)
        ax.set_title(title, pad=10)
        ids = list(range(1,len(names)+1))
        ax.set_xticks(range(len(ids)), labels=ids)
        ax.set_yticks(range(len(ids)), labels=ids)
        for (i,j), value in np.ndenumerate(corr):
            if i<j and np.isfinite(value):
                ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=8,
                        color='white' if abs(value)>.68 else NAVY)
    fig.colorbar(im, cax=fig.add_axes([.91,.084,.014,.7])).outline.set_visible(False)
    paths.append(_save(fig, folder, '03_demo_correlations'))
    return paths


def _progress(df, folder):
    fig = _figure('What changes across generations?', 'One restart. Each generation includes all new candidates. Inner RMSE uses the discovery split. Proxy error comes from a separate polynomial fit.', 7.1)
    axes = fig.subplots(2,2)
    fig.subplots_adjust(left=.08,right=.976,top=.82,bottom=.09,wspace=.26,hspace=.59)
    gb = df.groupby('generation')
    med = gb[['rmse','k','proxy','effective_rank']].median()
    g = med.index.to_numpy()
    ax = axes[0,0]
    _chart(ax, 'New candidates', 'Generation', 'Inner RMSE (mAh)')
    for curve,color,label in [(gb.rmse.max(), GRAY, 'Worst'), (med.rmse, BLUE, 'Median'), (gb.rmse.min(), TEAL, 'Best')]:
        _line(ax,g,curve,color,label)
    ax = axes[0,1]
    _chart(ax, 'Best error within each size budget', 'Maximum descriptors', 'Inner RMSE (mAh)')
    K = np.arange(1, int(df.k.max())+1)
    for i, color in zip(sorted({0,(len(g)-1)//2,len(g)-1}),[GRAY, BLUE, TEAL]):
        best = df[df.generation<=g[i]].groupby('k').rmse.min().reindex(K).cummin().ffill()
        _line(ax, K, best, color, f'Through {g[i]}', drawstyle='steps-post')
    ax.set_xticks(K)
    ax = axes[1,0]
    _chart(ax, 'Bank size and effective rank', 'Generation', 'Median across new candidates')
    _line(ax,g,med.k,GRAY,'Descriptors')
    _line(ax,g,med.effective_rank,TEAL,'Effective rank')
    ax = axes[1,1]
    _chart(ax, 'Refinement and proxy fit', 'Generation', 'Median inner RMSE (mAh)')
    for y, c, name in [(gb.warm.median(), GRAY, 'Warm start'), (med.rmse, TEAL, 'Refined'), (med.proxy, ORANGE, 'Proxy')]:
        _line(ax,g,y,c,name)
    for ax in axes.flat:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo,hi+.24*(hi-lo))
        ax.legend(loc='upper left', ncol=3, fontsize=8.5, columnspacing=1.4)
    return _save(fig, folder, '04_evolution')


def _diversity(df, folder):
    banks = df.genes.map(lambda genes: tuple(sorted(g[0] for g in genes)))
    families = sorted({kind for bank in banks for kind in bank})
    freq = pd.DataFrame([{k:float(k in bank) for k in families} for bank in banks])
    freq = freq.groupby(df.generation).mean().T
    freq = freq.loc[freq.mean(axis=1).sort_values(ascending=False).index]
    freq.to_csv(folder/'gene_frequency.csv', index_label='family')
    h = 4.9 + .238*len(freq)
    fig = _figure('Which families recur?', 'Each cell is the fraction of new candidates containing a family at least once. A family combination ignores fitted parameter values and gene order.', h)
    ax = fig.add_axes([.192,3.57/h,.70,1-4.46/h])
    im = ax.imshow(freq, vmin=0, vmax=1, aspect='auto', cmap=SEQ, interpolation='nearest')
    _ticks(ax, freq.columns, 15)
    ax.set_yticks(range(len(freq)),labels=freq.index.str.replace('_',' '),fontsize=9)
    ax.set_xlabel('Generation')
    fig.colorbar(im,cax=fig.add_axes([.912,3.57/h,.014,1-4.46/h]),format=PercentFormatter(1)).outline.set_visible(False)
    b = fig.add_axes([.084,.58/h,.38,1.89/h])
    c = fig.add_axes([.59,.58/h,.38,1.89/h])
    gb = df.groupby('generation')
    g = freq.columns
    _chart(b, 'Structural diversity', 'Generation', 'Distinct combinations')
    _line(b,g,banks.groupby(df.generation).nunique(),TEAL)
    b.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    _chart(c, 'Cumulative candidate cost', 'Generation', 'Minutes')
    _line(c,g,gb.seconds.sum().cumsum()/60,BLUE)
    return _save(fig,folder,'05_families')


def _operations(df, folder):
    active = df[df.generation > 0]
    # Keep absent operators visible so a zero count is distinguishable from omission.
    from genetics import probabilities
    names = list(probabilities('light'))
    names.extend(sorted((set(active.op) | set(active.requested)) - set(names)))
    table = pd.DataFrame(index=names)
    table.index.name = 'operation'
    table['requested'] = active.requested.value_counts()
    table['realized'] = active.op.value_counts()
    table['survived'] = active.groupby('op').survived.sum()
    table = table.fillna(0).astype(int)
    table['survival_fraction'] = table.survived / table.realized.replace(0, np.nan)
    table['median_gain_mAh'] = (active.warm-active.rmse).groupby(active.op).median()
    table.to_csv(folder/'operator_counts.csv')
    fig = _figure('From requested operations to surviving offspring',
                  'Initial candidates are excluded. An infeasible request can produce an immigrant. Gain is warm-start RMSE minus refined RMSE.', 5.2)
    axes = fig.subplots(1,3)
    fig.subplots_adjust(left=.151,right=.962,bottom=.136,top=.73,wspace=.32)
    pos = np.arange(len(table))
    for ax, title in zip(axes, ['Requests and outcomes','Survived selection','Median gain (mAh)']):
        ax.set_title(title, pad=13)
        ax.set_ylim(-.6,len(table)-.4)
        ax.set_yticks(pos, labels=names if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.grid(axis='x',color=GRID)
    a,b,c = axes
    a.barh(pos-.17, table.requested, .3, color='#b1bfcc', label='Requested')
    a.barh(pos+.17, table.realized, .3, color=BLUE, label='Realized')
    a.legend(loc='upper left',bbox_to_anchor=(-.04,-.07),ncol=2)
    a.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    if active.empty:
        a.set_xlim(0,1)
        c.set_xlim(0,1)
        a.text(.5,.5,'Awaiting generation 1',transform=a.transAxes,ha='center',color=GRAY)
    b.barh(pos, table.survival_fraction, .56, color=TEAL)
    b.set_xlim(0,1.72)
    b.set_xticks([0,.5,1],labels=['0%','50%','100%'])
    for i, row in enumerate(table.itertuples()):
        text = f'{row.survived}/{row.realized}' if row.realized else '—'
        b.text(1.72,i,text,ha='right',va='center',fontsize=9)
    gain = table.median_gain_mAh
    c.barh(pos,gain,.56,color=np.where(gain<0,ORANGE,TEAL))
    c.axvline(0,lw=1,color=GRAY)
    c.xaxis.set_major_locator(MaxNLocator(4))
    return _save(fig,folder,'06_operations')


def _lineage(rows, folder):
    """Follow the primary parent of the best observed candidate and list co-parents."""
    lookup = {r['id']: r for r in rows}
    current = min(rows, key=lambda r: r['rmse'])
    chain = []
    while current:
        chain.append(current)
        parents = current.get('parents', [])
        current = lookup.get(parents[0]) if parents else None
        if current is not None and current['generation'] >= chain[-1]['generation']:
            raise ValueError('A parent must predate its descendant')
    chain.reverse()
    records = []
    for r in chain:
        for i, (kind, values) in enumerate(r['genes']):
            origins = r['origin'][i] if i < len(r.get('origin', [])) else []
            records.append(dict(candidate=r['id'], generation=r['generation'], operation=r['op'],
                parents='|'.join(map(str,r['parents'])), gene=f"{r['id']}:{i}",
                sources='|'.join(map(str, origins)), family=kind, inner_RMSE=r['rmse'],
                **dict(zip(PARAMS[kind],values))))
    pd.DataFrame(records).to_csv(folder/'best_lineage.csv',index=False)
    last = chain[-12:]
    n = len(last)
    height = 2.32+.304*n
    fig = _figure('Ancestry of the lowest-error candidate',
                  f'Following the first parent. Showing {n} of {len(chain)} steps. All gene sources and parameter values are in best_lineage.csv.',height)
    cols = [(.03,'Candidate'),(.21,'Operation'),(.36,'Parents'),(.695,'Size'),(.79,'Cost'),(.97,'RMSE (mAh)')]
    for j,(x,txt) in enumerate(cols):
        fig.text(x,1-.87/height,txt,weight='bold',va='top',ha='left' if j<3 else 'right')
    for i,r in enumerate(last):
        fields = [str(r['id']), r['op'], ', '.join(map(str,r['parents'])) or '—', str(r['k']),
                  f"{r['complexity']:g}", f"{r['rmse']:.2f}"]
        for j,((x,_),field) in enumerate(zip(cols,fields)):
            fig.text(x,1-(1.24+.304*i)/height,field,va='top',ha='left' if j<3 else 'right',
                     fontsize=9.5,weight='bold' if i==n-1 else 'normal',color=TEAL if i==n-1 else NAVY)
    winner = chain[-1]
    families = '   ·   '.join(g[0] for g in winner['genes'])
    fig.text(.03,.63/height,'Final row   ·   analytical families in input order',weight='bold',fontsize=10)
    fig.text(.03,.29/height,families,fontsize=9.4,color=TEAL)
    return _save(fig,folder,'07_lineage')


@mpl.rc_context(STYLE)
def dashboard(rows, folder):
    """Summarize a single rotation and restart. Each row is one newly trained bank."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    df = pd.DataFrame(rows)
    if df.id.duplicated().any():
        raise ValueError('Provide one restart with unique candidate IDs')
    return [_progress(df,folder), _diversity(df,folder), _operations(df,folder), _lineage(rows,folder)]


@mpl.rc_context(STYLE)
def validation(front, folder):
    """External validation curves for refitted banks. No test errors enter the selection."""
    df = pd.DataFrame(front)
    fig = _figure('Accuracy after joint retraining', 'Each panel uses a separate validation seed. Stars indicate the selected bank. The step curve tracks the best RMSE up to each size.',4.38)
    groups = list(df.groupby('test_seed'))
    axes = fig.subplots(1,len(groups),squeeze=False)[0]
    fig.subplots_adjust(left=.081,right=.974,bottom=.155,top=.704,wspace=.27)
    for i, (ax, (seed, group)) in enumerate(zip(axes,groups)):
        _chart(ax, f'Test seed {seed}', 'Number of descriptors','Validation RMSE (mAh)' if not i else '')
        best = group.groupby('k').val_RMSE.min().sort_index()
        chosen = group[group.selected.astype(bool)]
        ax.step(best.index, best.cummin(), where='post', lw=2, c=TEAL)
        ax.scatter(group.k,group.val_RMSE,c=BLUE,s=30,zorder=2)
        ax.scatter(chosen.k,chosen.val_RMSE,c=ORANGE,s=195,marker='*',zorder=3,edgecolor='white')
        ax.set_xticks(best.index)
        ax.margins(.08,.12)
    return [_save(fig, Path(folder), '08_validation')]
