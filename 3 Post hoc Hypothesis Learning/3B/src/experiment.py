"""Evolution, atomic checkpoints and refits on three disjoint optimization seeds."""
from pathlib import Path
import json
import random
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from genetics import probabilities, library, propose, complexity, survive
from temporal import ROTATIONS, GENES, PARAMS, export_net, reload_net, Bank
from training import train, predict, score, diagnostics

PRESETS={
    'light': dict(size=24,pop=16,generations=7,restarts=2,kmax=6,steps=110,epochs=18,initial=30),
    # One full-resolution restart on the first held-out campaign.
    'medium':dict(size=128,pop=64,generations=20,restarts=1,kmax=12,steps=200,epochs=30,initial=60),
    'full': dict(size=128,pop=64,generations=20,restarts=5,kmax=12,steps=200,epochs=60,initial=60),
    'heavy':dict(size=128,pop=64,generations=100,restarts=5,kmax=12,steps=200,epochs=60,initial=60),
}


def settings(mode='light',intensity='light',seed=771,prune_corr=.99):
    """The two knobs are independent. Generation zero counts in each preset."""
    if mode not in PRESETS or not 0 < prune_corr <= 1:
        raise ValueError('Check preset and similarity threshold')
    return dict(mode=mode,intensity=intensity,seed=int(seed),prune_corr=float(prune_corr),
                probabilities=probabilities(intensity),batch=192,warmup=40,refit_warmup=250,
                **PRESETS[mode])


def rotations_for(mode):
    return ROTATIONS[:1] if mode=='medium' else ROTATIONS


def save(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def prepare(root,cfg):
    """Never resume a different code version or different experimental settings."""
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    conf=root/'settings.json'
    if conf.is_file() and read(conf)!=cfg:
        raise ValueError('Different experiment in this folder. Set a new RUN_LABEL.')
    if not conf.exists():
        save(conf,cfg)
    return root


def _folder(root,data):
    p=Path(root)/f'fold_{data.rotation[2]}'
    p.mkdir(exist_ok=True,parents=True)
    return p


def pretrain(data,cfg,root):
    """End-to-end pretraining gives an initial value to each structural template."""
    folder=_folder(root,data)
    path=folder/'initial_bank.json'
    if path.exists():
        return read(path)['genes']
    lib=library(cfg['size'],cfg['seed'])
    print('Initial bank •',len(lib),'filters,',cfg['initial'],'epochs • test seed',data.rotation[-1],flush=True)
    net,hist=train(lib,data,cfg['seed'],epochs=cfg['initial'],batch=128 if len(lib)>24 else 256,
                   warmup=cfg['refit_warmup'],verbose=True)
    export_net(net,folder/'initial_weights.json')
    genes=net[0].spec()
    save(path,dict(start=lib,genes=genes,history=hist))
    return genes


def generation_rows(folder):
    """Streaming reconstruction of the full history. Files describe births only."""
    for p in sorted(Path(folder).glob('generation_*.json')):
        yield from read(p)['births']


def _seed(cfg,fold,restart,generation,pos):
    codes=[cfg['seed'],fold,restart,generation,pos]
    return int(np.random.SeedSequence(codes).generate_state(1)[0])


def _candidate(pop,lib,cfg,data,rep,gen,pos):
    seed=_seed(cfg,data.rotation[2],rep,gen,pos)
    start=time.perf_counter()
    genes,meta=propose(pop,lib,cfg,random.Random(seed),gen,pos)
    # A new, independent readout for each child. Numerical genes are inherited.
    model,hist=train(genes,data,seed,steps=cfg['steps'],batch=cfg['batch'],warmup=cfg['warmup'])
    corr,rank,proxy=diagnostics(model,data)
    best=min(hist,key=lambda r:r['rmse'])
    fitted=model[0].spec()
    w=score(predict(model,data,data.win),data.y[data.win]) if len(data.win) else None
    parent=next((p for p in pop if p['id'] in meta['parents'][:1]),None)
    if parent:
        meta['delta_k']=len(genes)-parent['k']
        meta['delta_rmse']=best['rmse']-parent['rmse']
        if w is not None and parent['inner_window'] is not None:
            meta['delta_window']=w-parent['inner_window']
    return dict(id=f'g{gen:03d}i{pos:02d}',generation=gen,restart=rep,seed=seed,
                test_seed=data.rotation[2],start=genes,genes=fitted,k=len(genes),
                n_constants=sum(len(g[1]) for g in genes),complexity=complexity(fitted),
                corr=corr,effective_rank=rank,proxy=proxy,inner_window=w,
                warm=hist[0]['rmse'],rmse=best['rmse'],best_step=best['epoch'],
                history=hist,seconds=time.perf_counter()-start,**meta)


def evolve(data,cfg,root,rep,lib=None,callback=None):
    """Persist every generation and a partial batch every four births.

    Older parents are eligible to survive unchanged. Every new individual,
    including duplicated, fused and pruned banks, receives a joint optimization.
    IDs are local to one restart. Each birth has its own seed for safe resumption.
    """
    if lib is None:
        lib=pretrain(data,cfg,root)
    folder=_folder(root,data)/f'restart_{rep:02d}'
    folder.mkdir(exist_ok=True,parents=True)
    pop=[]
    start=time.perf_counter()
    completed=0
    partial=folder/'pending.json'
    for gen in range(cfg['generations']):
        file=folder/f'generation_{gen:03d}.json'
        if file.exists():
            pop=read(file)['survivors']
            continue
        pending=read(partial) if partial.exists() else {}
        births=pending.get('births',[]) if pending.get('generation')==gen else []
        for pos in range(len(births),cfg['pop']):
            births.append(_candidate(pop,lib,cfg,data,rep,gen,pos))
            completed+=1
            if len(births)%4==0:
                save(partial,dict(generation=gen,births=births))
                if gen==0 and pos==3:
                    print(f"First four candidates finished in {(time.perf_counter()-start):.1f} s. Local checkpoint saved.",flush=True)
        pool=pop+births
        pop=survive(pool,len(pool))[:cfg['pop']]
        kept={p['id'] for p in pop}
        for r in births:
            r['survived']=r['id'] in kept
        best=min(pop,key=lambda r:r['rmse'])
        save(file,dict(generation=gen,births=births,survivors=pop,
                       pareto_ids=[r['id'] for r in pop if r['rank']==0]))
        if partial.exists():
            partial.unlink()
        counts=' '.join(f"{name} {sum(r['op']==name for r in births)}/{sum(r['requested']==name for r in births)}"
                        for name in ('pruning','fusion'))
        mean_s=(time.perf_counter()-start)/max(completed,1)
        left=cfg['pop']*(cfg['generations']-gen-1)
        print(f"Seed {data.rotation[2]} · restart {rep+1}/{cfg['restarts']} · gen {gen+1}/{cfg['generations']} · "
              f"best {best['rmse']:.2f} mAh · k {best['k']} · {counts} (actual/requested) · "
              f"{mean_s:.2f} s/child · ~{left*mean_s/60:.1f} min left in restart",flush=True)
        if callback is not None:
            callback(folder,gen,pop)
    return folder


def finalists(data,cfg,root,on_refit=None):
    """Keep one champion per size and perform long refits using only discovery."""
    folder=_folder(root,data)
    champions={}
    restarts=[]
    counts={}
    for rep in range(cfg['restarts']):
        path=folder/f'restart_{rep:02d}'
        best={}
        for row in generation_rows(path):
            if row['generation']>0:
                c=counts.setdefault((row['requested'],row['op']),[0,0])
                c[0]+=1
                c[1]+=int(row['survived'])
            k=row['k']
            for group in (champions,best):
                if k not in group or row['rmse']<group[k]['rmse']:
                    group[k]=row
        for r in best.values():
            restarts.append(dict(restart=rep,k=r['k'],id=r['id'],rmse=r['rmse'],
                                 families='|'.join(g[0] for g in r['genes']),complexity=r['complexity']))
    pd.DataFrame(restarts).to_csv(folder/'restart_winners.csv',index=False)
    pd.DataFrame([dict(requested=k[0],actual=k[1],count=v[0],survived=v[1]) for k,v in sorted(counts.items())]
                ).to_csv(folder/'operations.csv',index=False)
    assert sorted(champions)==list(range(1,cfg['kmax']+1)), 'Missing a size in the initial population'
    scores=[]
    for k,r in sorted(champions.items()):
        path=folder/f'refit_{k:02d}.json'
        if not path.is_file():
            net,hist=train(r['genes'],data,seed=cfg['seed']+k,epochs=cfg['epochs'],
                           warmup=cfg['refit_warmup'],batch=256)
            err=score(predict(net,data,data.val),data.y[data.val])
            export_net(net,folder/f'weights_{k:02d}.json')
            info=dict(k=k,test_seed=data.rotation[2],candidate=r['id'],restart=r['restart'],
                      val_RMSE=err,inner_before=r['rmse'],inner_after=min(z['rmse'] for z in hist),
                      complexity=r['complexity'],proxy=r['proxy'],
                      families='|'.join(g[0] for g in r['genes']))
            save(path,dict(info=info,history=hist,genes=net[0].spec()))
            print(f"Refit k={k} · validation {err:.2f} mAh",flush=True)
            if on_refit:
                on_refit(k)
        scores.append(read(path)['info'])
    df=pd.DataFrame(scores)
    k=int(df[df.val_RMSE<=1.02*df.val_RMSE.min()].k.min())
    df['selected']=df.k==k
    df.to_csv(folder/'validation.csv',index=False)
    return df


def freeze(data,root,front):
    """Freeze first. Only now calculate the test outputs of both fitted models."""
    folder=_folder(root,data)
    fit,val,test=data.rotation
    selected=int(front.loc[front.selected,'k'].item())
    for dst,k in ((Path(root),selected),(Path(root)/'single_bank',1)):
        dst.mkdir(exist_ok=True,parents=True)
        net=reload_net(folder/f'weights_{k:02d}.json').to(data.device)
        export_net(net,dst/f'ga_{test}.json')
        frame=data.df[['id','seed','D','window']].copy()
        frame['split']=np.select([frame.seed==fit,frame.seed==val],['fit','val'],default='test')
        z=predict(net[0],data,data.all)
        with torch.no_grad():
            frame['teacher']=(100*net[1](z)).cpu().numpy()
        spec=[]
        for i,(kind,vals) in enumerate(net[0].spec()):
            frame[f'x{i}']=z[:,i].cpu().numpy().astype(float)
            spec.append(dict(input=f'x{i}',kind=kind,**dict(zip(PARAMS[kind],vals))))
        pd.DataFrame(spec).to_csv(dst/f'descriptors_{test}.csv',index=False)
        path=dst/f'bank_{test}.csv'
        tmp=path.with_suffix('.tmp')
        frame.to_csv(tmp,index=False)
        tmp.replace(path)


def stability(root,front):
    """How often does a family appear in the per-restart winner of the selected size?"""
    tables=[]
    for r in front[front.selected].itertuples():
        t=pd.read_csv(Path(root)/f'fold_{r.test_seed}'/'restart_winners.csv')
        sub=t[t.k==r.k]
        for h in sub.itertuples():
            tables.append(dict(test_seed=int(r.test_seed),restart=int(h.restart),k=int(h.k),
                               **{name:int(name in h.families.split('|')) for name in PARAMS}))
    res=pd.DataFrame(tables)
    res.to_csv(Path(root)/'stability.csv',index=False)
    return res


def log_summary(rows,folder):
    """Publish an inspectable tabular counterpart to the lossless JSON files."""
    keys=['id','test_seed','restart','generation','requested','op','fallback','k','complexity',
          'n_constants','effective_rank','warm','rmse','inner_window','proxy','best_step',
          'survived','rank','crowding','delta_k','delta_rmse','delta_window','cross_parent','seconds']
    tab=pd.DataFrame([{**{k:r.get(k) for k in keys},'parents':'|'.join(r['parents']),
                       'families':'|'.join(g[0] for g in r['genes'])} for r in rows])
    tab.to_csv(Path(folder)/'candidates.csv',index=False)
    events=[]
    for r in rows:
        for gene,((kind,p),(_,p0),ancestors) in enumerate(zip(r['genes'],r['start'],r['origin'])):
            for key,initial,learned in zip(PARAMS[kind],p0,p):
                events.append(dict(generation=r['generation'],candidate=r['id'],gene=gene,
                                 ancestors='|'.join(ancestors),family=kind,parameter=key,
                                 starting_value=initial,fitted_value=learned))
    pd.DataFrame(events).to_csv(Path(folder)/'gene_changes.csv',index=False)
    return tab
