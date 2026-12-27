"""Assemble held-out predictions and independent diagnostics after selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import json

LABELS={'fixed_ridge':'Fixed bank + ridge','fixed_mlp':'Fixed bank + MLP',
        'learned_mlp':'Learned bank + MLP','random':'Random subset + MLP',
        'ga':'GA subset + MLP','pysr_D':'PySR on deposition','pysr_teacher':'PySR on MLP outputs',
        'single':'Single exposure + line','one_nn':'Single exposure + MLP','one_pysr':'Single exposure + PySR','one_distil':'Single exposure + distillation'}
def frame_rmse(t,p):
    return float(np.mean((np.asarray(t)-np.asarray(p))**2)**.5)
def single_reference(folder,seed):
    """Exploratory diagnostic. Extract each fold's own k=1 GA winner; fit slope/intercept on discovery."""
    from temporal import ROTATIONS
    df=pd.read_csv(folder/'single_bank'/f'bank_{seed}.csv',float_precision="round_trip")
    front=pd.read_csv(folder/f'front_{seed}.csv')
    spec=json.loads(front.query("k==1 and method=='ga'").iloc[0].spec)
    fitseed=next(r[0] for r in ROTATIONS if r[-1]==seed)
    score=df.x0.to_numpy()
    ii=df.seed==fitseed
    a,b=np.linalg.lstsq(np.c_[score[ii],np.ones(ii.sum())],df.D[ii],rcond=None)[0]
    te=df.seed==seed
    target=df.loc[te,['id','D']].copy()
    target['single_x']=score[te]
    target['single']=np.maximum(0,a*score[te]+b)
    info=dict(test_seed=seed,kind=spec[0][0],params=json.dumps(spec[0][1]),slope=float(a),
              offset=float(b),rmse=frame_rmse(target.D,target.single))
    return target[['id','single_x','single']],info

def collect(folder='results',mode='study'):
    root=Path(folder)
    seeds=[67890] if mode=='light' else [67890,42,12345]
    p=pd.read_csv(root/'symbol_predictions.csv',float_precision='round_trip')
    data=[];front=[];ref=[];parameters=[];stages=[]
    for seed in seeds:
        q=pd.read_csv(root/f'held_{seed}.csv')
        sf=p.query('seed==@seed').set_index('id').loc[q.id]
        np.testing.assert_allclose(q.ga,sf.teacher,atol=1.e-3,rtol=2.e-6)
        np.testing.assert_allclose(q.D,sf.D)
        q[['pysr_D','pysr_teacher']]=sf[['pysr_D','pysr_teacher']].to_numpy()
        s,m=single_reference(root,seed)
        sr1=pd.read_csv(root/'single_bank'/'symbol_predictions.csv')
        sr1=sr1[sr1.seed==seed].set_index("id").loc[q.id]
        np.testing.assert_allclose(q.D,sr1.D)
        q[['one_nn','one_pysr','one_distil']]=sr1[['teacher','pysr_D','pysr_teacher']].to_numpy()
        ref.append(m)
        q=q.merge(s,on='id',validate='one_to_one')
        data.append(q)
        fr=pd.read_csv(root/f'front_{seed}.csv').assign(test_seed=seed)
        front.append(fr)
        pick=fr.loc[(fr.method=='ga')&fr.selected].iloc[0]
        import ast
        for k,((kind,args),gene_id) in enumerate(zip(json.loads(pick.spec),ast.literal_eval(pick.geno))):
            from temporal import PARAMS
            parameters.append(dict(test_seed=seed,input=f'x{k}',gene=gene_id,kind=kind,**dict(zip(PARAMS[kind],args))))
        for method in ['fixed_mlp','learned_mlp']:
            hist=json.loads((root/f'history_{method}_{seed}.json').read_text())
            for row in hist['history']:
                stages.append(dict(test_seed=seed,method=method,epoch=row['epoch'],inner_RMSE=row['inner_RMSE'],
                                   selected=row['epoch']==hist['winner']))
    df=pd.concat(data,ignore_index=True)
    assert df.id.is_unique and (mode=='light' or (len(df)==13384 and df.window.sum()==315))
    splits=[('all',df),('window',df[df.window])]
    splits += [(str(i),x) for i,x in df.groupby('seed')]
    splits += [('family_'+str(i),x) for i,x in df.groupby('family')]
    metrics=[]
    for domain,g in splits:
        for key,title in LABELS.items():
            yp=g[key].to_numpy(); y=g.D.to_numpy(); e=yp-y
            assert np.isfinite(yp).all() and (yp>=0).all()
            metrics.append(dict(domain=domain,key=key,model=title,n=len(g),
                 RMSE=frame_rmse(y,yp),MAE=np.abs(e).mean(),bias=e.mean(),
                 median_AE=np.median(abs(e)),P90_AE=np.quantile(abs(e),.90),
                 log_RMSE=frame_rmse(np.log1p(y),np.log1p(yp)),R2=1-e.dot(e)/((y-y.mean())**2).sum()))
    for name,table in [('heldout',df),('metrics',pd.DataFrame(metrics)),('fronts',pd.concat(front)),
                       ('single',pd.DataFrame(ref)),('descriptors',pd.DataFrame(parameters)),('training',pd.DataFrame(stages))]:
        table.to_csv(root/f'{name}.csv',index=False)
    return pd.DataFrame(metrics)
if __name__=='__main__':
    import sys
    print(collect(*sys.argv[1:]).query("domain=='all'").round(4).to_string(index=False))
