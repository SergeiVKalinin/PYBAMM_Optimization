"""Recompute every published metric and symbolic prediction without running Julia."""
import ast
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def formula(expression, columns):
    """Evaluate only the arithmetic operators used in the exported expressions."""
    binary = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
              ast.Div: np.divide, ast.Pow: np.power}
    functions = {'Abs': np.abs, 'Max': np.maximum}
    def solve(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float,int)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in columns:
            return columns[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](solve(node.left), solve(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -solve(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            return functions[node.func.id](*(solve(a) for a in node.args))
        raise ValueError(ast.dump(node))
    return solve(ast.parse(expression, mode='eval').body)


def verify(folder='results', neural=False):
    root = Path(folder)
    d = pd.read_csv(root / 'heldout.csv', float_precision='round_trip').set_index('id',verify_integrity=True)
    metrics = pd.read_csv(root / 'metrics.csv')
    if d.seed.nunique() == 3:
        assert len(d)==13384 and d.window.sum()==315
    groups = dict(all=d, window=d[d.window])
    groups.update({str(seed): g for seed,g in d.groupby('seed')})
    groups.update({'family_'+str(f): g for f,g in d.groupby('family')})
    for r in metrics.itertuples():
        part = groups[r.domain]
        y, p = part.D.to_numpy(), part[r.key].to_numpy()
        assert r.n == len(y) and np.isfinite(p).all() and min(p)>=0
        delta=p-y
        result=[np.mean(delta**2)**.5, np.mean(abs(delta)), np.mean(delta),
                np.median(abs(delta)), np.quantile(abs(delta),.90),
                np.mean((np.log1p(p)-np.log1p(y))**2)**.5, 1-np.sum(delta**2)/np.sum((y-y.mean())**2)]
        np.testing.assert_allclose(result,[r.RMSE,r.MAE,r.bias,r.median_AE,r.P90_AE,r.log_RMSE,r.R2],rtol=2e-6,atol=1e-8)
    count=0
    for sub, keys in [(root, ('ga','pysr_D','pysr_teacher')),
                      (root/'single_bank', ('one_nn','one_pysr','one_distil'))]:
        sel=pd.read_csv(sub/'symbol_selected.csv')
        for seed in d.seed.unique():
            bank=pd.read_csv(sub/f'bank_{seed}.csv',float_precision='round_trip')
            assert bank.id.is_unique and set(bank.split)=={'fit','val','test'}
            assert bank.groupby('seed').split.nunique().max()==1
            assert (bank.seed.eq(seed)==bank.split.eq('test')).all()
            test=bank[bank.split=='test'].set_index('id')
            truth=d.loc[test.index]
            assert len(test)==d.seed.eq(seed).sum()
            np.testing.assert_allclose(test.D,truth.D)
            np.testing.assert_allclose(test.teacher,truth[keys[0]],rtol=2e-6,atol=.001)
            cols={k:test[k].values for k in test if k.startswith('x')}
            for target,key in zip(['D','teacher'],keys[1:]):
                line=sel.loc[(sel.test_seed==seed)&(sel.target==target),'formula_mAh'].item()
                np.testing.assert_allclose(formula(line,cols),truth[key].values,rtol=1e-7,atol=1e-6)
                count+=1
    print(f'Passed for {len(d):,} unique held-out waveforms, {len(metrics)} metric rows and {count} equations.')
    if neural:
        from temporal import torch_setup,torch,GENES,Bank,get_data,reload_net,infer,exponential
        torch_setup()
        df,x=get_data()
        n=0
        for seed in d.seed.unique():
            te=torch.tensor(np.flatnonzero(df.seed==seed))
            for key in ('fixed_mlp','learned_mlp','ga','random','one_nn'):
                model=reload_net(root/(f'single_bank/ga_{seed}.json' if key=='one_nn' else f'{key}_{seed}.json'))
                pred=100*infer(model,x,te).numpy()
                np.testing.assert_allclose(pred,d.loc[df.id.iloc[te.numpy()],key],rtol=1e-5,atol=.002)
                n+=1
        torch.manual_seed(55)
        z=torch.rand(4,64,dtype=torch.float64)
        h=torch.rand(4,1,dtype=torch.float64)
        decay=torch.exp(-3600*h/z.shape[1]/37.)
        state=0
        history=[]
        for value in z.split(1,1):
            state=decay*state+(1-decay)*value
            history.append(state)
        np.testing.assert_allclose(exponential(z,h,37.),torch.cat(history,1),atol=1e-12)
        bank=Bank(GENES)
        bank(tuple(u[:128] for u in x)).sum().backward()
        assert torch.isfinite(bank.raw.grad).all() and bank.raw.grad.abs().sum()>0
        print(f'Passed for {n} restored networks, causal memory recurrence and bank gradients.')


if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else 'results', '--neural' in sys.argv[2:])
