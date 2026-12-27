"""Use the saved study models on a completed simulated charging history."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from data_3b import _bin_means
from temporal import reload_net
from verify import formula


@torch.no_grad()
def predict(t_s, voltage_V, charge_current_A, test_seed=42, folder="results"):
    """Use the rotation named for its holdout seed. Current MUST be positive on charge.

    Use realized t, V and I through the end of the charge. Returns a dictionary of
    predictions in mAh plus the dimensionless single descriptor. Each model is
    conditional on the PyBaMM setup and cohort represented in this study.
    """
    if test_seed not in (42, 12345, 67890):
        raise ValueError("Unknown rotation")
    t,v,i = [np.asarray(vec,dtype=float) for vec in (t_s,voltage_V,charge_current_A)]
    if t.ndim!=1 or t.size<2 or v.shape!=t.shape or i.shape!=t.shape:
        raise ValueError("Supply matching one-dimensional time, voltage and current arrays")
    if not np.isfinite([t,v,i]).all() or not (np.diff(t)>0).all():
        raise ValueError("Require finite data and strictly increasing times")
    t=t-t[0]
    vi=torch.from_numpy(_bin_means(t,np.stack([v,i]))).unsqueeze(0)
    x=(vi[:,:,0],vi[:,:,1]/5,torch.tensor([[t[-1]/3600]],dtype=torch.float32))
    root=Path(folder)
    result={}
    for name in ['fixed_mlp','learned_mlp','random']:
        net=reload_net(root/f'{name}_{test_seed}.json')
        result[name]=100*net(x).item()
    for directory,model,direct,distilled in [(root,'ga','pysr_D','pysr_teacher'),
            (root/'single_bank','one_nn','one_pysr','one_distil')]:
        net=reload_net(directory/f'ga_{test_seed}.json')
        z=net[0](x)
        result[model]=100*net[1](z).item()
        cols={f'x{j}':value for j,value in enumerate(z[0].tolist())}
        if model=='one_nn':
            result['single_x']=cols['x0']
        table=pd.read_csv(directory/'symbol_selected.csv')
        for key,target in [(direct,'D'),(distilled,'teacher')]:
            eq=table[(table.test_seed==test_seed)&(table.target==target)].formula_mAh.item()
            result[key]=float(formula(eq,cols))
    return result
