"""Trace the one-descriptor hypothesis on two original seed-42 test histories."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plots import setup, export, header, BLUE, GREEN, RUST, GRID
from data_3b import _bin_means
from verify import formula


def show_pair(root, dest, examples):
    setup()
    pars=pd.read_csv(root/'single.csv').set_index('test_seed').loc[42]
    assert pars.kind=='moving'
    u,a,p=json.loads(pars.params)
    eq=pd.read_csv(root/'single_bank'/'symbol_selected.csv').query("test_seed==42 and target=='D'").formula_mAh.item()
    held=pd.read_csv(root/'heldout.csv').set_index('id')
    fig,axes=plt.subplots(3,2,figsize=(11.1,7.2),sharex='col')
    fig.subplots_adjust(left=.1,right=.97,top=.79,bottom=.10,wspace=.24,hspace=.22)
    header(fig,'What accumulates during one charge?',
           'Dashed lines show the fitted voltage transition. The vertical scales differ across histories.',.028)
    for col,(idx,region) in enumerate([('direct_DKL-GA_42_g001_p092','Outside the window'),
                                      ('direct_DKL-GA_42_g002_p090','Inside the window')]):
        d=pd.read_csv(examples/(idx+'.csv'),float_precision='round_trip')
        t=d.t_s.to_numpy()
        t=t-t[0]
        v,i=_bin_means(t,np.stack([d.voltage_V,d.charge_current_A])).T.astype(float)
        j=i/5
        ts=(np.arange(512)+.5)*t[-1]/512/60
        gate=u+a*j
        dx=np.logaddexp(0,65*(v-gate))/65*np.maximum(j,1e-12)**p*t[-1]/(3600*512)
        cumulative=dx.cumsum()
        pred=formula(eq,{'x0':cumulative[-1]})
        record=held.loc[idx]
        np.testing.assert_allclose(cumulative[-1],record.single_x,rtol=2.e-5)
        np.testing.assert_allclose(pred,record.one_pysr,atol=.002)
        ax,b,c=axes[:,col]
        ax.set_title(f'{region}   ·   {record.D:.1f} mAh simulated',pad=12)
        ax.plot(ts,v,c=BLUE,lw=1.7)
        ax.plot(ts,gate,c=RUST,ls='--',lw=1.5)
        b.plot(ts,i,c=BLUE,lw=1.5)
        c.plot(ts,cumulative,c=GREEN,lw=1.8)
        c.fill_between(ts,0,cumulative,color=GREEN,alpha=.10)
        c.text(.46 if col==0 else .03,.2 if col==0 else .86,f'PySR predicts {pred:.1f} mAh',transform=c.transAxes,fontsize=10,weight='bold',
               bbox=dict(fc='white',alpha=.85,ec='none'))
        c.set_xlabel('Elapsed time (minutes)')
        for panel in ax,b,c:
            panel.grid(color=GRID,linewidth=.8)
            panel.set_xlim(0,t[-1]/60)
        if col==0:
            ax.set_ylabel('Voltage (V)')
            b.set_ylabel('Charging current (A)')
            c.set_ylabel('Exposure to date')
    export(fig,dest/'05_histories.png')


if __name__=='__main__':
    show_pair(*map(Path,sys.argv[1:]))
