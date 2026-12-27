"""All panels use predictions, training logs or validation curves from this run."""
from pathlib import Path
import json, ast
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.lines import Line2D

NAVY='#173c59'; GREEN='#08766d'; BLUE='#3872aa'; RUST='#b84b23'; GRAY='#687a84'; GRID='#dbe4eb'
COLORS=[NAVY,GREEN,RUST]
def setup():
    mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'text.color':NAVY,
        'font.family':'DejaVu Sans','axes.titlesize':11,'axes.titleweight':'bold','axes.labelcolor':NAVY,
        'xtick.color':GRAY,'ytick.color':GRAY,'xtick.major.size':0,'ytick.major.size':0,
        'axes.titlelocation':'left','axes.titlecolor':NAVY,'axes.labelsize':10,
        'font.size':10,'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':9,
        'savefig.facecolor':'white','figure.facecolor':'white'})
def export(fig,path):
    fig.savefig(path,dpi=162,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
def header(fig,title,subtitle,x=.04):
    fig.text(x,.988,title,fontsize=16,weight='bold',va='top')
    fig.text(x,.914,subtitle,fontsize=10.2,va='top',color=GRAY)
def scores(root,dest):
    data=pd.read_csv(root/'metrics.csv')
    names=['Fixed bank + ridge','Fixed bank + MLP','Learned bank + MLP','Random subset + MLP','GA subset + MLP',
           'PySR fitted to deposition','PySR fitted to MLP','One exposure + MLP','One exposure + PySR']
    keys=['fixed_ridge','fixed_mlp','learned_mlp','random','ga','pysr_D','pysr_teacher','one_nn','one_pysr']
    colors=[GRAY,BLUE,GREEN,GRAY,NAVY,RUST,RUST,NAVY,RUST]
    fig,axes=plt.subplots(1,2,figsize=(11.2,5.5),sharey=True)
    fig.subplots_adjust(top=.768,left=.25,right=.976,bottom=.105,wspace=.12)
    header(fig,'How much accuracy survives compression?', 'Held-out gross deposition error in mAh. Shorter bars are better. Each panel has its own scale.',.022)
    ticks=[10,9,8,6.55,5.55,4.55,3.55,2.1,1.1]
    for col,(key,ax) in enumerate(zip(['all','window'],axes)):
        sub=data[data.domain==key].set_index('key')
        vals=sub.loc[keys].RMSE.to_numpy()
        ax.barh(ticks,vals,height=.60,color=colors)
        ax.set_title(('All completed charges' if col==0 else 'Restricted electrical window')+f"   ·   {sub.n.iloc[0]:,}",pad=11)
        if col==0: ax.set_yticks(ticks,labels=names,fontsize=10,color=NAVY)
        ax.set_xlim(0,vals.max()*1.23);ax.set_ylim(.5,10.6)
        for y,a,c in zip(ticks,vals,colors):
            ax.text(a+vals.max()*.018,y,f'{a:.2f}',va='center',fontsize=9.3,color=c,weight='bold')
        ax.set_xlabel('RMSE (mAh)',labelpad=5)
        ax.xaxis.set_major_locator(MaxNLocator(5));ax.grid(axis='x',color=GRID,lw=.7)
    export(fig,dest/'01_scores.png')
def frontier(root,dest):
    data=pd.read_csv(root/'fronts.csv')
    tests=data.test_seed.unique()
    fig,axes=plt.subplots(2,len(tests),squeeze=False,figsize=(4.1*len(tests)+.9,6.35),sharex='row')
    fig.subplots_adjust(top=.784,bottom=.10,left=.078 if len(tests)>1 else .17,right=.977,wspace=.23,hspace=.52)
    if len(tests)>1:header(fig,'Network training and descriptor selection','Top row uses discovery histories only. Bottom row uses the separate validation seed. Stars mark the two selected subsets.',.035)
    for j,seed in enumerate(tests):
        a,b=axes[:,j]
        for model,c,label in [('fixed_mlp',GRAY,'Fixed'),('learned_mlp',GREEN,'Trainable')]:
            hist=json.loads((root/f'history_{model}_{seed}.json').read_text())
            y=[r['inner_RMSE'] for r in hist['history']]
            a.plot(y,lw=1.5,c=c,label=label)
            i=hist['winner'];a.scatter(i,y[i],s=43,ec='white',color=c,zorder=4)
        a.set_title(f'Test seed {seed}',pad=10)
        a.set_xlabel('Joint training epoch')
        a.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        for method,c,label in [('random',GRAY,'Random'),('ga',NAVY,'Genetic')]:
            g=data[(data.test_seed==seed)&(data.method==method)].sort_values('k')
            b.plot(g.k,g.val_RMSE,':',lw=1,c=c,alpha=.7)
            b.step(g.k,g.val_RMSE.cummin(),where='post',label=label,color=c,lw=2)
            b.scatter(g.k,g.val_RMSE,color=c,s=23)
            b.scatter(g[g.selected].k,g[g.selected].val_RMSE,marker='*',s=180,ec='white',color=c,zorder=4)
        b.set_xticks(range(1,7));b.set_xlabel('Descriptor budget')
        for ax in a,b:
            ax.grid(axis='y',color=GRID,lw=.75)
            if j==0:ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1.15),borderaxespad=0)
        if j==0:a.set_ylabel('Inner RMSE (mAh)');b.set_ylabel('Validation RMSE (mAh)')
    export(fig,dest/'02_selection.png')
def parity(root,dest):
    d=pd.read_csv(root/'heldout.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4.48),sharex=True,sharey=True)
    fig.subplots_adjust(left=.078,right=.975,top=.726,bottom=.138,wspace=.16)
    header(fig,'Where do the predictions fail?','One point per held-out waveform. Darker bins contain more histories. A dashed line marks exact prediction.',.028)
    cmap=mpl.colors.LinearSegmentedColormap.from_list('density',['#a8d6cf',GREEN,NAVY])
    mx=1.12*max(d.D.max(),d.learned_mlp.max(),d.ga.max(),d.pysr_D.max())
    for j,(key,t) in enumerate(zip(['learned_mlp','ga','pysr_D'],['24 learned descriptors','GA-selected descriptors','Symbolic equation for D'])):
        ax=axes[j]
        x,y=np.log10(d.D+1),np.log10(d[key]+1)
        ax.hexbin(x,y,gridsize=50,cmap=cmap,mincnt=1,bins='log',linewidths=.1)
        ax.plot([0,np.log10(mx)]*1,[0,np.log10(mx)],ls='--',c=RUST,lw=1.25)
        ticks=[0,10,100,1000,3000]
        ax.set_xticks(np.log10(np.array(ticks)+1),[str(v) for v in ticks]); ax.set_yticks(np.log10(np.array(ticks)+1),[str(v) for v in ticks])
        ax.set_xlim(-.06,np.log10(mx)+.08);ax.set_ylim(-.06,np.log10(mx)+.08)
        ax.grid(color=GRID,alpha=.55);ax.set_title(t,pad=10)
        ax.set_xlabel('Simulated deposition (mAh)')
        if j==0:ax.set_ylabel('Prediction (mAh)')
    fig.text(.974,.001,'Both axes use log₁₀(1 + mAh) spacing.',fontsize=8.5,ha='right',color=GRAY)
    export(fig,dest/'03_parity.png')
def compact(root,dest):
    pars=pd.read_csv(root/'single.csv')
    if not all(pars.kind=='moving'):return
    d=pd.read_csv(root/'heldout.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.68))
    fig.subplots_adjust(top=.724,bottom=.155,wspace=.245,left=.085,right=.968)
    header(fig,'A recurring exposure with a current-dependent threshold','Each single-descriptor winner was fitted independently. The threshold locates a smooth transition in a predictor.',.024)
    x=np.linspace(0,20,101)
    for q,c in zip(pars.itertuples(),COLORS):
        u,a,p=json.loads(q.params)
        axes[0].plot(x,u+a*x/5,lw=1.8,color=c,label=f'{q.test_seed}    p = {p:.3f}')
        k=d[d.seed==q.test_seed].sort_values('single_x')
        axes[1].plot(k.single_x,k.one_pysr,color=c,lw=1.65,label=str(q.test_seed))
    axes[0].axhline(4.2,ls='--',color=GRAY,lw=1)
    axes[0].text(.03,.83,'4.20 V window limit',transform=axes[0].transAxes,color=GRAY,fontsize=9)
    axes[0].set(title='Threshold versus charging current',xlabel='Current (A)',ylabel='Threshold (V)')
    axes[0].legend(title='Test seed and exponent',loc='lower right',fontsize=8.5,title_fontsize=8.5)
    axes[1].scatter(d.single_x,d.D,s=3.5,c=GRAY,lw=0,alpha=.13,zorder=0)
    axes[1].set(title='Frozen exposure and fitted PySR curves',xlabel='Dimensionless exposure',ylabel='Gross deposition (mAh)')
    for ax in axes:ax.grid(color=GRID,lw=.75); ax.title.set_y(1.05)
    export(fig,dest/'04_threshold.png')
def draw(folder='results',dest='figures'):
    root=Path(folder);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    setup()
    for fn in [scores,frontier,parity,compact]:fn(root,dest)
if __name__=='__main__':
    import sys
    draw(*sys.argv[1:])
