"""Stage 2. Evolve descriptor sets and retrain the finalists end to end."""
from temporal import *
import random

# Balanced numbers of distinct MLP fits for both search policies at each restart.
# Population, rounds including the initial population, restarts, screening updates, final epochs.
BUDGETS={'light':(8,3,1,50,4),'study':(16,7,2,110,18),'full':(32,30,3,200,60)}
KMAX=6

def layers(rows):
    """Pareto depth in (k, RMSE); keep the best two parents at each occupied k."""
    scored=[]
    for row in sorted(rows,key=lambda a:(a['inner_RMSE'],a['k'])):
        r=1+max([l for k,l,_ in scored if k<=row['k']] or [0])
        scored.append((row['k'],r,row))
    return [(depth,row) for k,depth,row in scored if sum(kk==k and ll<depth for kk,ll,_ in scored)<2]

def offspring(pool,rng,size):
    def pick():
        race=rng.choices(pool,k=3)
        return min(race,key=lambda t:(t[0],rng.random()))[1]['geno']
    a,b=pick(),pick()
    if rng.random()<.8:
        union=sorted(set(a+b))
        child=set(rng.sample(union,rng.choice((len(a),len(b)))))
    else:child=set(a)
    op=rng.choice(['delete','add','swap','swap','split'])
    if op in ('delete','swap') and (len(child)>1 or op=='swap'):
        child.remove(rng.choice(sorted(child)))
    if op in ('add','swap','split') and len(child)<KMAX:
        avail=sorted(set(range(size))-child)
        if op=='split':
            # A second member of the same exposure family, at a distinct learned operating point.
            cousins=[j for j in avail if GENES[j][0] in {GENES[m][0] for m in child}]
            avail=cousins or avail
        child.add(rng.choice(avail))
    return tuple(sorted(child))

def screen(z,y,tr,iv,method,rep,mode):
    pop,ng,_,steps,_=BUDGETS[mode]
    n=z.shape[1]; rng=random.Random(411+rep)
    used=set(); records=[]; pool=[]
    for gen in range(ng):
        for pos in range(pop):
            for attempt in range(1000):
                if method=='random' or gen==0 or rng.random()<.15 or attempt>40:
                    k=1+pos%KMAX if gen==0 else rng.randint(1,KMAX)
                    geno=tuple(sorted(rng.sample(range(n),k)))
                else:
                    geno=offspring(pool,rng,n)
                if geno not in used:break
            else:raise RuntimeError("No new chromosome")
            used.add(geno)
            # Cached columns from stage 1. The screening MLP has independent weights per chromosome.
            zz=z[:,list(geno)]
            head=module_fit(zz,y,tr,iv,1163+rep,steps,192)
            with torch.no_grad(): pred=head(zz[iv])
            err=100*(pred-y[iv]).square().mean().sqrt().item()
            records.append(dict(method=method,restart=rep,generation=gen,k=len(geno),
                                geno=geno,inner_RMSE=err))
        pool=layers(records)
    return records

def stage2(rot,mode='study',folder='results'):
    torch_setup();out=Path(folder)
    df,x=get_data();y=torch.tensor(df.D.to_numpy()/100,dtype=torch.float32)
    rotation=ROTATIONS[rot]; fit,val,test=rotation; tr,iv,va,te=split(df,rotation)
    bank=reload_net(out/f'learned_mlp_{test}.json')[0]
    genes=bank.spec(); idx=torch.arange(len(df))
    z=infer(bank,x,idx)
    pop,ng,reps,steps,epochs=BUDGETS[mode]
    records=[];tic=time.time()
    for method in ('ga','random'):
        for rep in range(reps):
            block=screen(z,y,tr,iv,method,rep,mode)
            records+=block
            print(test,method,rep,len(block),'inner screen',round(min(r['inner_RMSE'] for r in block),2),
                  't',int(time.time()-tic),flush=True)
    pd.DataFrame(records).to_csv(out/f'search_{test}.csv',index=False)
    champions=[]; scores=[]
    for method in ('ga','random'):
        for k in range(1,KMAX+1):
            r=min((r for r in records if r['method']==method and r['k']==k),key=lambda a:a['inner_RMSE'])
            geno=r['geno']; subgenes=[genes[g] for g in geno]
            net,hist,epoch=train_network(subgenes,x,y,tr,iv,770+k,True,epochs,
                                        80 if mode=='light' else 250,z[:,list(geno)])
            with torch.no_grad():
                vp=infer(net,x,va)
            err=100*(vp-y[va]).square().mean().sqrt().item()
            scores.append(dict(method=method,k=k,geno=geno,
                               kinds='|'.join(s[0] for s in subgenes),n_constants=len(net[0].keys),
                               n_states=net[0].kinds.count('memory'),inner_screen=r['inner_RMSE'],
                               inner_refit=hist[epoch]['inner_RMSE'],epoch=epoch,val_RMSE=err,
                               spec=json.dumps(net[0].spec())))
            champions.append(net)
            print(test,method,k,geno,'validation',round(err,2),'t',int(time.time()-tic),flush=True)
    scores=pd.DataFrame(scores);scores['selected']=False
    # Prefer the smallest bank within 2% of the lowest validation RMSE per search method.
    for method,tab in scores.groupby('method'):
        ix=tab[tab.val_RMSE<=tab.val_RMSE.min()*1.02].sort_values('k').index[0]
        scores.loc[ix,'selected']=True
    scores.to_csv(out/f'front_{test}.csv',index=False)
    # Freeze before any held-out comparisons. Export for follow-up prediction without retraining.
    pred=df[['id','seed','D','window','family']].iloc[te.numpy()].copy()
    for which in ('ga','random'):
        ix=scores.index[(scores.method==which)&scores.selected][0]
        net=champions[ix]; spec=scores.loc[ix]
        export_net(net,out/f'{which}_{test}.json')
        pred[which]=infer(net,x,te).numpy()*100
        if which=='ga':
            frozen=df[['id','seed','D','window']].copy()
            frozen['split']=np.select([df.seed==fit,df.seed==val],['fit','val'],default='test')
            raw=infer(net[0],x,idx)
            with torch.no_grad(): frozen['teacher']=net[1](raw).numpy()*100
            for j,vec in enumerate(raw.T):frozen[f'x{j}']=vec.numpy().astype(float)
            frozen.to_csv(out/f'bank_{test}.csv',index=False)
            fixed=module_fit(z[:,list(spec.geno)],y,tr,iv,770+int(spec.k),80 if mode=='light' else 250)
            with torch.no_grad():pred['ga_warm']=fixed(z[te][:,list(spec.geno)]).numpy()*100
    initial=pd.read_csv(out/f's1_{test}.csv').iloc[te.numpy()]
    pred[initial.columns]=initial.values
    pred.to_csv(out/f'held_{test}.csv',index=False)
