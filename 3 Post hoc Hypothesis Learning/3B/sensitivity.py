"""Exploratory test after observing the recurrence of the moving-threshold family.
Change initial parameters, or constrain the slope to zero, and repeat the same one-feature fit.
These controls are not additional candidates in the primary selection."""
from evolution import *
def sensitivity(rot,mode='study',folder='results'):
    torch_setup()
    df,x=get_data()
    y=torch.tensor(df.D.to_numpy()/100,dtype=torch.float32)
    fit,val,test=ROTATIONS[rot]
    tr,iv,va,te=split(df,ROTATIONS[rot])
    rows=[]
    for name,g in [('zero slope',('joint',(4.10,1.8))),('original',GENES[7]),('low',GENES[8]),('negative slope',GENES[23])]:
        net,hist,ep=train_network([g],x,y,tr,iv,771,True,BUDGETS[mode][-1],80 if mode=='light' else 250)
        final=net[0].spec()[0][1]
        if g[0]=='joint':final.insert(1,0.)
        pred=100*infer(net,x,te).numpy()
        m=df.window.to_numpy()[te.numpy()]
        true=df.D.to_numpy()[te.numpy()]
        rows.append(dict(seed=test,start=name,initial=str(g[1]),u=final[0],a=final[1],p=final[2],
                         epoch=ep,inner=hist[ep]['inner_RMSE'],validation=rmse(100*infer(net,x,va),100*y[va]),
                         rmse=rmse(pred,true),window_rmse=rmse(pred[m],true[m]),n=len(te),nw=m.sum()))
    result=pd.DataFrame(rows)
    result.to_csv(Path(folder)/f'sensitivity_{test}.csv',index=False)
    print(result.round(4).to_string(index=False))
if __name__=='__main__':
    sensitivity(int(sys.argv[1]),*sys.argv[2:])
