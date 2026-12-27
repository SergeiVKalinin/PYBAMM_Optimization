"""Exploratory test of the smallest GA model, with its own frozen bank."""
from evolution import *
import ast

def compact_one(folder='results',mode='study'):
    torch_setup()
    root=Path(folder); out=root/'single_bank';out.mkdir(exist_ok=True)
    df,x=get_data()
    y=torch.tensor(df.D.to_numpy()/100,dtype=torch.float32);idx=torch.arange(len(df))
    for rot in ROTATIONS[:1 if mode=='light' else 3]:
        fit,val,test=rot
        tr,iv,_,_=split(df,rot)
        bank=reload_net(root/f'learned_mlp_{test}.json')[0]
        # Reconstruct precisely the k=1 model retained after joint training.
        front=pd.read_csv(root/f'front_{test}.csv')
        winner=front.query("method=='ga' and k==1").iloc[0]
        gene=ast.literal_eval(winner.geno)[0]
        z=infer(bank,x,idx)[:,[gene]]
        net,_,ep=train_network([bank.spec()[gene]],x,y,tr,iv,771,True,BUDGETS[mode][-1],
                               80 if mode=='light' else 250,z)
        a=json.loads(winner.spec)[0]
        assert a[0]==net[0].kinds[0] and ep==winner.epoch
        np.testing.assert_allclose(net[0].spec()[0][1],a[1],rtol=1e-5)
        export_net(net,out/f'ga_{test}.json')
        frame=df[['id','D','seed','window']].copy()
        frame['split']=np.select([df.seed==fit,df.seed==val],['fit','val'],default='test')
        zz=infer(net[0],x,idx)
        with torch.no_grad():frame['teacher']=100*net[1](zz).numpy()
        frame['x0']=zz.numpy().astype(float).flatten()
        frame.to_csv(out/f'bank_{test}.csv',index=False)
        print(test,'single',net[0].spec(),flush=True)
if __name__=='__main__':compact_one(*sys.argv[1:])
