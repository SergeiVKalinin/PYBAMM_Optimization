"""Training with fixed reference scales. Only discovery examples enter the search."""
import copy
import time
import numpy as np
import torch
from torch import nn
from temporal import Bank, Readout, DEMO, infer, loss_fn, subset, split


class Fold:
    """The tensors fed to a network are voltage, normalized current and duration."""
    def __init__(self, df, x, rotation, device):
        self.df, self.rotation = df, rotation
        self.device = torch.device(device)
        self.x = tuple(t.to(device) for t in x)
        self.y = torch.as_tensor(df.D.to_numpy()/100, dtype=torch.float32, device=device)
        self.tr,self.inner,self.val,self.test = [v.to(device) for v in split(df,rotation)]
        self.all = torch.arange(len(df),device=device)
        self.win = self.inner[torch.as_tensor(df.window.to_numpy(),device=device)[self.inner]]
        if min(len(self.tr),len(self.inner),len(self.val),len(self.test))<2:
            raise ValueError("All four data partitions must contain multiple examples.")


def score(p,y):
    return float((p-y).square().mean().sqrt().item()*100)


@torch.no_grad()
def predict(net, data, ix):
    return infer(net,data.x,ix,batch=512)


def train(genes, data, seed, *, steps=0, epochs=0, batch=192, warmup=40,
          adapt=True, tutorial=False, verbose=False):
    """Each child inherits the bank and gets a new MLP. Warm-up trains only the MLP.
    'steps' is the exact joint update budget. 'epochs' uses full passes for refits.
    Selection uses the internal holdout. The tutorial also returns its last epoch.
    """
    dev=data.device
    torch.manual_seed(int(seed))
    b=Bank(genes).to(dev)
    if not adapt:
        b.requires_grad_(False)
    tr,iv,y = data.tr,data.inner,data.y
    g=torch.Generator(device=dev).manual_seed(int(seed)+419)
    z=predict(b,data,tr)
    head=Readout(z)
    head=head.to(dev)
    model=nn.Sequential(b,head)
    opt=torch.optim.AdamW(head.parameters(),lr=.009,weight_decay=.001)
    for _ in range(warmup):
        ii=torch.randint(len(tr),(batch,),generator=g,device=dev)
        opt.zero_grad(set_to_none=True)
        loss_fn(head(z[ii]),y[tr[ii]]).backward()
        nn.utils.clip_grad_norm_(head.parameters(),3.)
        opt.step()
    groups=[dict(params=head.parameters(),lr=.0026,weight_decay=.0004)]
    if adapt and len(b.keys):
        groups.append(dict(params=b.parameters(),lr=.008,weight_decay=0.))
    opt=torch.optim.AdamW(groups)
    total=epochs*((len(tr)+batch-1)//batch) if epochs else steps
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(1,total),eta_min=.00025)
    history=[]
    champion=None
    best=float('inf')
    def record(epoch):
        nonlocal champion,best
        err=score(predict(model,data,iv),y[iv])
        if not np.isfinite(err):
            raise FloatingPointError(f'Nonfinite loss for {genes} at {epoch}')
        rec=dict(epoch=int(epoch),rmse=err)
        if tutorial:
            rec.update(train=score(predict(model,data,tr),y[tr]),genes=b.spec())
        if verbose and (epoch==epochs or epoch%5==0):
            print(f"Epoch {epoch}/{epochs} · inner RMSE {err:.3f} mAh",flush=True)
        history.append(rec)
        if err<best:
            best=err
            champion=copy.deepcopy(model.state_dict())
    def update(indices):
        opt.zero_grad(set_to_none=True)
        pred=model(subset(data.x,indices))
        loss_fn(pred,y[indices]).backward()
        nn.utils.clip_grad_norm_(model.parameters(),4.)
        opt.step()
        schedule.step()
    record(0)
    if epochs:
        for ep in range(1,epochs+1):
            order=tr[torch.randperm(len(tr),device=dev,generator=g)]
            for indices in order.split(batch):
                update(indices)
            record(ep)
    else:
        for step in range(1,steps+1):
            update(tr[torch.randint(len(tr),(batch,),device=dev,generator=g)])
            if step==steps or step%max(1,steps//4)==0:
                record(step)
    if not tutorial:
        model.load_state_dict(champion)
    return model.eval(),history


def demo_run(data,epochs=30,seed=720):
    """The two runs share their initial weights, ordering, warm-up and optimizer."""
    _,fix=train(DEMO,data,seed,epochs=epochs,warmup=250,batch=256,adapt=False,tutorial=True)
    net,history=train(DEMO,data,seed,epochs=epochs,warmup=250,batch=256,tutorial=True)
    for ref,r in zip(fix,history):
        r['fixed']=ref['rmse']
    a=predict(Bank(DEMO).to(data.device),data,data.tr)
    b=predict(net[0],data,data.tr)
    return history,a.cpu().numpy(),b.cpu().numpy(),(100*data.y[data.tr]).cpu().numpy(),net


def diagnostics(net,data):
    """Pearson correlations, entropy rank of centered standardized columns, and
    a ridge polynomial (degree 2) proxy. The proxy is diagnostic only.
    """
    tr,iv=data.tr,data.inner
    z=predict(net[0],data,tr).cpu().numpy().astype(float)
    w=predict(net[0],data,iv).cpu().numpy().astype(float)
    mu=z.mean(0)
    sd=z.std(0)
    sd[sd<1e-10]=1.
    z,w=(z-mu)/sd,(w-mu)/sd
    corr=np.clip(z.T@z/len(z),-1.,1.)
    eig=np.linalg.eigvalsh(corr)
    vals=eig[eig>1e-10]
    if len(vals):
        p=vals/vals.sum()
        rank=float(np.exp(-(p*np.log(p)).sum()))
    else:
        rank=0.
    np.fill_diagonal(corr,1.)
    a,b=np.triu_indices(z.shape[1])
    def poly(x):
        return np.column_stack((np.ones(len(x)),x,x[:,a]*x[:,b]))
    A,B=poly(z),poly(w)
    beta=np.linalg.solve(A.T@A+np.eye(A.shape[1])*.01,A.T@data.y[tr].cpu().numpy())
    err=100*np.sqrt(np.mean((np.maximum(0,B@beta)-data.y[iv].cpu().numpy())**2))
    return corr.round(8).tolist(),rank,float(err)
