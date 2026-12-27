"""Differentiable bank of dimensionless functionals of realized V(t), I(t) and duration."""
from pathlib import Path
import hashlib, json, math, sys, time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROTATIONS = [(42,12345,67890), (12345,67890,42), (67890,42,12345)]
# V / 1 V, I / 5 A, time / 3600 s, D / 100 mAh. J is signed, charging positive.
# Family definitions: (name, starting parameters). A duplicate family can measure distinct regimes.
GENES = [
    ('voltage',(3.9,1.)), ('voltage',(4.23,2.)), ('current',(1.2,1.)), ('current',(2.8,1.5)),
    ('joint',(3.8,1.)), ('joint',(4.28,1.5)), ('joint',(4.1,2.)),
    ('moving',(4.10,.050,1.8)), ('moving',(3.94,.012,1.)),
    ('gated',(.35,1.8)), ('gated',(.54,1.)), ('memory',(3.85,60.)), ('memory',(4.1,260.)),
    ('reverse',(.12,1.)), ('reverse',(.5,1.7)), ('early',(.22,4.)), ('late',(.7,3.85)),
    ('duration',()), ('net',()), ('positive',()), ('variation',()), ('dwell',(4.12,)),
    ('joint',(4.52,1.2)), ('moving',(4.27,-.032,1.55))]
BOUNDS = {'u':(3.40,4.90),'p':(.65,3.0),'c':(0.,4.0),'a':(-.15,.24),
          'q0':(.015,.7),'tau_s':(5.,900.),'center':(.04,.96)}
PARAMS = {'voltage':['u','p'],'current':['c','p'],'joint':['u','p'],'moving':['u','a','p'],
          'gated':['q0','p'],'memory':['u','tau_s'],'reverse':['c','p'],'early':['center','u'],
          'late':['center','u'],'dwell':['u'],'duration':[],'net':[],'positive':[],'variation':[]}
def torch_setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
def get_data(folder='inputs', bins=512):
    with np.load(Path(folder)/'waveforms.npz',allow_pickle=False) as f:
        vi=f['VI']; duration=f['T']; d=f['D']; ids=f['ID']; seed=f['seed']
    df=pd.read_csv(Path(folder)/'groups.csv')
    assert np.array_equal(ids,df.candidate_id.to_numpy()) and len(set(ids))==len(ids)
    assert np.isfinite(vi).all() and np.isfinite(d).all() and min(d)>=0 and min(duration)>0
    df=pd.DataFrame(dict(id=ids,seed=seed,D=d,window=df.within_diagnostic_window,
                         family=df.grammar,T_s=duration))
    # Group equal discretized histories for internal splitting without consulting D.
    # Never use protocol family, ID or any simulator response as a network feature.
    assert vi.shape[1]%bins==0
    if bins!=512: vi=vi.reshape(len(vi),bins,-1,2).mean(2)
    df['group']=[int.from_bytes(hashlib.sha256(np.round(np.r_[w.astype(float).ravel(),t],6).tobytes()).digest()[:4],'little')
                 for w,t in zip(vi,duration)]
    return df,(torch.tensor(vi[:,:,0]),torch.tensor(vi[:,:,1]/5),torch.tensor(duration[:,None]/3600,dtype=torch.float32))
def subset(x,i):
    return tuple(t[i] for t in x)
def smooth(z):
    return F.softplus(z,beta=65.)
def power(z,p):
    return z.clamp_min(1e-12).pow(p)
def exponential(z,h,tau):
    """Exact causal first-order filter of a binwise-constant input, zero initial condition.
    Output is state at each right edge. FFT padding prevents wrap-around."""
    n=z.shape[1]; delay=torch.arange(n,dtype=z.dtype,device=z.device)
    a=(h*3600/n)/tau
    kernel=(-torch.expm1(-a))*torch.exp(-a*delay)
    return torch.fft.irfft(torch.fft.rfft(z,n=2*n)*torch.fft.rfft(kernel,n=2*n),n=2*n)[:,:n]
class Bank(nn.Module):
    def __init__(self,genes):
        super().__init__()
        self.kinds=[g[0] for g in genes]
        self.keys=[k for kind in self.kinds for k in PARAMS[kind]]
        bounds=np.array([BOUNDS[k] for k in self.keys],float).reshape(-1,2)
        v=np.array([p for _,params in genes for p in params],float)
        assert len(v)==len(bounds)
        for i,k in enumerate(self.keys):
            if k=='tau_s':bounds[i]=np.log(bounds[i]);v[i]=np.log(v[i])
        lo,hi=bounds.T
        self.register_buffer('lo',torch.tensor(lo,dtype=torch.float32))
        self.register_buffer('span',torch.tensor(hi-lo,dtype=torch.float32))
        self.raw=nn.Parameter(torch.logit(torch.tensor((v-lo)/(hi-lo),dtype=torch.float32),eps=1.e-4))
    def parameters_physical(self):
        p=self.lo+self.span*self.raw.sigmoid()
        return [a.exp() if k=='tau_s' else a for k,a in zip(self.keys,p.unbind())]
    def spec(self):
        p=iter([a.item() for a in self.parameters_physical()])
        return [(kind,[next(p) for k in PARAMS[kind]]) for kind in self.kinds]
    def forward(self,x):
        v,j,h=x; jp=j.relu(); n=v.shape[1]
        r=(torch.arange(n,dtype=v.dtype,device=v.device)+.5)/n
        q=(j.cumsum(1)-.5*j)*(h/n) if 'gated' in self.kinds else None
        p=iter(self.parameters_physical()); out=[]
        for kind in self.kinds:
            args=[next(p) for name in PARAMS[kind]]
            if kind=='duration': out.append(h[:,0]);continue
            if kind=='variation':out.append(j.diff(dim=1).abs().sum(1));continue
            if kind=='voltage':u,b=args; f=power(smooth(v-u),b)
            elif kind=='current':c,b=args; f=power(smooth(j-c),b)
            elif kind=='reverse':c,b=args; f=power(smooth(-j-c),b)
            elif kind=='joint':u,b=args; f=smooth(v-u)*power(jp,b)
            elif kind=='moving':u,a,b=args; f=smooth(v-u-a*j)*power(jp,b)
            elif kind=='gated':q0,b=args; f=torch.sigmoid(55*(q-q0))*power(jp,b)
            elif kind=='memory':
                u,tau=args; z=smooth(v-u);f=z*exponential(z,h,tau)
            elif kind in ('early','late'):
                center,u=args
                f=torch.sigmoid((1 if kind=='late' else -1)*24*(r-center))*smooth(v-u)*jp
            elif kind=='dwell': f=torch.sigmoid((v-args[0])*50)
            elif kind=='positive': f=jp
            elif kind=='net': f=j
            else:raise ValueError(kind)
            out.append(f.mean(1)*h[:,0])
        return torch.stack(out,1)
@torch.no_grad()
def infer(model,x,idx,batch=384):
    return torch.cat([model(subset(x,ii)) for ii in idx.split(batch)])
def rmse(y,p):
    return np.mean((np.asarray(y,dtype=float)-np.asarray(p,dtype=float))**2)**.5
class Readout(nn.Module):
    """Asinh scales and standardization use initial training descriptors only."""
    def __init__(self,z):
        super().__init__()
        scale=z.square().mean(0).sqrt().clamp_min(1e-7)
        t=torch.asinh(z/scale)
        self.register_buffer('scale',scale)
        self.register_buffer('mean',t.mean(0))
        self.register_buffer('sd',t.std(0).clamp_min(1.e-3))
        self.net=nn.Sequential(nn.Linear(z.size(1),48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,z):
        t=(torch.asinh(z/self.scale)-self.mean)/self.sd
        return F.softplus(self.net(t).flatten(),beta=2)+1.e-6
def loss_fn(p,y):
    return (p-y).square().mean()+.55*(p.log1p()-y.log1p()).square().mean()
def module_fit(z,y,tr,va,rngseed,steps=180,batch=256):
    # Fixed-feature warmup. Controlled initial state for each comparison.
    torch.manual_seed(rngseed)
    head=Readout(z[tr])
    opt=torch.optim.AdamW(head.parameters(),lr=.009,weight_decay=.001)
    gen=torch.Generator().manual_seed(int(rngseed)+900)
    best=float('inf'); saved=None
    for step in range(steps):
        ii=tr[torch.randint(len(tr),(batch,),generator=gen)]
        opt.zero_grad(set_to_none=True)
        loss_fn(head(z[ii]),y[ii]).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
        opt.step()
        if step%20==19 or step==steps-1:
            with torch.no_grad():
                val=(head(z[va])-y[va]).square().mean().sqrt().item()
                if val<best:
                    best=val;saved={n:p.clone() for n,p in head.state_dict().items()}
    head.load_state_dict(saved)
    return head
def train_network(genes,x,y,tr,va,seed,train_bank=True,epochs=26,initsteps=200,init_z=None,batch=256):
    """Select on inner validation only. Fits with train_bank False and True share warmup and batches."""
    bank=Bank(genes)
    if init_z is None:
        init_z=torch.zeros((len(y),len(genes)))
        ix=torch.cat([tr,va]);init_z[ix]=infer(bank,x,ix)
    head=module_fit(init_z,y,tr,va,seed,initsteps)
    net=nn.Sequential(bank,head)
    groups=[{'params':head.parameters(),'lr':.0026,'weight_decay':.0004}]
    if train_bank: groups.append({'params':bank.parameters(),'lr':.008,'weight_decay':0})
    opt=torch.optim.AdamW(groups)
    rng=torch.Generator().manual_seed(seed+233)
    hist=[]; best=np.inf
    for epoch in range(epochs+1):
        if epoch:
            for gi,grp in enumerate(opt.param_groups):
                grp['lr']=(.0026 if gi==0 else .008)*(.13+.87*(.5+.5*math.cos(math.pi*(epoch-1)/epochs)))
            for ii in tr[torch.randperm(len(tr),generator=rng)].split(batch):
                opt.zero_grad(set_to_none=True)
                p=net(subset(x,ii)) if train_bank else head(init_z[ii])
                loss=loss_fn(p,y[ii]);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        with torch.no_grad():
            pred=infer(net,x,va) if train_bank else head(init_z[va])
            err=100*(pred-y[va]).square().mean().sqrt().item()
            hist.append(dict(epoch=epoch,inner_RMSE=err,params=bank.spec()))
            if err<best:
                best=err;winner=epoch;weights={k:v.clone() for k,v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.eval(),hist,winner

def split(df,rotation):
    train,valid,test=rotation
    # Entire optimization seed reserved for validation, another for final testing.
    # Keep all GA selection within the discovery seed; split by rounded electrical path.
    def idx(mask):return torch.tensor(np.flatnonzero(mask),dtype=torch.long)
    a=df.seed==train
    return idx(a & (df.group%5!=0)),idx(a & (df.group%5==0)),idx(df.seed==valid),idx(df.seed==test)
def export_net(net,out):
    payload={'spec':net[0].spec(),'weights':{k:v.detach().cpu().tolist() for k,v in net.state_dict().items()}}
    out.write_text(json.dumps(payload,separators=(',',':')))
def reload_net(out):
    a=json.loads(Path(out).read_text())
    b=Bank(a['spec'])
    h=Readout(torch.ones(2,len(a['spec'])))
    m=nn.Sequential(b,h)
    m.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in a['weights'].items()})
    return m.eval()
def stage1(rot,mode='study',folder='results'):
    torch_setup()
    out=Path(folder);out.mkdir(parents=True,exist_ok=True)
    df,x=get_data();y=torch.tensor(df.D.to_numpy()/100,dtype=torch.float32)
    rotation=ROTATIONS[rot]; tr,iv,va,te=split(df,rotation); test=rotation[2]
    print('Rotation', rotation, [len(i) for i in (tr,iv,va,te)],flush=True)
    epochs={'study':30,'light':5,'full':80}[mode]
    initsteps=80 if mode=='light' else 250
    tic=time.time(); idx=torch.arange(len(df))
    z=infer(Bank(GENES),x,idx)
    model=Ridge(alpha=1).fit((s:=StandardScaler()).fit_transform(z[tr]),y[tr])
    preds={'fixed_ridge':np.maximum(0,100*model.predict(s.transform(z)))}
    for train,name in [(False,'fixed_mlp'),(True,'learned_mlp')]:
        net,history,winner=train_network(GENES,x,y,tr,iv,720,train,epochs,initsteps,z)
        export_net(net,out/f'{name}_{test}.json')
        (out/f'history_{name}_{test}.json').write_text(json.dumps(dict(history=history,winner=winner)))
        preds[name]=100*infer(net,x,idx).numpy()
        print(name, 'winner',winner,'inner',round(history[winner]['inner_RMSE'],2),'seconds',round(time.time()-tic,1),flush=True)
    pd.DataFrame(preds).to_csv(out/f's1_{test}.csv',index=False)
