"""Differentiable bank of dimensionless functionals of realized V(t), I(t) and duration."""
from pathlib import Path
import hashlib, json, math, sys, time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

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
PARAMS.update(slope=['u','p'],peak=['u','p'],decay=['u','tau_s'],moving_gate=['u','a','p','q0'])

# A fixed set of ten families for the tutorial. Each one has learnable parameters.
DEMO = [GENES[i] for i in (0, 2, 6, 7, 13, 15, 16, 11, 9, 21)]

def torch_setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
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
        q=(j.cumsum(1)-.5*j)*(h/n) if ('gated' in self.kinds or 'moving_gate' in self.kinds) else None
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
            elif kind=='moving_gate':
                u,a,b,q0=args
                f=smooth(v-u-a*j)*power(jp,b)*torch.sigmoid(55*(q-q0))
            elif kind=='decay':
                u,tau=args
                f=smooth(v-u)*torch.exp((r-1)*h*3600/tau)
            elif kind=='slope':
                u,b=args
                dj=F.pad(j.diff(dim=1),(1,0))*(n/h)
                f=smooth(v-u)*power(dj.abs(),b)
            elif kind=='peak':
                u,b=args
                out.append((smooth(v-u)*power(jp,b)).amax(1))
                continue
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

def split(df,rotation):
    train,valid,test=rotation
    # Entire optimization seed reserved for validation, another for final testing.
    # Keep all GA selection within the discovery seed; split by rounded electrical path.
    def idx(mask):return torch.tensor(np.flatnonzero(mask),dtype=torch.long)
    a=df.seed==train
    return idx(a & (df.group%5!=0)),idx(a & (df.group%5==0)),idx(df.seed==valid),idx(df.seed==test)
def export_net(net,out):
    payload={'spec':net[0].spec(),'weights':{k:v.detach().cpu().tolist() for k,v in net.state_dict().items()}}
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False))
    temp.replace(out)
def reload_net(out):
    a=json.loads(Path(out).read_text())
    b=Bank(a['spec'])
    h=Readout(torch.ones(2,len(a['spec'])))
    m=nn.Sequential(b,h)
    m.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in a['weights'].items()})
    return m.eval()
