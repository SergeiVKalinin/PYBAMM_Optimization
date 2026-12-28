"""Sequential Bayesian family comparison with learned functional parameters.

Numerical integration over a declared Sobol prior grid approximates the
continuous structural-parameter posterior. At each node, positive-slope NIG
calibration evidence and predictive densities are integrated analytically.
The complete grid is always used for observed evidence. A deterministic
posterior quadrature view may compress candidate-design predictions only.
"""
from __future__ import annotations

import copy
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, stdtr, stdtrit

from ah_hypotheses import (HypothesisBank, HYPOTHESIS_NAMES, categorical_entropy,
                           stable_log_normalize, _probability_vector,
                           _stratified_sample_counts)
from ah_parameters import parameter_grid, functional_parameter_features


PARAMETER_DESIGN_PERMUTATION_SALT = 170731
PARAMETER_DESIGN_METHOD = "fixed_seed_permuted_systematic_posterior_quantiles"


def _logcdf(df, x):
    return np.log(np.maximum(stdtr(df, x), np.finfo(float).tiny))


def _t_logpdf(x, df):
    return (gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi)
            -(df+1)/2*np.log1p(np.square(x)/df))


def _weighted_quantile(values, weights, probabilities):
    order=np.argsort(values)
    vv=np.asarray(values)[order]; ww=np.asarray(weights)[order]
    cumulative=np.cumsum(ww); cumulative[-1]=1.
    return vv[np.minimum(np.searchsorted(cumulative, probabilities, side="left"),len(vv)-1)]


class ParametricHypothesisBank(HypothesisBank):
    """Joint posterior of four families, their shape parameters, β and σ²."""

    def __init__(self, config=None):
        base=HypothesisBank(config)
        self.__dict__.update(base.__dict__)
        self.grid=parameter_grid(self.config)
        self.grid_id=self.grid["grid_id"]
        self.n_nodes=int(self.grid["nodes_per_hypothesis"])
        self.full_node_count=self.n_nodes
        self.design_indices=None
        self.is_design_view=False
        self.fit(np.empty((0,4,self.n_nodes)),np.empty(0))

    def _features(self,F):
        F=np.asarray(F,float)
        if F.ndim==2 and F.shape==(4,self.n_nodes):
            F=F[None,:,:]
        if F.ndim!=3 or F.shape[1:]!=(4,self.n_nodes):
            raise ValueError(f"Expected parameterized features (N,4,{self.n_nodes}); frozen four-feature input is not sufficient")
        if not np.isfinite(F).all() or np.any(F < -1e-12):
            raise ValueError("Parameterized features must be finite and nonnegative")
        return np.maximum(F,0.)

    def fit(self,F,y):
        if getattr(self,"is_design_view",False):
            raise RuntimeError("A compressed design view cannot update scientific evidence")
        F=self._features(F)
        y=np.asarray(y,float).reshape(-1)
        if len(y)!=len(F) or not np.isfinite(y).all():
            raise ValueError("One finite transformed outcome per observed feature tensor is required")
        self.F=F.copy(); self.y=y.copy(); self.n_observations=len(y)
        self.models=[]; self.log_evidence=np.zeros(4)
        self.parameter_log_weights=np.empty((4,self.n_nodes))
        self.parameter_weights=np.empty_like(self.parameter_log_weights)
        for h in range(4):
            x=np.log1p(F[:,h,:]/self.feature_scales[h])
            precision=float(self.P0[0,0])+np.sum(x*x,axis=0)
            V=1./precision
            m=V*(float(self.P0[0,0]*self.m0[0])+np.sum(x*y[:,None],axis=0))
            a=self.a0+len(y)/2
            residual=y[:,None]-x*m[None,:]
            b=self.b0+.5*(np.sum(residual*residual,axis=0)+float(self.P0[0,0])*(m-self.m0[0])**2)
            b=np.maximum(b,np.finfo(float).tiny)
            nu=2*a; slope_scale=np.sqrt(b/a*V)
            log_sign=_logcdf(nu,m/slope_scale)
            logz=(-.5*len(y)*math.log(2*math.pi)+.5*(np.log(V)-math.log(self.V0[0,0]))
                  +self.a0*math.log(self.b0)-a*np.log(b)+gammaln(a)-gammaln(self.a0)
                  +log_sign-self._log_prior_sign)
            self.log_evidence[h]=float(logsumexp(logz)-math.log(self.n_nodes))
            self.parameter_log_weights[h]=logz-logsumexp(logz)
            self.parameter_weights[h]=np.exp(self.parameter_log_weights[h])
            model=dict(m=m,V=V,a=float(a),b=b,nu=float(nu),slope_scale=slope_scale,
                       log_sign=log_sign,log_evidence=logz)
            self._cache_moments(model)
            self.models.append(model)
        self.log_weights=stable_log_normalize(np.log(self.prior)+self.log_evidence)
        self.weights=np.exp(self.log_weights)
        return self

    @staticmethod
    def _cache_moments(model):
        m,s,nu=model["m"],model["slope_scale"],model["nu"]
        lower=-m/s
        ratio=np.exp(_t_logpdf(lower,nu)-model["log_sign"])
        ez=(nu+lower*lower)/(nu-1)*ratio
        ez2=(nu+lower*(nu+lower*lower)*ratio)/(nu-2)
        model["mean_beta"]=m+s*ez
        model["var_beta"]=s*s*np.maximum(ez2-ez*ez,0.)
        a,b,V=model["a"],model["b"],model["V"]
        log_ratio=_logcdf(2*(a-1),m*np.sqrt((a-1)/(b*V)))-model["log_sign"]
        model["mean_sigma2"]=b/(a-1)*np.exp(log_ratio)

    def design_view(self,n_nodes=None):
        """Permuted systematic posterior quadrature; scientific weights stay fixed.

        Only expected-information calculation uses this approximation. Actual
        data updates, prequential scores and held-out checks use the full bank.
        Original Sobol row order has low-bit structure: equally spaced CDF
        midpoints can select a narrow strip of the parameter domain. A fixed,
        outcome-independent per-family permutation breaks that alias before
        forming the posterior CDF. Returned indices always refer to original
        full-bank nodes, so DKL channels and calibration arrays remain aligned.
        """
        if self.is_design_view:
            raise RuntimeError("Construct a design view from the full posterior only")
        M=int(self.grid["config"]["design_nodes_per_hypothesis"] if n_nodes is None else n_nodes)
        if M<1:
            raise ValueError("At least one design node is required")
        view=object.__new__(ParametricHypothesisBank)
        view.__dict__=self.__dict__.copy()
        view.n_nodes=M;view.is_design_view=True
        quantiles=(np.arange(M)+.5)/M
        indices=[];models=[]
        for h,model in enumerate(self.models):
            seed=np.random.SeedSequence([int(self.grid["config"]["prior_seed"]),
                PARAMETER_DESIGN_PERMUTATION_SALT,h])
            permutation=np.random.default_rng(seed).permutation(self.n_nodes)
            cdf=np.cumsum(self.parameter_weights[h,permutation]);cdf[-1]=1.
            positions=np.minimum(np.searchsorted(cdf,quantiles,side="left"),self.n_nodes-1)
            ind=permutation[positions]
            indices.append(ind)
            models.append({key:(val[ind].copy() if isinstance(val,np.ndarray) and val.shape==(self.n_nodes,) else val)
                           for key,val in model.items()})
        view.design_indices=np.stack(indices)
        view.design_method=PARAMETER_DESIGN_METHOD
        view.design_permutation_salt=PARAMETER_DESIGN_PERMUTATION_SALT
        view.models=models
        view.parameter_weights=np.full((4,M),1./M)
        view.parameter_log_weights=np.full((4,M),-math.log(M))
        view.F=None
        view.full_parameter_ess=1./np.sum(self.parameter_weights**2,axis=1)
        return view

    def predict(self,F):
        F=self._features(F)
        means=np.zeros((len(F),4)); variances=means.copy()
        for h,model in enumerate(self.models):
            x=np.log1p(F[:,h,:]/self.feature_scales[h])
            mu=x*model["mean_beta"][None,:]
            var=x*x*model["var_beta"][None,:]+model["mean_sigma2"][None,:]
            w=self.parameter_weights[h]
            means[:,h]=mu@w
            variances[:,h]=np.maximum((var+mu*mu)@w-means[:,h]**2,0.)
        return means,np.sqrt(variances)

    def _log_predictive_many(self,F,values,*,sampled_h=None,sampled_node_indices=None):
        """Integrated family densities, optionally retaining generating-node densities.

        A node density conditions only on structural theta. Positive calibration
        slope and discrepancy variance remain analytically marginalized. Keeping
        the generating-node entries while forming the family mixtures avoids a
        second predictive-density pass for structural-parameter information.
        """
        F=self._features(F);values=np.asarray(values,float)
        if values.ndim!=2 or values.shape[0]!=len(F) or not np.isfinite(values).all():
            raise ValueError("Predictive outcome grid must have shape(N,S) and finite values")
        retain_nodes=sampled_h is not None or sampled_node_indices is not None
        node_logp=None
        if retain_nodes:
            if (not isinstance(sampled_h,(int,np.integer)) or not 0<=sampled_h<4
                    or sampled_node_indices is None):
                raise ValueError("Specify one generating hypothesis and its structural-node indices")
            sampled_node_indices=np.asarray(sampled_node_indices)
            if (sampled_node_indices.shape!=(values.shape[1],)
                    or sampled_node_indices.dtype.kind not in "iu"
                    or np.any(sampled_node_indices<0) or np.any(sampled_node_indices>=self.n_nodes)):
                raise ValueError("One valid integer structural-node index is required per predictive sample")
            node_logp=np.empty_like(values)
        result=np.empty((len(F),4,values.shape[1]))
        block=max(1,250000//max(1,self.n_nodes*values.shape[1]))
        for h,model in enumerate(self.models):
            m,V,b,a,nu=(model[k] for k in ["m","V","b","a","nu"])
            slope_var=b/a*V
            for start in range(0,len(F),block):
                end=min(start+block,len(F))
                x=np.log1p(F[start:end,h,:]/self.feature_scales[h])
                mu=x*m[None,:]
                scale2=b[None,:]/a*(1+x*x*V[None,:])
                covariance=b[None,:]/a*x*V[None,:]
                residual=values[start:end,None,:]-mu[:,:,None]
                normalized2=residual*residual/scale2[:,:,None]
                conditional_mean=m[None,:,None]+covariance[:,:,None]/scale2[:,:,None]*residual
                remaining=np.maximum(slope_var[None,:]-covariance*covariance/scale2,np.finfo(float).tiny)
                conditional_scale=np.sqrt(remaining[:,:,None]*(nu+normalized2)/(nu+1))
                log_sign_y=_logcdf(nu+1,conditional_mean/conditional_scale)
                base=_t_logpdf(residual/np.sqrt(scale2[:,:,None]),nu)-.5*np.log(scale2[:,:,None])
                logp=base+log_sign_y-model["log_sign"][None,:,None]
                result[start:end,h,:]=logsumexp(logp+self.parameter_log_weights[h][None,:,None],axis=1)
                if retain_nodes and h==sampled_h:
                    node_logp[start:end,:]=logp[:,sampled_node_indices,np.arange(values.shape[1])]
        return (result,node_logp) if retain_nodes else result

    def log_predictive(self,F,y):
        F=self._features(F);y=np.asarray(y,float)
        if y.ndim==0:
            y=np.full(len(F),float(y))
        y=y.reshape(-1)
        if len(y)!=len(F):
            raise ValueError("One outcome per candidate is required")
        return self._log_predictive_many(F,y[:,None])[:,:,0]

    def _sample_one_model(self,F,h,n_samples,rng,*,return_nodes=False):
        F=self._features(F);model=self.models[h]
        ind=rng.choice(self.n_nodes,size=int(n_samples),p=self.parameter_weights[h])
        m=model["m"][ind];s=model["slope_scale"][ind]
        survival=np.maximum(rng.random(n_samples),np.finfo(float).eps)*np.exp(model["log_sign"][ind])
        z=-stdtrit(model["nu"],np.maximum(survival,np.finfo(float).tiny))
        beta=m+s*z
        noise=np.sqrt(model["b"][ind]/model["a"]*(model["nu"]+z*z)/(model["nu"]+1))*rng.standard_t(model["nu"]+1,size=n_samples)
        x=np.log1p(F[:,h,ind]/self.feature_scales[h])
        values=x*beta[None,:]+noise[None,:]
        return (values,ind) if return_nodes else values

    def predictive_samples(self,F,n_samples=256,rng=None):
        F=self._features(F)
        rng=np.random.default_rng(0) if rng is None else rng
        if int(n_samples)<1:
            raise ValueError("n_samples must be positive")
        return np.stack([self._sample_one_model(F,h,int(n_samples),rng) for h in range(4)],axis=1)

    def _parameter_entropies(self):
        """Finite structural support entropy; repeated representatives are one state."""
        result=[]
        for h in range(4):
            weights=self.parameter_weights[h]
            if self.is_design_view and self.design_indices is not None:
                _,inverse=np.unique(self.design_indices[h],return_inverse=True)
                weights=np.bincount(inverse,weights=weights)
            result.append(categorical_entropy(weights))
        return np.asarray(result,float)

    def information_gain(self,F,rng=None,n_samples=None,focus=None,design_weights=None,
                         return_details=False,parameter_information_weight=None):
        """Estimate identity information plus weighted structural-parameter information.

        The V7 design criterion is I_q(H;Y) + lambda sum_h q_h I(theta_h;Y|H=h).
        Structural uncertainty is a finite posterior quadrature approximation;
        beta and sigma-squared are nuisance quantities integrated in every node
        density, not counted as additional targets of information gain.

        Existing information_nats/contribution fields remain hypothesis-only.
        New combined fields carry the criterion used for V7 acquisition. Raw
        per-hypothesis terms can be negative from Monte Carlo error; each summed
        information component is clipped to its own entropy bound and the
        clipping adjustments are reported. With lambda=0, structural components
        are zero and the V6 random stream and hypothesis-only score are retained.
        """
        F=self._features(F)
        if focus not in (None,"global"):
            raise ValueError("Only global epsilon-mixture hypothesis information is supported")
        if parameter_information_weight is None:
            parameter_information_weight=self.config.get("search",{}).get("parameter_information_weight",0.)
        try:
            parameter_information_weight=float(parameter_information_weight)
        except (TypeError,ValueError,OverflowError) as exc:
            raise ValueError("parameter_information_weight must be finite and nonnegative") from exc
        if not np.isfinite(parameter_information_weight) or parameter_information_weight<0:
            raise ValueError("parameter_information_weight must be finite and nonnegative")
        learn_parameters=parameter_information_weight>0
        rng=np.random.default_rng(0) if rng is None else rng
        samples=int(self.inference["information_samples"] if n_samples is None else n_samples)
        if samples<4:
            raise ValueError("Use at least four predictive samples")
        weights=_probability_vector(self.weights if design_weights is None else design_weights,4)
        logweights=np.full(4,-np.inf);positive=weights>0
        logweights[positive]=np.log(weights[positive]);logweights=stable_log_normalize(logweights)
        weights=np.exp(logweights);upper=categorical_entropy(weights)
        parameter_entropies=self._parameter_entropies()
        parameter_upper=float(weights@parameter_entropies)
        counts=_stratified_sample_counts(weights,samples)
        contributions=np.zeros((len(F),4));used=0
        parameter_information_by_h=np.zeros((len(F),4))
        if len(F) and (upper>1e-14 or (learn_parameters and parameter_upper>1e-14)):
            seeds=rng.integers(0,np.iinfo(np.int64).max,size=4)
            for h,count in enumerate(counts):
                if count==0:
                    continue
                local_rng=np.random.default_rng(int(seeds[h]))
                if learn_parameters:
                    values,node_indices=self._sample_one_model(F,h,int(count),local_rng,return_nodes=True)
                    logp,node_logp=self._log_predictive_many(
                        F,values,sampled_h=h,sampled_node_indices=node_indices)
                    if parameter_entropies[h]>1e-14:
                        parameter_information_by_h[:,h]=np.mean(node_logp-logp[:,h,:],axis=1)
                else:
                    values=self._sample_one_model(F,h,int(count),local_rng)
                    logp=self._log_predictive_many(F,values)
                mixture=logsumexp(logp+logweights[None,:,None],axis=1)
                contributions[:,h]=weights[h]*np.mean(logp[:,h,:]-mixture,axis=1)
            used=int(counts.sum())
        raw=contributions.sum(1);result=np.clip(raw,0.,upper)
        result[np.abs(result)<1e-12]=0.
        parameter_contributions=parameter_information_by_h*weights[None,:]
        parameter_raw=parameter_contributions.sum(1)
        parameter_result=np.clip(parameter_raw,0.,parameter_upper)
        parameter_result[np.abs(parameter_result)<1e-12]=0.
        combined=result+parameter_information_weight*parameter_result
        combined_raw=raw+parameter_information_weight*parameter_raw
        combined_upper=upper+parameter_information_weight*parameter_upper
        if (not np.isfinite(result).all() or not np.isfinite(contributions).all()
                or not np.isfinite(parameter_information_by_h).all()
                or not np.isfinite(combined).all() or not np.isfinite(combined_raw).all()
                or not np.isfinite(combined_upper)):
            raise FloatingPointError("Nonfinite parameter-marginal information estimate")
        if not return_details:
            return combined
        return {"information_nats":result,"raw_information_nats":raw,
                "per_hypothesis_contributions_nats":contributions,"clipping_delta_nats":result-raw,
                "parameter_information_nats":parameter_result,
                "raw_parameter_information_nats":parameter_raw,
                "per_hypothesis_parameter_information_nats":parameter_information_by_h,
                "per_hypothesis_parameter_contributions_nats":parameter_contributions,
                "parameter_clipping_delta_nats":parameter_result-parameter_raw,
                "combined_information_nats":combined,"raw_combined_information_nats":combined_raw,
                "per_hypothesis_combined_contributions_nats":contributions+parameter_information_weight*parameter_contributions,
                "combined_clipping_delta_nats":combined-combined_raw,
                "parameter_information_weight":parameter_information_weight,
                "parameter_information_evaluated":bool(learn_parameters),
                "per_hypothesis_parameter_entropy_nats":parameter_entropies.tolist(),
                "parameter_entropy_nats":parameter_upper,
                "joint_entropy_nats":float(upper+parameter_upper),
                "combined_information_upper_bound_nats":float(combined_upper),
                "parameter_information_target":"Structural theta only; positive calibration slope and discrepancy variance analytically integrated",
                "parameter_contribution_note":"Raw q-weighted Monte Carlo terms; sum plus parameter_clipping_delta_nats equals parameter_information_nats",
                "design_weights":weights.tolist(),"scientific_weights":self.weights.tolist(),
                "design_entropy_nats":float(upper),"scientific_entropy_nats":categorical_entropy(self.weights),
                "sample_counts":(counts if used else np.zeros_like(counts)).tolist(),
                "n_samples_requested":samples,"n_samples_used":used,
                "objective":"Hypothesis identity information plus lambda times q-weighted within-hypothesis structural-parameter information; scientific p unchanged",
                "conditioning":"Conditional on electrical functionals at parameter nodes; average over DKL forecasts outside",
                "parameter_grid_id":self.grid_id,"parameter_nodes_used":self.n_nodes,
                "parameter_nodes_full":self.full_node_count,"parameter_design_compression":self.is_design_view,
                "parameter_integration":"Fixed-seed permuted systematic equal-weight posterior representatives" if self.is_design_view else "Complete prior-grid posterior mixture",
                "parameter_design_method":self.design_method if self.is_design_view else "full_prior_grid",
                "parameter_design_permutation_salt":self.design_permutation_salt if self.is_design_view else None,
                "parameter_design_indices":self.design_indices.tolist() if self.is_design_view else None}

    def predictive_check(self,F,y,*,n_samples=512,rng=None,level=.90):
        F=self._features(F);y=np.asarray(y,float).reshape(-1)
        if len(y)!=len(F):
            raise ValueError("Held-out features/outcomes must align")
        mean,std=self.predict(F);draws=self.predictive_samples(F,n_samples=n_samples,rng=rng)
        lower,upper=np.quantile(draws,[(1-level)/2,(1+level)/2],axis=2)
        scores=self.log_predictive(F,y)
        return {name:{"n":len(y),"mean_log_predictive_density":float(np.mean(scores[:,h])) if len(y) else None,
                      "rmse_transformed_damage":float(np.sqrt(np.mean((y-mean[:,h])**2))) if len(y) else None,
                      "predictive_interval_level":level,
                      "predictive_interval_coverage":float(np.mean((y>=lower[:,h])&(y<=upper[:,h]))) if len(y) else None,
                      "mean_predictive_probability_below_zero":float(np.mean(draws[:,h,:]<0)) if len(y) else None,
                      "interpretation":"Theta-marginal held-out checks; no held-out outcome updates the posterior"}
                for h,name in enumerate(self.names)}

    def _slope_quantile(self,h,q):
        model=self.models[h];w=self.parameter_weights[h]
        def cdf(value):
            survival=np.exp(_logcdf(model["nu"],(model["m"]-value)/model["slope_scale"])-model["log_sign"])
            return float(np.clip(1-w@survival,0.,1.))
        upper=float(np.max(model["m"]+model["slope_scale"]*(-stdtrit(model["nu"],.001*np.exp(model["log_sign"])))))
        upper=max(upper,1.)
        while cdf(upper)<q:
            upper*=2
        return float(brentq(lambda value:cdf(value)-q,0.,upper,xtol=1e-10))

    def _variance_interval(self,h,n_samples=8192):
        """Reproducible MC quantiles of the exact theta-mixture variance law.

        Draw positive beta from its truncated Student marginal, then variance
        from its inverse-gamma conditional on beta. A plain IG(a,b) quantile
        would incorrectly ignore the positive-slope conditioning.
        """
        rng=np.random.default_rng(872340+h)
        model=self.models[h]
        ind=rng.choice(self.n_nodes,size=int(n_samples),p=self.parameter_weights[h])
        survival=np.maximum(rng.random(n_samples),np.finfo(float).eps)*np.exp(model["log_sign"][ind])
        z=-stdtrit(model["nu"],np.maximum(survival,np.finfo(float).tiny))
        delta=model["slope_scale"][ind]*z
        scale=model["b"][ind]+delta*delta/(2*model["V"][ind])
        draws=scale/rng.gamma(model["a"]+.5,size=n_samples)
        return np.quantile(draws,[.025,.975]).tolist()

    def snapshot(self,design_epsilon=None):
        if self.is_design_view:
            raise RuntimeError("Save scientific snapshots from the full bank, not a compressed design view")
        summaries=[];any_warning=False
        boundary=float(self.grid["config"]["boundary_fraction"])
        for h,name in enumerate(self.names):
            model=self.models[h];w=self.parameter_weights[h];p=self.grid["parameters"][name]
            ess=float(1/np.sum(w*w));warning=ess/max(1,self.n_nodes)<float(self.grid["config"]["minimum_ess_fraction"])
            any_warning|=warning;parameters=[]
            for j,spec in enumerate(p["prior_specs"]):
                vals=p["values"][:,j];lo,median,hi=_weighted_quantile(vals,w,[.025,.5,.975])
                unit=p["unit_coordinates"][:,j]
                parameters.append({"name":spec["name"],"mean":float(w@vals),"median":float(median),
                                   "credible_interval_95":[float(lo),float(hi)],"prior_bounds":spec["bounds"],
                                   "unit":spec["unit"],"prior_distribution":spec["distribution"],
                                   "boundary_mass":float(w[(unit<boundary)|(unit>1-boundary)].sum())})
            centered=p["values"]-w@p["values"]
            covariance=(centered*w[:,None]).T@centered
            summaries.append({"hypothesis":name,"mean_intercept":0.,
                              "mean_positive_slope":float(w@model["mean_beta"]),
                              "positive_slope_95pct_interval":[self._slope_quantile(h,.025),self._slope_quantile(h,.975)],
                              "mean_discrepancy_variance":float(w@model["mean_sigma2"]),
                              "discrepancy_variance_95pct_interval":self._variance_interval(h),
                              "discrepancy_variance_interval_method":"8192 deterministic-seed conditional posterior mixture draws; Monte Carlo quantiles",
                              "calibration_summary":"Mixture over structural parameters; not a single NIG distribution",
                              "functional_parameters":parameters,"parameter_covariance":covariance.tolist(),
                              "parameter_ess":ess,"parameter_ess_fraction":ess/self.n_nodes,
                              "parameter_max_weight":float(w.max()),"grid_resolution_warning":bool(warning)})
        if design_epsilon is None:
            design_epsilon=self.config.get("search",{}).get("design_epsilon",.2)
        design=self.design_weights(design_epsilon);entropy=categorical_entropy(self.weights)
        resolved=self.n_observations>=2 and float(np.ptp(self.y))>1e-8
        return {"names":list(self.names),"n_observations":self.n_observations,"weights":self.weights.tolist(),
                "scientific_weights":self.weights.tolist(),"design_weights":design.tolist(),
                "design_epsilon":float(design_epsilon),"design_weight_formula":"(1-epsilon)*scientific_weights + epsilon/K",
                "design_weights_role":"Acquisition attention only; never scientific evidence or parameter weighting",
                "log_evidence":self.log_evidence.tolist(),"model_prior":self.prior.tolist(),
                "feature_scales":self.feature_scales.tolist(),"entropy_nats":entropy,"scientific_entropy_nats":entropy,
                "design_entropy_nats":categorical_entropy(design),"positive_slope":True,"zero_intercept":True,
                "feature_transform":"log1p","response":"gross_observation_mAh",
                "calibration":"Structural parameter posterior plus positive log-space slope and discrepancy variance",
                "likelihood":self.inference["likelihood"],
                "inference":"Sobol prior quadrature of exact positive-slope NIG conditional evidence and predictive densities",
                "parameter_grid_id":self.grid_id,"parameter_nodes_per_hypothesis":self.n_nodes,
                "parameter_design_method":PARAMETER_DESIGN_METHOD,
                "parameter_design_permutation_salt":PARAMETER_DESIGN_PERMUTATION_SALT,
                "parameter_inference_method":"Finite prior quadrature approximation; no continuous-parameter exactness claimed",
                "parameter_grid_resolution_warning":bool(any_warning),"models":summaries,
                "outcome_variation_resolved":resolved,
                "scientific_conclusion":"Relative support within parameterized functional families; inspect held-out adequacy and parameter-grid diagnostics" if resolved else "Unresolved: insufficient observed outcome variation"}


def joint_information_checks(config):
    """Small synthetic V7 acquisition checks; no simulator or network calls.

    Every family has the same calibrated predictive mixture. A collapsed
    design distribution therefore has no hypothesis identity to resolve, but
    a candidate can still distinguish structural nodes within its one family.
    Identical node predictions and a singleton design view provide zero-gain
    controls despite their nonzero calibration/noise uncertainty.
    """
    cfg=copy.deepcopy(config)
    cfg.setdefault("functional_parameters",{})["nodes_per_hypothesis"]=8
    bank=ParametricHypothesisBank(cfg)
    scales=bank.feature_scales[None,:,None]
    x=np.linspace(.05,1.1,32)
    training=np.broadcast_to(np.expm1(x[:,None,None])*scales,(len(x),4,8)).copy()
    bank.fit(training,1.2*x)
    candidate=np.broadcast_to(np.expm1(np.linspace(.1,1.2,8)[None,None,:])*scales,(1,4,8)).copy()
    original_family=bank.weights.copy();original_nodes=bank.parameter_weights.copy()
    collapsed=np.array([0.,0.,0.,1.])
    separate=bank.information_gain(candidate,rng=np.random.default_rng(72461),n_samples=256,
        design_weights=collapsed,parameter_information_weight=.25,return_details=True)
    identical=np.broadcast_to(np.expm1(.6)*scales,(1,4,8)).copy()
    zero=bank.information_gain(identical,rng=np.random.default_rng(72462),n_samples=128,
        design_weights=collapsed,parameter_information_weight=.25,return_details=True)
    singleton=bank.design_view(1)
    single_features=np.stack([candidate[:,h,singleton.design_indices[h]] for h in range(4)],axis=1)
    one=singleton.information_gain(single_features,rng=np.random.default_rng(72463),n_samples=64,
        design_weights=collapsed,parameter_information_weight=.25,return_details=True)
    checks={
        "collapsed_hypothesis_retains_parameter_information":bool(
            separate["information_nats"][0]==0 and separate["parameter_information_nats"][0]>.01),
        "identical_nodes_have_zero_parameter_information":bool(zero["parameter_information_nats"][0]==0),
        "singleton_theta_has_zero_parameter_information":bool(one["parameter_information_nats"][0]==0),
        "scientific_family_and_parameter_weights_unchanged":bool(
            np.array_equal(bank.weights,original_family) and np.array_equal(bank.parameter_weights,original_nodes)),
    }
    return {"synthetic_only":True,"physical_solver_calls":0,"checks":checks,
            "hypothesis_information_nats":float(separate["information_nats"][0]),
            "parameter_information_nats":float(separate["parameter_information_nats"][0]),
            "combined_information_nats":float(separate["combined_information_nats"][0]),
            "identical_node_parameter_information_nats":float(zero["parameter_information_nats"][0]),
            "singleton_parameter_information_nats":float(one["parameter_information_nats"][0]),
            "passed":bool(all(checks.values()))}


def parameter_learning_checks(config):
    """Fast, deterministic planted-law checks using electrical traces only.

    These establish that thresholds and relaxation parameters actually update
    and recover a declared neighborhood. They are not physical battery data.
    """
    cfg=copy.deepcopy(config)
    cfg.setdefault("functional_parameters",{})["nodes_per_hypothesis"]=128
    bank=ParametricHypothesisBank(cfg);grid=bank.grid
    features=[]
    for voltage in (3.55,3.75,3.95,4.15):
        for width in (30.,90.,240.,540.):
            t=np.array([0.,width,width,600.])
            trace={"t_s":t,"V_V":np.array([voltage,voltage,3.5,3.5]),
                   "I_A":np.array([-12.,-12.,-2.,-2.])}
            features.append(functional_parameter_features(trace,cfg,600.))
    # Add varied charge exposures to distinguish a gate from simple amplitude.
    for current in (2.,4.,6.,8.,10.,12.,14.):
        trace={"t_s":np.array([0.,600.]),"V_V":np.array([3.9,3.9]),"I_A":np.array([-current,-current])}
        features.append(functional_parameter_features(trace,cfg,600.))
    F=np.asarray(features)
    result={"synthetic_only":True,"physical_solver_calls":0,"nodes":128,"checks":{}}
    for h,name,target in [(2,"charge_gated",np.array([.65])),(3,"memory",np.array([3.75,90.]))]:
        values=grid["parameters"][name]["values"]
        distance=((values[:,0]-target[0])/.4)**2
        if h==3:
            distance+=np.log(values[:,1]/target[1])**2
        truth=int(np.argmin(distance))
        y=1.2*np.log1p(F[:,h,truth]/bank.feature_scales[h])
        fitted=ParametricHypothesisBank(cfg).fit(F,y)
        w=fitted.parameter_weights[h]
        change=float(np.sum(np.abs(w-1/len(w))))
        # A broad, stated neighborhood; this is a wiring/recovery check, not a precision benchmark.
        neighborhood=np.abs(values[:,0]-values[truth,0])<(.3 if h==2 else .15)
        if h==3:
            neighborhood &= np.abs(np.log(values[:,1]/values[truth,1]))<np.log(4.)
        prior_mass=float(np.mean(neighborhood));posterior_mass=float(w[neighborhood].sum())
        mean=np.sum(values*w[:,None],axis=0)
        passed=change>.1 and posterior_mass>prior_mass
        result["checks"][name]={"passed":bool(passed),"truth":values[truth].tolist(),"posterior_mean":mean.tolist(),
                                 "posterior_L1_change":change,"prior_neighborhood_mass":prior_mass,
                                 "posterior_neighborhood_mass":posterior_mass,
                                 "criterion":"Posterior L1 change >0.1 and greater mass in declared truth neighborhood than prior"}
        if not passed:
            raise AssertionError(f"Parameter-learning synthetic check failed for {name}: {result['checks'][name]}")
    result["passed"]=True
    return result
