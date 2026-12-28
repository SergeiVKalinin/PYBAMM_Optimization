"""Information-guided evolution with a shared, jointly trained deep-kernel GP.

The GP models causal electrical response functionals at a planned readout,
not damage utility or stale information rewards. Four frozen-reference channels
remain available for diagnostics. V7 uses channels evaluated at representative
nodes from each functional-parameter posterior. Its matrix-normal covariance
preserves within-candidate feature correlations. Repeated parameter nodes share
one output channel and therefore one forecast draw. Voltage response remains
unknown under current control; only current-only charge-gate doses are exact.

Validity uses a regularized Bayesian logistic head on command summaries and
the shared learned representation, with a Laplace predictive approximation. It
uses actual completed/failed records; it is not a claim of calibrated physical
safety. Continuous grammar bounds are enforced independently. Conditional GP uncertainty does not integrate neural
network/hyperparameter uncertainty. Check forecast calibration in held-out data.
"""
from __future__ import annotations

import copy
import json
import math
import time
from functools import lru_cache
import numpy as np

from ah_grammar import (
    GRAMMARS, sample_protocol, mutate_protocol,
    crossover_protocol, normalize_program, admissible_program,
    physical_program_key, command_segment_features,
    segment_value, segment_bounds,
    waveform_signature, _program_from_signature,
)
from ah_actions import action_key, encode_action, observation_time, observation_key, with_readout
from ah_hypotheses import HYPOTHESIS_NAMES
from ah_features import known_current_gate


SEARCH_DEFAULTS = dict(
    population_size=32, ga_generations=2, batch_size=1,
    dkl_min_train=4, dkl_steps=40, dkl_lr=.025, dkl_hidden=32,
    dkl_latent=4, response_draws=4, info_samples=32,
    immigrant_fraction=.15, crossover_probability=.35,
    mutation_probability=.9, tournament_size=3, focus="global",
    validity_prior_std=1.5, validity_intercept_std=2.5, validity_quadrature_points=24,
    information_tie_tolerance=1e-7, response_moment_samples=128,
    design_epsilon=.2, parameter_information_weight=0., archive_seed_fraction=.25,
    finalist_count=3, finalist_info_samples=96, finalist_response_draws=None,
)


def search_config(config):
    out = {**SEARCH_DEFAULTS, **config.get("search", {})}
    if out.get("focus") not in (None, "global"):
        raise ValueError("The study uses global design weights; hypothesis/pair focus is disabled.")
    if not np.isfinite(float(out["design_epsilon"])) or not 0 <= float(out["design_epsilon"]) <= 1:
        raise ValueError("design_epsilon must lie in [0,1].")
    if not 0 <= float(out["archive_seed_fraction"]) <= 1:
        raise ValueError("archive_seed_fraction must lie in [0,1].")
    if not np.isfinite(float(out["parameter_information_weight"])) or float(out["parameter_information_weight"]) < 0:
        raise ValueError("parameter_information_weight must be finite and nonnegative.")
    return out


def _record_key(record):
    return record.get("observation_key") or record.get("physical_program_key") or physical_program_key(record["protocol"])


def _unique_records(records):
    """An exact deterministic rerun/cache hit is never an independent label."""
    seen_waveforms, seen_prefixes = set(), set()
    out = []
    for r in records:
        if "protocol" not in r:
            continue
        waveform = r.get("physical_program_key") or physical_program_key(r["protocol"])
        readout = r.get("observation_time_s", r["protocol"].get("observation_time_s"))
        prefix = r.get("observation_key") or physical_program_key(r["protocol"], until_s=readout)
        # A different campaign may reuse this deterministic outcome once. The
        # caller supplies that campaign's records; canonical deduplication,
        # rather than the transport/cache flag, determines independent labels.
        if waveform in seen_waveforms or prefix in seen_prefixes:
            continue
        seen_waveforms.add(waveform)
        seen_prefixes.add(prefix)
        out.append(r)
    return out


def _project_features(values, config):
    """Nonnegative cumulative scores; no obsolete current-moment inequalities.

Correlated forecast draws are an approximation, not proof of trajectory
realizability. Physical execution supplies the actual four functionals.
"""
    return np.maximum(np.asarray(values, float), 0.)


def _command_summary(program, config):
    """Cheap fixed-scale control summaries for completed-vs-failed forecasting.

    Only prescribed current is integrated; voltage does not pretend to be a
    known current. Contiguous current-block summaries are invariant to splitting
    a segment into equal-command current subsegments. These are validity inputs,
    not extra scientific damage hypotheses or acquisition rewards.
    """
    settings=json.dumps({"experiment":config.get("experiment",{}),"grammar":config.get("grammar",{})},
                        sort_keys=True,separators=(",",":"),allow_nan=False)
    return np.asarray(_command_summary_cached(waveform_signature(program),settings),float)


@lru_cache(maxsize=4096)
def _command_summary_cached(signature, settings):
    program=_program_from_signature(signature)
    config=json.loads(settings)
    e, g = config.get("experiment", {}), config.get("grammar", {})
    horizon = float(e.get("probe_duration_s", 600.))
    tref = float(e.get("time_ref_s", 600.)); iref = float(e.get("current_ref_A", 5.))
    ratio = horizon/tref
    imax = max(abs(float(g.get("current_bounds_A", [-15., 0.])[0]))/iref, 1e-9)
    kappa = float(e.get("threshold", 1.))
    vlo, vhi = map(float, g.get("voltage_bounds_V", [3.4,4.2]))
    vc, vh = (vlo+vhi)/2, max((vhi-vlo)/2, 1e-9)
    features = np.zeros(4); start=0.; block=block_time=max_block=max_block_time=0.
    vfrac=vsum=vtime=0.; vminimum=np.inf; vmaximum=-np.inf
    vfirst=0.
    for j, segment in enumerate(program["segments"]):
        duration=float(segment["duration_s"])
        fraction=duration/horizon
        if segment["mode"]=="I":
            f=command_segment_features(segment,program["grammar"],config,start)
            features[0]=max(features[0],f[0]);features[1:]+=f[1:]
            if f[0] > 1e-12:
                block+=f[1];block_time+=fraction
                max_block=max(max_block,block);max_block_time=max(max_block_time,block_time)
            else:
                block=block_time=0.
        else:
            block=block_time=0.
            # Quadrature is used for bounded command summaries, never to certify
            # admissibility. The grammar validator supplies continuous bounds.
            x,w=np.polynomial.legendre.leggauss(12)
            tau=(x+1)/2;w=w/2
            v=(segment_value(segment,program["grammar"],tau)-vc)/vh
            vfrac+=fraction;vsum+=fraction*float(w@v)
            vtime+=fraction*float(w@(v*(start+duration*tau)/horizon))
            lo,hi=segment_bounds(segment,program["grammar"])
            vminimum=min(vminimum,(lo-vc)/vh);vmaximum=max(vmaximum,(hi-vc)/vh)
            if j==0:
                vfirst=(float(segment_value(segment,program["grammar"],0.))-vc)/vh
        start+=duration
    scales=np.array([imax,imax*ratio,max(imax-kappa,.25)*ratio,imax*ratio*ratio/2])
    normalized=features/np.maximum(scales,1e-9)
    return tuple([*normalized, max_block/max(imax*ratio,1e-9),max_block_time,
                     vfrac,vsum,vtime,
                     0. if not np.isfinite(vminimum) else vminimum,
                     0. if not np.isfinite(vmaximum) else vmaximum,vfirst])


class ResponseDKL:
    """Conditional multioutput GP response forecast and validity proxy."""

    def __init__(self, model, train_x, train_y, center, scale, status_x,
                 statuses, config, diagnostics, status_programs,
                 parameter_design=None, parameter_channels=None,
                 parameter_output_map=None):
        import torch
        self.model = model
        self.config = copy.deepcopy(config)
        self.center = np.asarray(center, float)
        self.scale = np.asarray(scale, float)
        self.diagnostics = diagnostics
        self._train_x = train_x
        self._status_x = status_x
        self._statuses = np.asarray(statuses, float)
        self.parameter_design_indices = (None if parameter_design is None else
                                         np.asarray(parameter_design, dtype=int).copy())
        self.parameter_channels = list(parameter_channels or [])
        self._parameter_output_map = (None if parameter_output_map is None else
                                      np.asarray(parameter_output_map, dtype=int).copy())
        self.parameter_grid_id = None
        self._parameter_charge_gates = None
        self._parameter_current_ref_A = None
        if self.parameter_design_indices is not None:
            from ah_parameters import parameter_grid
            grid = parameter_grid(self.config)
            self.parameter_grid_id = grid["grid_id"]
            gates = grid["parameters"]["charge_gated"]["arrays_by_name"]["charge_gate_Ah"]
            self._parameter_charge_gates = np.asarray(gates, float)[self.parameter_design_indices[2]]
            self._parameter_current_ref_A = float(grid.get("config", {}).get("fixed_normalizations", {}).get(
                "current_ref_A", self.config.get("experiment", {}).get("current_ref_A", 5.)))
        self.model.eval()
        with torch.no_grad():
            self._train_z = model.encoder(train_x).numpy()
            self._status_z = model.encoder(status_x).numpy()
            z = torch.as_tensor(self._train_z, dtype=torch.float64)
            self._L = model.factor(z).numpy()
            self._alpha = torch.cholesky_solve(train_y, torch.as_tensor(self._L)).numpy()
            self._B = model.output_covariance().numpy()
            self._length = float(torch.exp(model.log_length.clamp(-5, 4)))
            self._signal = float(model.signal_variance())
            self._noise = float(torch.exp(2 * model.log_noise.clamp(-7, 1)))
        self.output_dimension = int(len(self.center))
        self._B_chol = np.linalg.cholesky(self._B + np.eye(self.output_dimension)*1e-10)
        self._last_projection_fraction = 0.
        self._summary_cache={}
        self._exact_reference_cache = {}
        self._exact_parameter_cache = {}
        self._distribution_cache = None
        self._fit_validity(status_programs)

    def _summaries(self, programs):
        result=[]
        for p in programs:
            key=physical_program_key(p)
            if key not in self._summary_cache:
                self._summary_cache[key]=_command_summary(p,self.config)
            result.append(self._summary_cache[key])
        return np.asarray(result,float).reshape(len(programs),12)

    def _fit_validity(self, programs):
        """Regularized logistic MAP and Laplace posterior from actual statuses."""
        from scipy.optimize import minimize
        from scipy.special import expit
        s=search_config(self.config)
        raw=np.column_stack([self._summaries(programs),self._validity_latent(programs)])
        self._valid_center=raw.mean(0)
        self._valid_scale=np.maximum(raw.std(0),.25)
        x=np.column_stack([np.ones(len(raw)),(raw-self._valid_center)/self._valid_scale])
        self._valid_prior_precision=np.repeat(1./float(s["validity_prior_std"])**2,x.shape[1])
        self._valid_prior_precision[0]=1./float(s["validity_intercept_std"])**2
        if np.any(~np.isfinite(self._valid_prior_precision)) or np.any(self._valid_prior_precision<=0):
            raise ValueError("Validity prior standard deviations must be positive")
        y=self._statuses
        def objective(beta):
            eta=x@beta
            value=float(np.sum(np.logaddexp(0.,eta)-y*eta)+.5*np.sum(self._valid_prior_precision*beta**2))
            grad=x.T@(expit(eta)-y)+self._valid_prior_precision*beta
            return value,grad
        result=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                        options={"maxiter":500,"ftol":1e-12,"gtol":1e-8})
        if not result.success and np.linalg.norm(result.jac)>1e-4:
            raise RuntimeError("Validity logistic fitting failed: "+str(result.message))
        self._valid_beta=result.x
        p=expit(x@self._valid_beta)
        hessian=x.T@((p*(1-p))[:,None]*x)+np.diag(self._valid_prior_precision)
        self._valid_cov=np.linalg.inv(hessian)
        nodes,weights=np.polynomial.hermite.hermgauss(int(s["validity_quadrature_points"]))
        self._valid_nodes=nodes;self._valid_weights=weights/np.sqrt(np.pi)
        self.diagnostics.update(
            validity_method="Bayesian_logistic_command_summaries_plus_DKL_latent_Laplace",
            validity_feature_names=["CC_peak","CC_dose","CC_threshold","CC_time_moment",
                "max_contiguous_CC_dose","max_contiguous_CC_duration","V_fraction","V_integral",
                "V_time_moment","V_min","V_max","V_first",*[f"latent_{j}" for j in range(self._status_z.shape[1])]],
            validity_map_objective=float(result.fun),validity_map_converged=bool(result.success),
            validity_predictive_approximation="Gaussian Laplace coefficient posterior, Gauss-Hermite sigmoid integral",
            validity_calibrated=False,
        )
        pred=self.valid_probability(programs)
        self.diagnostics["validity_training_brier"]=float(np.mean((pred-y)**2))
        self.diagnostics["validity_training_mean_success"]=float(pred[y==1].mean()) if np.any(y==1) else None
        self.diagnostics["validity_training_mean_failure"]=float(pred[y==0].mean()) if np.any(y==0) else None

    def _encoded(self, programs):
        if not programs:
            return np.empty((0, self._train_x.shape[1]))
        return np.stack([encode_action(p, self.config) for p in programs]).astype(float)

    def _validity_latent(self, programs):
        # Eligibility is complete scheduled-probe validity. Canonicalizing the
        # readout prevents different predicted completion for the same waveform
        # merely because a different earlier label was requested.
        full = [with_readout(p, self.config, value=self.config["experiment"]["probe_duration_s"])
                for p in programs]
        return self.latent(full)

    def latent(self, programs):
        import torch
        x = self._encoded(programs)
        if len(x) == 0:
            return np.empty((0, self._train_z.shape[1]))
        with torch.no_grad():
            return self.model.encoder(torch.as_tensor(x, dtype=torch.float64)).numpy()

    def _kernel(self, a, b):
        d2 = np.maximum((a*a).sum(1)[:, None] + (b*b).sum(1)[None, :] - 2*a@b.T, 0.)
        return self._signal * np.exp(-.5*d2/self._length**2)

    def _distribution(self, programs):
        from scipy.linalg import solve_triangular
        cache_key = tuple(action_key(p, self.config) for p in programs)
        if self._distribution_cache is not None and self._distribution_cache[0] == cache_key:
            return self._distribution_cache[1]
        z = self.latent(programs)
        k = self._kernel(self._train_z, z)
        mu = k.T @ self._alpha
        vv = solve_triangular(self._L, k, lower=True, check_finite=False)
        # Include the fitted response nugget, so this is a response forecast,
        # not merely the latent-function standard deviation.
        variance = np.maximum(self._signal - (vv*vv).sum(0), 0.) + self._noise
        result = (mu, variance, z)
        self._distribution_cache = (cache_key, result)
        return result

    def _exact(self, programs):
        # The old current-only descriptors are not the v2 scientific scores.
        # Joint V/I and memory scores must never be replaced by those values.
        result = []
        for p in programs:
            key = action_key(p, self.config)
            if key not in self._exact_reference_cache:
                self._exact_reference_cache[key] = known_current_gate(p, self.config)
            result.append(self._exact_reference_cache[key])
        return result

    def _exact_parameter_gates(self, programs):
        """Exact command-only gate integrals at every representative threshold.

        This override is conditional on successful command tracking, exactly as
        the reference override. It never supplies voltage-dependent functionals.
        """
        if self.parameter_design_indices is None:
            raise ValueError("This response model has no functional-parameter channels.")
        result = []
        for p, reference in zip(programs, self._exact(programs)):
            if reference is None:
                result.append(None)
                continue
            key = action_key(p, self.config)
            if key not in self._exact_parameter_cache:
                unique_gates, inverse = np.unique(self._parameter_charge_gates, return_inverse=True)
                values = []
                for gate in unique_gates:
                    cfg = copy.deepcopy(self.config)
                    cfg.setdefault("experiment", {})["charge_gate_Ah"] = float(gate)
                    cfg["experiment"]["current_ref_A"] = self._parameter_current_ref_A
                    value = known_current_gate(p, cfg)
                    if value is None or not np.isfinite(value):
                        raise RuntimeError("An exact all-current parameter gate unexpectedly failed.")
                    values.append(value)
                self._exact_parameter_cache[key] = np.asarray(values, float)[inverse]
            result.append(self._exact_parameter_cache[key])
        return result

    def predict(self, programs):
        """Return Monte Carlo moments of the constrained forecast (N,4).

        A fixed local random stream makes display/validation summaries
        reproducible. These four channels are the fixed reference definitions;
        parameter-marginal acquisition uses sample_parameter_features instead.
        """
        if not programs:
            return np.empty((0, 4)), np.empty((0, 4))
        draws = self.sample_features(programs, int(search_config(self.config)["response_moment_samples"]),
                                     np.random.default_rng(271828))
        mean, std = draws.mean(1), draws.std(1)
        for i, exact in enumerate(self._exact(programs)):
            if exact is not None:
                mean[i, 2] = float(exact)
                std[i, 2] = 0.
        return mean, std

    def _sample_all_features(self, programs, n_draws, rng):
        """Draw the joint reference/unique-parameter response channel vector.

        Common Monte Carlo normals reduce candidate-ranking noise. They do not
        represent the full GP covariance *between* different programs; default
        acquisition is one experiment at a time. Return shape (N,R,D).
        """
        if int(n_draws) < 1:
            raise ValueError("At least one response draw is required.")
        if not programs:
            return np.empty((0, int(n_draws), self.output_dimension))
        mu, variance, _ = self._distribution(programs)
        common = rng.standard_normal((int(n_draws), self.output_dimension)) @ self._B_chol.T
        normal = mu[:, None, :] + np.sqrt(variance)[:, None, None]*common[None, :, :]
        transformed = self.center[None, None, :] + self.scale[None, None, :]*normal
        raw = np.expm1(np.clip(transformed, -30, 30))
        out = _project_features(raw.copy(), self.config)
        self._last_projection_fraction = float(np.mean(np.any(np.abs(out-raw)>1e-10, axis=-1)))
        for i, exact in enumerate(self._exact(programs)):
            if exact is not None:
                out[i, :, 2] = float(exact)
        if self.parameter_design_indices is not None:
            for i, exact in enumerate(self._exact_parameter_gates(programs)):
                if exact is not None:
                    for k, value in enumerate(exact):
                        out[i, :, self._parameter_output_map[2, k]] = float(value)
        return out

    def sample_features(self, programs, n_draws, rng):
        """Return the original four reference-feature draws, shape (N,R,4)."""
        return self._sample_all_features(programs, n_draws, rng)[..., :4]

    def sample_parameter_features(self, programs, n_draws, rng):
        """Return parameter-node features (N,R,4,M) for the frozen design view.

        The same repeated node is indexed from the same joint random channel.
        Thus posterior representative compression does not invent independent draws
        for identical functionals.
        """
        if self.parameter_design_indices is None:
            raise ValueError("Parameter-marginal acquisition needs a parameter-aware DKL fit.")
        draws = self._sample_all_features(programs, n_draws, rng)
        return draws[..., self._parameter_output_map]

    def predict_parameter_features(self, programs):
        """Posterior-node forecast moments (N,4,M), primarily for diagnostics."""
        draws = self.sample_parameter_features(
            programs, int(search_config(self.config)["response_moment_samples"]),
            np.random.default_rng(271828))
        return draws.mean(1), draws.std(1)

    def valid_probability(self, programs):
        """Approximate posterior predictive validity from observed statuses.

        Command summaries preserve information relevant to completion that a
        response-only embedding may discard. Parameter uncertainty is integrated
        by one-dimensional Gaussian quadrature in each candidate's logit.
        """
        from scipy.special import expit
        if not programs:
            return np.empty(0)
        raw=np.column_stack([self._summaries(programs),self._validity_latent(programs)])
        x=np.column_stack([np.ones(len(raw)),(raw-self._valid_center)/self._valid_scale])
        mean=x@self._valid_beta
        variance=np.maximum(np.einsum("ni,ij,nj->n",x,self._valid_cov,x),0.)
        logits=mean[:,None]+np.sqrt(2*variance)[:,None]*self._valid_nodes[None,:]
        return expit(logits)@self._valid_weights

    def novelty(self, programs):
        """Nearest observed-program distance in the learned latent space."""
        if not programs:
            return np.empty(0)
        z = self.latent(programs)
        d2 = ((z[:, None, :]-self._status_z[None, :, :])/self._length)**2
        return np.sqrt(np.maximum(d2.sum(-1).min(1), 0.))


def fit_response_dkl(records, config, seed, parameter_design=None):
    """Fit a neural embedding and correlated exact GP jointly by likelihood.

    Only complete response trajectories train the conditional response GP. All
    unique executed statuses train the validity proxy. Missing outcomes are not
    fabricated. An insufficient sample causes an explicit error, not a silent
    switch to random search.
    """
    import torch
    from torch import nn
    s = search_config(config)
    if (parameter_design is None and
            config.get("functional_parameters", {}).get("enabled", False)):
        raise ValueError("V7 DKL requires the current bank.design_view(...).design_indices; "
                         "fixed-reference features cannot substitute for learned functionals.")
    records = _unique_records(records)
    complete = [r for r in records
                if bool(r.get("completed", False)) and bool(r.get("eligible_damage", False))
                and np.asarray(r.get("features", [])).shape == (4,)
                and np.all(np.isfinite(r["features"]))]
    if len(complete) < int(s["dkl_min_train"]):
        raise ValueError(f"DKL requires at least {int(s['dkl_min_train'])} valid completed responses; "
                         f"received {len(complete)}. Extend/revise the initial bank explicitly.")
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    xx = torch.as_tensor(np.stack([encode_action(r["protocol"], config) for r in complete]), dtype=torch.float64)
    sx = torch.as_tensor(np.stack([encode_action(r["protocol"], config) for r in records]), dtype=torch.float64)
    statuses = np.array([bool(r.get("completed", False)) and bool(r.get("eligible_damage", False)) for r in records], float)
    response = np.array([r["features"] for r in complete], float)
    parameter_channels, parameter_output_map = [], None
    parameter_grid_id = None
    if parameter_design is not None:
        from ah_parameters import parameter_grid
        grid = parameter_grid(config)
        parameter_grid_id = grid["grid_id"]
        raw_indices = np.asarray(parameter_design)
        if (raw_indices.ndim != 2 or raw_indices.shape[0] != 4 or raw_indices.shape[1] < 1
                or np.any(~np.isfinite(raw_indices)) or np.any(raw_indices != np.floor(raw_indices))):
            raise ValueError("parameter_design must contain integer node indices with shape (4,M).")
        parameter_design = raw_indices.astype(int)
        if np.any(parameter_design < 0) or np.any(parameter_design >= grid["nodes_per_hypothesis"]):
            raise ValueError("A parameter-design node index is outside the declared prior grid.")
        parameter_output_map = np.empty(parameter_design.shape, dtype=int)
        channel_index = {}
        for h in range(4):
            for m, node in enumerate(parameter_design[h]):
                pair = (h, int(node))
                if pair not in channel_index:
                    channel_index[pair] = 4 + len(parameter_channels)
                    parameter_channels.append(pair)
                parameter_output_map[h, m] = channel_index[pair]
        tensors = []
        for record in complete:
            if record.get("parameter_grid_id", parameter_grid_id) != parameter_grid_id:
                raise ValueError("A V7 DKL training tensor belongs to a different parameter grid.")
            values = np.asarray(record.get("parameter_features", []), float)
            if (values.shape != (4, grid["nodes_per_hypothesis"])
                    or np.any(~np.isfinite(values)) or np.any(values < -1e-10)):
                raise ValueError("Every eligible V7 DKL training observation needs a finite "
                                 "nonnegative parameter-feature tensor (4,P).")
            tensors.append(values)
        tensor = np.stack(tensors)
        extra = np.stack([tensor[:, h, node] for h, node in parameter_channels], axis=1)
        response = np.column_stack([response, extra])
    output_dimension = int(response.shape[1])
    if np.any(response < -1e-10):
        raise ValueError("Response features must be nonnegative")
    logged = np.log1p(np.maximum(response, 0.))
    center = logged.mean(0)
    scale = np.maximum(logged.std(0), .05)
    yy = torch.as_tensor((logged-center)/scale, dtype=torch.float64)

    class DeepKernel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(xx.shape[1], int(s["dkl_hidden"])), nn.Tanh(),
                nn.Linear(int(s["dkl_hidden"]), int(s["dkl_latent"])), nn.Tanh(),
            ).double()
            self.log_length = nn.Parameter(torch.tensor(0., dtype=torch.float64))
            self.log_signal = nn.Parameter(torch.tensor(0., dtype=torch.float64))
            self.log_noise = nn.Parameter(torch.tensor(-2., dtype=torch.float64))
            self.raw_output_factor = nn.Parameter(torch.eye(output_dimension, dtype=torch.float64))

        def signal_variance(self):
            return torch.exp(2*self.log_signal.clamp(-5, 4))

        def kernel(self, a, b):
            length = torch.exp(self.log_length.clamp(-5, 4))
            return self.signal_variance()*torch.exp(-.5*torch.cdist(a/length, b/length).square())

        def output_covariance(self):
            lower = torch.tril(self.raw_output_factor, diagonal=-1)
            diagonal = torch.nn.functional.softplus(torch.diagonal(self.raw_output_factor))+.05
            lower = lower+torch.diag(diagonal)
            raw = lower@lower.T + torch.eye(output_dimension, dtype=torch.float64)*.02
            d = torch.sqrt(torch.diagonal(raw))
            return raw/(d[:, None]*d[None, :])

        def factor(self, z):
            kernel = self.kernel(z, z)
            noise = torch.exp(2*self.log_noise.clamp(-7, 1))
            eye = torch.eye(len(z), dtype=torch.float64)
            jitter = 1e-7
            for _ in range(7):
                chol, info = torch.linalg.cholesky_ex(kernel+(noise+jitter)*eye)
                if int(info.max()) == 0:
                    return chol
                jitter *= 10
            raise RuntimeError("DKL input covariance factorization failed")

        def loss(self):
            z = self.encoder(xx)
            lk = self.factor(z)
            lb = torch.linalg.cholesky(self.output_covariance())
            white_rows = torch.linalg.solve_triangular(lk, yy, upper=False)
            white_both = torch.linalg.solve_triangular(lb, white_rows.T, upper=False).T
            n, d = yy.shape
            return (.5*(white_both**2).sum()
                    + d*torch.log(torch.diagonal(lk)).sum()
                    + n*torch.log(torch.diagonal(lb)).sum()
                    + .5*n*d*math.log(2*math.pi))

    started = time.perf_counter()
    model = DeepKernel()
    initial_encoder = torch.cat([p.detach().reshape(-1) for p in model.encoder.parameters()]).clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(s["dkl_lr"]), weight_decay=1e-5)
    losses, best_state, best_loss = [], None, math.inf
    for _ in range(int(s["dkl_steps"])):
        optimizer.zero_grad()
        loss = model.loss()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite joint DKL response likelihood")
        value = float(loss.item())
        losses.append(value)
        if value < best_loss:
            best_loss, best_state = value, copy.deepcopy(model.state_dict())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20.)
        optimizer.step()
    with torch.no_grad():
        final_value = float(model.loss())
    if final_value < best_loss:
        best_loss, best_state = final_value, copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("dkl_steps must be positive")
    model.load_state_dict(best_state)
    final_encoder = torch.cat([p.detach().reshape(-1) for p in model.encoder.parameters()])
    diagnostics = dict(
        method="joint_neural_matrix_normal_exact_RBF_GP",
        response_targets=(["reference_"+h for h in HYPOTHESIS_NAMES]
                          + [f"{HYPOTHESIS_NAMES[h]}_parameter_node_{node}" for h, node in parameter_channels]
                          if parameter_design is not None else list(HYPOTHESIS_NAMES)),
        feature_transform="log1p, then training-set standardization",
        training_count=len(complete), status_training_count=len(records),
        completed_count=int(statuses.sum()), invalid_count=int((1-statuses).sum()),
        input_dimension=int(xx.shape[1]), latent_dimension=int(s["dkl_latent"]),
        output_dimension=output_dimension,
        nll=losses, best_nll=best_loss,
        encoder_parameter_change_l2=float(torch.linalg.vector_norm(final_encoder-initial_encoder)),
        fit_s=time.perf_counter()-started,
        response_center=center.tolist(), response_scale=scale.tolist(),
        validity_method="Bayesian_logistic_command_summaries_plus_DKL_latent_Laplace",
        validity_calibrated=False,
        uncertainty_scope="conditional GP response+nugget; fitted neural/kernel parameters",
        feature_projection="nonnegative scores only; not a trajectory realizability proof",
        readout_input="planned observation time divided by scheduled probe duration",
        exact_current_override="only charge_gated for admissible all-current nonpositive commands",
        seed=int(seed),
    )
    if parameter_design is not None:
        diagnostics.update(
            functional_parameter_learning=True,
            parameter_grid_id=parameter_grid_id,
            parameter_design_indices=parameter_design.tolist(),
            parameter_design_nodes_per_hypothesis=int(parameter_design.shape[1]),
            unique_parameter_output_channels=len(parameter_channels),
            parameter_output_map=parameter_output_map.tolist(),
            parameter_design_scope="Posterior representatives for acquisition; full prior grid for scientific evidence",
            reference_feature_scope="Original fixed-parameter functionals retained only for response diagnostics",
            exact_current_override="Reference charge gate and each representative charge threshold for admissible all-current charging commands",
        )
    predictor = ResponseDKL(model, xx, yy, center, scale, sx, statuses, config, diagnostics,
                            [r["protocol"] for r in records],
                            parameter_design=parameter_design,
                            parameter_channels=parameter_channels,
                            parameter_output_map=parameter_output_map)
    diagnostics["output_correlation"] = predictor._B.tolist()
    diagnostics["response_noise_normalized_std"] = float(np.sqrt(predictor._noise))
    # Report un-overridden model fit so exact current formulas cannot hide a bad GP.
    raw_mu, _, _ = predictor._distribution([r["protocol"] for r in complete])
    raw_mean = np.expm1(np.clip(center+raw_mu*scale, -30, 30))
    diagnostics["raw_response_training_rmse"] = np.sqrt(np.mean((raw_mean-response)**2, axis=0)).tolist()
    return predictor


def _design_scores(programs, response_model, bank, config, *,
                   information_seed, response_seed,
                   information_samples=None, response_draws=None):
    """Score the active epsilon-mixture objective once per candidate pool."""
    s = search_config(config)
    epsilon = float(s["design_epsilon"])
    parameter_weight = float(s["parameter_information_weight"])
    samples = int(s["info_samples"] if information_samples is None else information_samples)
    n_draws = int(s["response_draws"] if response_draws is None else response_draws)
    if n_draws < 1:
        raise ValueError("At least one response-feature draw is required.")
    mean, std = response_model.predict(programs)
    valid = np.asarray(response_model.valid_probability(programs), float)
    novelty = np.asarray(response_model.novelty(programs), float)
    if (valid.shape != (len(programs),) or not np.isfinite(valid).all()
            or np.any(valid < 0) or np.any(valid > 1)):
        raise ValueError("Eligibility forecasts must be probabilities in [0,1].")
    parameter_indices = getattr(bank, "design_indices", None)
    parameter_marginal = parameter_indices is not None
    if parameter_weight > 0 and not parameter_marginal:
        raise ValueError("Parameter-information acquisition requires a posterior parameter design view.")
    parameter_mean = parameter_std = None
    grid_id = None
    if parameter_marginal:
        parameter_indices = np.asarray(parameter_indices, int)
        response_indices = getattr(response_model, "parameter_design_indices", None)
        if (response_indices is None or
                not np.array_equal(parameter_indices, np.asarray(response_indices, int))):
            raise ValueError("Acquisition bank and DKL must use exactly the same parameter nodes.")
        grid_id = getattr(bank, "grid_id", None)
        if (grid_id is not None and
                grid_id != getattr(response_model, "parameter_grid_id", None)):
            raise ValueError("Acquisition bank and DKL use different functional-parameter grids.")
        draws = np.asarray(response_model.sample_parameter_features(
            programs, n_draws, np.random.default_rng(int(response_seed))), float)
        expected_shape = (len(programs), n_draws, len(HYPOTHESIS_NAMES), parameter_indices.shape[1])
        if draws.shape != expected_shape:
            raise ValueError("Expected parameter feature draws with shape (programs,draws,hypotheses,nodes).")
        # These four summaries are display-only. Information uses every joint
        # parameter-node draw and the full within-hypothesis mixture below.
        parameter_mean = draws.mean(axis=(1, 3))
        parameter_std = draws.std(axis=(1, 3))
        information_features = draws.reshape(-1, len(HYPOTHESIS_NAMES), parameter_indices.shape[1])
    else:
        if (getattr(response_model, "parameter_design_indices", None) is not None or
                config.get("functional_parameters", {}).get("enabled", False)):
            raise ValueError("V7 acquisition requires a posterior parameter design view.")
        draws = response_model.sample_features(
            programs, n_draws, np.random.default_rng(int(response_seed)))
        draws = np.asarray(draws, float)
        if draws.shape != (len(programs), n_draws, len(HYPOTHESIS_NAMES)):
            raise ValueError("Expected joint feature draws with shape (programs,draws,hypotheses).")
        information_features = draws.reshape(-1, len(HYPOTHESIS_NAMES))
    if np.any(~np.isfinite(draws)) or np.any(draws < 0):
        raise ValueError("Acquisition requires finite nonnegative response-feature draws.")
    projection = float(getattr(response_model, "_last_projection_fraction", 0.))
    # Omitting the new keyword at zero retains the legacy bank-call contract.
    # The real parameter bank resolves the same config.search setting at zero.
    extra = {"parameter_information_weight": parameter_weight} if parameter_weight > 0 else {}
    details = bank.information_gain(
        information_features, np.random.default_rng(int(information_seed)),
        n_samples=samples, design_weights=bank.design_weights(epsilon), return_details=True, **extra)
    information = np.asarray(details["information_nats"]).reshape(len(programs), n_draws).mean(1)
    raw = np.asarray(details["raw_information_nats"]).reshape(len(programs), n_draws).mean(1)
    terms = np.asarray(details["per_hypothesis_contributions_nats"]).reshape(
        len(programs), n_draws, len(HYPOTHESIS_NAMES)).mean(1)
    parameter_information = np.zeros_like(information)
    parameter_raw = np.zeros_like(information)
    parameter_terms = np.zeros_like(terms)
    parameter_conditional = np.zeros_like(terms)
    if parameter_weight > 0:
        for key in ("parameter_information_nats", "raw_parameter_information_nats",
                    "per_hypothesis_parameter_contributions_nats", "combined_information_nats"):
            if key not in details:
                raise ValueError("Joint acquisition bank omitted " + key)
        parameter_information = np.asarray(details["parameter_information_nats"]).reshape(len(programs), n_draws).mean(1)
        parameter_raw = np.asarray(details["raw_parameter_information_nats"]).reshape(len(programs), n_draws).mean(1)
        parameter_terms = np.asarray(details["per_hypothesis_parameter_contributions_nats"]).reshape(
            len(programs), n_draws, len(HYPOTHESIS_NAMES)).mean(1)
        parameter_conditional = np.asarray(details["per_hypothesis_parameter_information_nats"]).reshape(
            len(programs), n_draws, len(HYPOTHESIS_NAMES)).mean(1)
    combined = information + parameter_weight * parameter_information
    combined_raw = raw + parameter_weight * parameter_raw
    if parameter_weight > 0:
        reported_combined = np.asarray(details["combined_information_nats"]).reshape(len(programs), n_draws).mean(1)
        if not np.allclose(combined, reported_combined, rtol=1e-10, atol=1e-12):
            raise ValueError("Joint acquisition components do not sum to the combined objective.")
    active = dict(information=information, acquisition=valid*combined, raw=raw,
                  contributions=terms, details=details,
                  parameter_information=parameter_information, parameter_raw=parameter_raw,
                  parameter_contributions=parameter_terms, parameter_conditional=parameter_conditional,
                  combined_information=combined, combined_raw=combined_raw,
                  combined_contributions=terms+parameter_weight*parameter_terms)
    if not np.isfinite(active["acquisition"]).all():
        raise RuntimeError("Nonfinite design-information acquisition.")
    return dict(mean=mean, std=std, valid=valid, novelty=novelty,
                active=active, epsilon=epsilon, parameter_information_weight=parameter_weight,
                information_seed=int(information_seed), response_seed=int(response_seed),
                response_draws=n_draws, projection_fraction=projection,
                parameter_marginalization=parameter_marginal,
                parameter_design_indices=(None if parameter_indices is None else parameter_indices.tolist()),
                parameter_grid_id=grid_id,
                parameter_feature_mean=parameter_mean,
                parameter_feature_std=parameter_std)


def _design_row_fields(scored, index):
    active = scored["active"]
    detail = active["details"]
    parameter_weight = scored["parameter_information_weight"]
    information = float(active["information"][index])
    parameter_information = float(active["parameter_information"][index])
    combined = float(active["combined_information"][index])
    family = lambda values: {name: float(value) for name, value in zip(HYPOTHESIS_NAMES, values)}
    return {
        "acquisition": float(active["acquisition"][index]),
        "expected_information_nats": information,
        "expected_design_information_nats": information,
        "expected_hypothesis_information_nats": information,
        "expected_parameter_information_nats": parameter_information,
        "weighted_expected_parameter_information_nats": parameter_weight*parameter_information,
        "expected_joint_design_information_nats": combined,
        "expected_combined_design_information_nats": combined,
        "parameter_information_weight": parameter_weight,
        "parameter_information_evaluated": bool(detail.get("parameter_information_evaluated", parameter_weight > 0)),
        "parameter_information_raw_nats": float(active["parameter_raw"][index]),
        "parameter_information_clipping_delta_nats": parameter_information-float(active["parameter_raw"][index]),
        "combined_information_raw_nats": float(active["combined_raw"][index]),
        "combined_information_clipping_delta_nats": combined-float(active["combined_raw"][index]),
        "information_raw_nats": float(active["raw"][index]),
        "information_clipping_delta_nats": float(active["information"][index] - active["raw"][index]),
        "per_hypothesis_information_contributions_nats": active["contributions"][index].tolist(),
        "design_information_contributions": {
            name: float(value) for name, value in zip(
                HYPOTHESIS_NAMES, active["contributions"][index])},
        "per_hypothesis_parameter_contributions_nats": active["parameter_contributions"][index].tolist(),
        "per_hypothesis_parameter_information_nats": active["parameter_conditional"][index].tolist(),
        "parameter_information_contributions": family(active["parameter_contributions"][index]),
        "weighted_parameter_information_contributions": family(parameter_weight*active["parameter_contributions"][index]),
        "combined_design_information_contributions": family(active["combined_contributions"][index]),
        "information_contribution_note": "Raw q-weighted Monte Carlo terms may be negative. Hypothesis and parameter sums plus their clipping deltas give their separate information terms; the combined objective is hypothesis information plus lambda times parameter information.",
        "parameter_entropy_nats": float(detail.get("parameter_entropy_nats", 0.)),
        "per_hypothesis_parameter_entropy_nats": detail.get("per_hypothesis_parameter_entropy_nats", [0.]*len(HYPOTHESIS_NAMES)),
        "combined_information_upper_bound_nats": float(detail.get("combined_information_upper_bound_nats", detail["design_entropy_nats"])),
        "scientific_weights_before": detail["scientific_weights"],
        "design_weights_before": detail["design_weights"],
        "design_epsilon": scored["epsilon"],
        "scientific_entropy_nats": float(detail["scientific_entropy_nats"]),
        "design_entropy_nats": float(detail["design_entropy_nats"]),
        "information_sample_counts": detail["sample_counts"],
        "information_samples_requested": detail["n_samples_requested"],
        "information_samples_used": detail["n_samples_used"],
        "information_mc_seed": scored["information_seed"],
        "response_mc_seed": scored["response_seed"],
        "response_feature_draws": scored["response_draws"],
        "predicted_validity": float(scored["valid"][index]),
        "predicted_features": np.asarray(scored["mean"][index]).tolist(),
        "predicted_feature_std": np.asarray(scored["std"][index]).tolist(),
        "reference_feature_scope": ("Fixed reference definitions for diagnostics only" if scored["parameter_marginalization"]
                                    else "Scientific functional definitions"),
        "functional_parameter_marginalization": scored["parameter_marginalization"],
        "parameter_grid_id": scored["parameter_grid_id"],
        "parameter_design_indices": scored["parameter_design_indices"],
        "parameter_design_scope": ("Posterior representatives; full-grid evidence is unchanged" if scored["parameter_marginalization"] else None),
        "predicted_parameter_average_features": (None if scored["parameter_feature_mean"] is None else
                                                 scored["parameter_feature_mean"][index].tolist()),
        "predicted_parameter_average_feature_std": (None if scored["parameter_feature_std"] is None else
                                                    scored["parameter_feature_std"][index].tolist()),
        "parameter_average_feature_scope": ("Display-only average over response draws and posterior representatives; acquisition uses the complete mixture"
                                            if scored["parameter_marginalization"] else None),
        "novelty": float(scored["novelty"][index]),
        "response_projection_fraction": scored["projection_fraction"],
        "acquisition_focus": "global",
        "selection_objective": ("eligibility_probability_times_weighted_hypothesis_parameter_information" if parameter_weight > 0 else
                                "eligibility_probability_times_design_weighted_hypothesis_information"),
    }


def _operation_metadata(base, change):
    """Combine genetic lineage without overwriting earlier repair events."""
    result = copy.deepcopy(base)
    previous_events = copy.deepcopy(result.get("operator_events", []))
    previous_repairs = copy.deepcopy(result.get("duration_repairs", []))
    if not previous_repairs and result.get("duration_repair") is not None:
        previous_repairs.append(copy.deepcopy(result["duration_repair"]))
    result.update(copy.deepcopy(change))
    result["operator_events"] = previous_events + copy.deepcopy(change.get("operator_events", []))
    new_repairs = copy.deepcopy(change.get("duration_repairs", []))
    if not new_repairs and change.get("duration_repair") is not None:
        new_repairs.append(copy.deepcopy(change["duration_repair"]))
    result["duration_repairs"] = previous_repairs + new_repairs
    result["duration_bounds_applied"] = bool(
        base.get("duration_bounds_applied", False) or change.get("duration_bounds_applied", False))
    result["approximation_rmse"] = max(
        float(base.get("approximation_rmse", 0.)), float(change.get("approximation_rmse", 0.)))
    return result


def _rank_score(row, tolerance, acquisition=None):
    value = float(row["acquisition"] if acquisition is None else acquisition)
    if value <= tolerance:
        return (0., float(row["predicted_validity"])*float(row["novelty"]))
    return (value, float(row["novelty"]))


def propose_informative(archive_protocols, observed_keys, response_model, bank,
                       grammar_name, config, seed, round_index, on_generation=None):
    """Run a fixed-state inner GA under current epsilon-mixture information.

    Archived commands seed mutated starting candidates; an already measured
    deterministic action is never assigned fresh observation information.
    Tournament parents and offspring are scored under the same frozen scientific
    bank, design weights and joint response model. One physical action is chosen.
    """
    if grammar_name not in GRAMMARS:
        raise ValueError("Unknown fixed grammar")
    s = search_config(config)
    population = int(s["population_size"])
    generations = int(s["ga_generations"])
    if int(s["batch_size"]) != 1:
        raise ValueError("The sequential discovery study selects exactly one experiment per round.")
    if population < 2 or generations < 1:
        raise ValueError("Require population_size >=2 and ga_generations >=1.")
    finalist_count = int(s["finalist_count"])
    if finalist_count < 0:
        raise ValueError("finalist_count must be nonnegative; zero disables reranking.")
    rng = np.random.default_rng(int(seed)+100003*int(round_index)+1000*GRAMMARS.index(grammar_name))
    score_seed = int(seed)+500003*int(round_index)+29
    response_seed = score_seed+17
    observed = set(observed_keys)
    scores, rows = {}, []
    rejected = 0
    tolerance = float(s["information_tie_tolerance"])

    def normalized(program):
        nonlocal rejected
        try:
            p = normalize_program(program, config)
            if p["grammar"] != grammar_name or not admissible_program(p, config):
                rejected += 1
                return None
            return with_readout(p, config, rng)
        except (ValueError, FloatingPointError, OverflowError):
            rejected += 1
            return None

    def eligible(p):
        return (physical_program_key(p) not in observed
                and observation_key(p, config) not in observed)

    def score(programs, metadata, generation):
        new, meta, seen_here = [], [], set()
        for p, m in zip(programs, metadata):
            key = action_key(p, config)
            if eligible(p) and key not in scores and key not in seen_here:
                new.append(p); meta.append(m); seen_here.add(key)
        if not new:
            return
        scored = _design_scores(
            new, response_model, bank, config,
            information_seed=score_seed, response_seed=response_seed)
        for index, (p, m) in enumerate(zip(new, meta)):
            key = action_key(p, config)
            row = dict(
                candidate_id=f"{grammar_name}_seed{seed}_r{round_index:03d}_p{len(rows):05d}",
                grammar=grammar_name, method="DKL-GA", round=int(round_index),
                ga_generation=int(generation), seed=int(seed), protocol=copy.deepcopy(p),
                physical_program_key=physical_program_key(p),
                observation_key=observation_key(p, config), protocol_key=key, action_key=key,
                observation_time_s=observation_time(p, config),
                dkl_active=True, exact_current_features=False,
                known_charge_gate=known_current_gate(p, config) is not None,
                selected=False, selected_rank=None, evaluated=False,
                eligible_new_evaluation=True, observed_parent=False,
                selection_reason="not_selected", acquisition_stage="screening",
                finalist_reranked=False, **_design_row_fields(scored, index), **m)
            row["screening_acquisition"] = row["acquisition"]
            row["screening_expected_information_nats"] = row["expected_information_nats"]
            row["screening_expected_parameter_information_nats"] = row["expected_parameter_information_nats"]
            row["screening_expected_combined_design_information_nats"] = row["expected_combined_design_information_nats"]
            scores[key] = row
            rows.append(row)

    archive, archived_keys = [], set()
    for entry in archive_protocols:
        p0 = entry.get("protocol", entry) if isinstance(entry, dict) else entry
        p = normalized(p0)
        if p is not None:
            key = physical_program_key(p)
            if key not in archived_keys:
                archive.append(p); archived_keys.add(key)

    def fresh_random():
        for _ in range(1000):
            p = normalized(sample_protocol(grammar_name, config, rng))
            if p is not None and eligible(p):
                return p
        raise RuntimeError("Unable to generate a new admissible waveform under current bounds")

    starters, starter_meta, starter_keys = [], [], set()
    seed_target = min(population, int(math.floor(population*float(s["archive_seed_fraction"]))))
    seeded = seed_attempts = attempts = 0
    archive_order = rng.permutation(len(archive)) if archive else []
    while len(starters) < population and attempts < population*200:
        attempts += 1
        if archive and seeded < seed_target and seed_attempts < max(20, seed_target*12):
            parent_program = archive[int(archive_order[seed_attempts % len(archive)])]
            seed_attempts += 1
            try:
                child, change = mutate_protocol(parent_program, config, rng)
            except (ValueError, FloatingPointError, OverflowError):
                rejected += 1
                continue
            p = normalized(child)
            metadata = _operation_metadata(
                dict(operator="archive_seed", parents=[physical_program_key(parent_program)],
                     seeded_from_observed_archive=True, approximation_rmse=0.), change)
            metadata["operator"] = "archive_seed+" + str(change["operator"])
            is_seed = True
        else:
            p = fresh_random()
            metadata = dict(operator="initial_population", parents=[], approximation_rmse=0.,
                            seeded_from_observed_archive=False, operator_events=[])
            is_seed = False
        if p is None or not eligible(p):
            continue
        key = action_key(p, config)
        if key in starter_keys:
            continue
        starters.append(p); starter_meta.append(metadata); starter_keys.add(key)
        seeded += int(is_seed)
    if len(starters) < population:
        raise RuntimeError("Insufficient distinct admissible candidates for the initial GA population.")
    score(starters, starter_meta, 0)
    if on_generation is not None:
        on_generation(dict(ga_generation=0, candidate_count=len(rows)))
    rank_value = lambda row: _rank_score(row, tolerance)
    parents = sorted(scores.values(), key=rank_value, reverse=True)[:population]

    def parent():
        count = min(int(s["tournament_size"]), len(parents))
        picks = rng.choice(len(parents), size=count, replace=False)
        return max((parents[int(index)] for index in picks), key=rank_value)

    for generation in range(1, generations+1):
        offspring, metas, local_seen = [], [], set()
        attempts = 0
        while len(offspring) < population and attempts < population*200:
            attempts += 1
            if rng.random() < float(s["immigrant_fraction"]):
                child = fresh_random()
                metadata = dict(operator="random_immigrant", parents=[], approximation_rmse=0.,
                                operator_events=[])
            else:
                pa = parent()
                child = copy.deepcopy(pa["protocol"])
                metadata = dict(operator="copy", parents=[pa["physical_program_key"]],
                                approximation_rmse=0., operator_events=[])
                try:
                    if rng.random() < float(s["crossover_probability"]):
                        pb = parent()
                        child, cross = crossover_protocol(child, pb["protocol"], config, rng)
                        metadata = _operation_metadata(metadata, cross)
                        metadata["parents"].append(pb["physical_program_key"])
                    if rng.random() < float(s["mutation_probability"]):
                        previous = metadata["operator"]
                        child, change = mutate_protocol(child, config, rng)
                        metadata = _operation_metadata(metadata, change)
                        metadata["operator"] = (previous+"+"+change["operator"]
                                                if previous.startswith("crossover") else change["operator"])
                except (ValueError, FloatingPointError, OverflowError):
                    rejected += 1
                    continue
            child = normalized(child)
            if child is None:
                continue
            if rng.random() < .25:
                old_readout = observation_time(child, config)
                child = with_readout(
                    child, config, value=float(rng.choice(config["experiment"]["readout_times_s"])))
                metadata["operator"] += "+readout_mutation"
                metadata.setdefault("operator_events", []).append(
                    dict(operator="readout_mutation", before_s=old_readout,
                         after_s=observation_time(child, config),
                         changed=old_readout != observation_time(child, config)))
            key = action_key(child, config)
            if not eligible(child) or key in scores or key in local_seen:
                continue
            offspring.append(child); metas.append(metadata); local_seen.add(key)
        if not offspring:
            break
        score(offspring, metas, generation)
        parents = sorted([*parents, *(scores[action_key(p, config)] for p in offspring)],
                         key=rank_value, reverse=True)[:population]
        if on_generation is not None:
            on_generation(dict(ga_generation=generation, candidate_count=len(rows)))

    available = sorted(rows, key=rank_value, reverse=True)
    if not available:
        raise RuntimeError("No new programs after physical/prefix deduplication.")
    for rank, row in enumerate(available, 1):
        row["screening_pool_rank"] = rank
    hypothesis_only_order = sorted(available, key=lambda row: _rank_score(
        row, tolerance, acquisition=row["predicted_validity"]*row["screening_expected_information_nats"]), reverse=True)
    for rank, row in enumerate(hypothesis_only_order, 1):
        row["screening_hypothesis_only_pool_rank"] = rank
        row["hypothesis_only_rank_scope"] = "Same joint-search candidate pool and screening draws; not a separately run hypothesis-only campaign."
    choices = available
    if finalist_count:
        choices = available[:min(finalist_count, len(available))]
        final_samples = int(s["finalist_info_samples"])
        if final_samples < int(s["info_samples"]):
            raise ValueError("Finalist predictive-sample budget must be at least the screening budget.")
        final_draws = s["finalist_response_draws"]
        final_draws = int(s["response_draws"] if final_draws is None else final_draws)
        scored = _design_scores(
            [row["protocol"] for row in choices], response_model, bank, config,
            information_seed=score_seed+900000007, response_seed=response_seed+900000011,
            information_samples=final_samples, response_draws=final_draws)
        for index, row in enumerate(choices):
            fields = _design_row_fields(scored, index)
            row["finalist_diagnostics"] = fields
            row["acquisition_stage"] = "independent_finalist_rerank"
            row["finalist_reranked"] = True
            # All acquisition components must come from the independent rerank;
            # screening fields remain separately named above.
            row.update(fields)
        choices = sorted(choices, key=rank_value, reverse=True)
        for rank, row in enumerate(choices, 1):
            row["finalist_rank"] = rank
    for row in rows:
        row["eligible_for_final_choice"] = any(row is candidate for candidate in choices)
    chosen = choices[0]
    chosen["selected"] = True
    chosen["selected_rank"] = 1
    if float(s["parameter_information_weight"]) > 0:
        chosen["selection_reason"] = ("coverage_tie_no_joint_information" if chosen["acquisition"] <= tolerance else
                                      "expected_weighted_hypothesis_parameter_information")
    else:
        chosen["selection_reason"] = ("coverage_tie_no_hypothesis_information" if chosen["acquisition"] <= tolerance else
                                      "expected_design_hypothesis_information")
    chosen["archive_seed_count"] = seeded
    chosen["rejected_inadmissible_proposals"] = int(rejected)
    chosen["candidate_pool_size"] = len(rows)
    chosen["ranking_note"] = (
        "Pool ranks use screening resolution. Finalist ranks use independent higher-budget epsilon-mixture scores.")
    return [copy.deepcopy(chosen["protocol"])], rows
