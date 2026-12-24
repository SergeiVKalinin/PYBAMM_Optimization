"""Information-guided evolution with a shared, jointly trained deep-kernel GP.

The GP models four causal electrical response functionals at a planned readout,
not damage utility or stale information rewards. Its matrix-normal covariance
preserves within-candidate feature correlations. Voltage response remains unknown
under current control, so the former all-current four-feature override is absent.

Validity uses a regularized Bayesian logistic head on command summaries and
the shared learned representation, with a Laplace predictive approximation. It
uses actual completed/failed records; it is not a claim of calibrated physical
safety. Continuous grammar bounds are enforced independently. Conditional GP uncertainty does not integrate neural
network/hyperparameter uncertainty. Check forecast calibration in held-out data.
"""
from __future__ import annotations

import copy
import math
import time
import numpy as np

from ah_grammar import (
    GRAMMARS, encode_protocol, sample_protocol, mutate_protocol,
    crossover_protocol, normalize_program, admissible_program,
    physical_program_key, exact_command_features, command_segment_features,
    segment_value, segment_bounds,
)
from ah_actions import action_key, encode_action, observation_time, observation_key, with_readout
from ah_hypotheses import HYPOTHESIS_NAMES
from ah_features import known_current_gate


SEARCH_DEFAULTS = dict(
    population_size=48, ga_generations=3, batch_size=1,
    dkl_min_train=4, dkl_steps=40, dkl_lr=.025, dkl_hidden=32,
    dkl_latent=4, response_draws=4, info_samples=48,
    immigrant_fraction=.15, crossover_probability=.7,
    mutation_probability=.9, tournament_size=3, focus="global",
    validity_prior_std=1.5, validity_intercept_std=2.5, validity_quadrature_points=24,
    information_tie_tolerance=1e-7, diversity_weight=.1, response_moment_samples=128,
)


def search_config(config):
    out = {**SEARCH_DEFAULTS, **config.get("search", {})}
    supplied = config.get("search", {})
    if "population_size" not in supplied:
        out["population_size"] = supplied.get("population", supplied.get("pool_size", 48))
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
    return np.array([*normalized, max_block/max(imax*ratio,1e-9),max_block_time,
                     vfrac,vsum,vtime,
                     0. if not np.isfinite(vminimum) else vminimum,
                     0. if not np.isfinite(vmaximum) else vmaximum,vfirst],float)


class ResponseDKL:
    """Conditional multioutput GP response forecast and validity proxy."""

    def __init__(self, model, train_x, train_y, center, scale, status_x,
                 statuses, config, diagnostics, status_programs):
        import torch
        self.model = model
        self.config = copy.deepcopy(config)
        self.center = np.asarray(center, float)
        self.scale = np.asarray(scale, float)
        self.diagnostics = diagnostics
        self._train_x = train_x
        self._status_x = status_x
        self._statuses = np.asarray(statuses, float)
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
        self._B_chol = np.linalg.cholesky(self._B + np.eye(4)*1e-10)
        self._last_projection_fraction = 0.
        self._summary_cache={}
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
        z = self.latent(programs)
        k = self._kernel(self._train_z, z)
        mu = k.T @ self._alpha
        vv = solve_triangular(self._L, k, lower=True, check_finite=False)
        # Include the fitted response nugget, so this is a response forecast,
        # not merely the latent-function standard deviation.
        variance = np.maximum(self._signal - (vv*vv).sum(0), 0.) + self._noise
        return mu, variance, z

    def _exact(self, programs):
        # The old current-only descriptors are not the v2 scientific scores.
        # Joint V/I and memory scores must never be replaced by those values.
        return [known_current_gate(p, self.config) for p in programs]

    def predict(self, programs):
        """Return Monte Carlo moments of the constrained forecast (N,4).

        A fixed local random stream makes display/validation summaries
        reproducible. All four v2 response scores use the correlated DKL forecast.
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

    def sample_features(self, programs, n_draws, rng):
        """Draw correlated response features, with common normals for scoring.

        Common Monte Carlo normals reduce candidate-ranking noise. They do not
        represent the full GP covariance *between* different programs; default
        acquisition is one experiment at a time. Return shape (N,R,4).
        """
        if not programs:
            return np.empty((0, int(n_draws), 4))
        mu, variance, _ = self._distribution(programs)
        common = rng.standard_normal((int(n_draws), 4)) @ self._B_chol.T
        normal = mu[:, None, :] + np.sqrt(variance)[:, None, None]*common[None, :, :]
        transformed = self.center[None, None, :] + self.scale[None, None, :]*normal
        raw = np.expm1(np.clip(transformed, -30, 30))
        out = _project_features(raw.copy(), self.config)
        self._last_projection_fraction = float(np.mean(np.any(np.abs(out-raw)>1e-10, axis=-1)))
        for i, exact in enumerate(self._exact(programs)):
            if exact is not None:
                out[i, :, 2] = float(exact)
        return out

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


def fit_response_dkl(records, config, seed):
    """Fit a neural embedding and correlated exact GP jointly by likelihood.

    Only complete response trajectories train the conditional response GP. All
    unique executed statuses train the validity proxy. Missing outcomes are not
    fabricated. An insufficient sample causes an explicit error, not a silent
    switch to random search.
    """
    import torch
    from torch import nn
    s = search_config(config)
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
            self.raw_output_factor = nn.Parameter(torch.eye(4, dtype=torch.float64))

        def signal_variance(self):
            return torch.exp(2*self.log_signal.clamp(-5, 4))

        def kernel(self, a, b):
            length = torch.exp(self.log_length.clamp(-5, 4))
            return self.signal_variance()*torch.exp(-.5*torch.cdist(a/length, b/length).square())

        def output_covariance(self):
            lower = torch.tril(self.raw_output_factor, diagonal=-1)
            diagonal = torch.nn.functional.softplus(torch.diagonal(self.raw_output_factor))+.05
            lower = lower+torch.diag(diagonal)
            raw = lower@lower.T + torch.eye(4, dtype=torch.float64)*.02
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
        response_targets=list(HYPOTHESIS_NAMES),
        feature_transform="log1p, then training-set standardization",
        training_count=len(complete), status_training_count=len(records),
        completed_count=int(statuses.sum()), invalid_count=int((1-statuses).sum()),
        input_dimension=int(xx.shape[1]), latent_dimension=int(s["dkl_latent"]),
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
    predictor = ResponseDKL(model, xx, yy, center, scale, sx, statuses, config, diagnostics,
                            [r["protocol"] for r in records])
    diagnostics["output_correlation"] = predictor._B.tolist()
    diagnostics["response_noise_normalized_std"] = float(np.sqrt(predictor._noise))
    # Report un-overridden model fit so exact current formulas cannot hide a bad GP.
    raw_mu, _, _ = predictor._distribution([r["protocol"] for r in complete])
    raw_mean = np.expm1(np.clip(center+raw_mu*scale, -30, 30))
    diagnostics["raw_response_training_rmse"] = np.sqrt(np.mean((raw_mean-response)**2, axis=0)).tolist()
    return predictor


def propose_informative(archive_protocols, observed_keys, response_model, bank,
                       grammar_name, config, seed, round_index):
    """Evolve fixed-grammar programs under the current hypothesis-information score.

    All archived parents are rescored with the current posterior. Archived
    programs may seed offspring but cannot be selected as new observations.
    Scores are cached within this call and share Monte Carlo random numbers.
    Default batch size is one. Larger batches use a diversity heuristic rather
    than claiming exact joint batch information optimization.
    """
    if grammar_name not in GRAMMARS:
        raise ValueError("Unknown fixed grammar")
    s = search_config(config)
    population = int(s["population_size"])
    generations = int(s["ga_generations"])
    batch_size = int(s["batch_size"])
    if population < batch_size or population < 2 or generations < 1:
        raise ValueError("Require population_size >= max(2,batch_size), ga_generations >= 1")
    rng = np.random.default_rng(int(seed)+100003*int(round_index)+1000*GRAMMARS.index(grammar_name))
    score_seed = int(seed)+500003*int(round_index)+29
    response_seed = score_seed+17
    focus = s.get("focus", "global")
    focus = None if focus in (None, "global", "all") else focus
    observed = set(observed_keys)
    scores, rows = {}, []
    rejected = 0

    def normalized(p):
        nonlocal rejected
        try:
            p = normalize_program(p, config)
            if p["grammar"] != grammar_name or not admissible_program(p, config):
                rejected += 1
                return None
            return with_readout(p, config, rng)
        except (ValueError, FloatingPointError, OverflowError):
            rejected += 1
            return None

    def score(programs, metadata, generation):
        new, meta, seen_here = [], [], set()
        for p, m in zip(programs, metadata):
            key = action_key(p, config)
            if key not in scores and key not in seen_here:
                new.append(p); meta.append(m); seen_here.add(key)
        if not new:
            return
        mean, std = response_model.predict(new)
        valid = response_model.valid_probability(new)
        novelty = response_model.novelty(new)
        draws = response_model.sample_features(new, int(s["response_draws"]), np.random.default_rng(response_seed))
        # The inference module also uses common random draws across its rows.
        values = bank.information_gain(draws.reshape(-1, 4), np.random.default_rng(score_seed),
                                       n_samples=int(s["info_samples"]), focus=focus)
        information = np.maximum(np.asarray(values, float).reshape(len(new), -1).mean(1), 0.)
        acquisition = valid*information
        if not np.all(np.isfinite(acquisition)):
            raise RuntimeError("Nonfinite hypothesis-information acquisition")
        for i, (p, m) in enumerate(zip(new, meta)):
            key = action_key(p, config)
            waveform_key = physical_program_key(p)
            prefix_key = observation_key(p, config)
            row = dict(
                candidate_id=f"{grammar_name}_seed{seed}_r{round_index:03d}_p{len(rows):05d}",
                grammar=grammar_name, method="DKL-GA", round=int(round_index),
                ga_generation=int(generation), seed=int(seed), protocol=copy.deepcopy(p),
                physical_program_key=waveform_key, observation_key=prefix_key, protocol_key=key, action_key=key,
                observation_time_s=observation_time(p, config),
                acquisition=float(acquisition[i]), expected_information_nats=float(information[i]),
                predicted_validity=float(valid[i]), predicted_features=mean[i].tolist(),
                predicted_feature_std=std[i].tolist(), novelty=float(novelty[i]),
                dkl_active=True, exact_current_features=False,
                known_charge_gate=known_current_gate(p, config) is not None,
                acquisition_focus=focus or "global", selected=False, selected_rank=None,
                evaluated=False, eligible_new_evaluation=waveform_key not in observed and prefix_key not in observed,
                selection_reason="not_selected", observed_parent=waveform_key in observed or prefix_key in observed,
                response_projection_fraction=float(response_model._last_projection_fraction),
                **m,
            )
            scores[key] = row
            rows.append(row)

    archive, archive_meta = [], []
    for entry in archive_protocols:
        p0 = entry.get("protocol", entry) if isinstance(entry, dict) else entry
        p = normalized(p0)
        if p is not None:
            archive.append(p)
            archive_meta.append(dict(operator="archive_rescore", parents=[], approximation_rmse=0.))
    score(archive, archive_meta, 0)

    def rank_value(row):
        # Explicitly a secondary coverage tie-break, not a damage reward.
        if row["acquisition"] <= float(s["information_tie_tolerance"]):
            return (0., row["predicted_validity"]*row["novelty"])
        return (row["acquisition"], row["novelty"])

    def fresh_random():
        for _ in range(1000):
            p = normalized(sample_protocol(grammar_name, config, rng))
            if p is not None:
                return p
        raise RuntimeError("Unable to generate an admissible waveform under current grammar bounds")

    starters, starter_meta = [], []
    starter_keys = set()
    attempts = 0
    while len(starters) < population and attempts < population*200:
        attempts += 1
        p = fresh_random(); key = action_key(p, config)
        if key in scores or key in starter_keys:
            continue
        starters.append(p); starter_keys.add(key)
        starter_meta.append(dict(operator="initial_population", parents=[], approximation_rmse=0.))
    if len(starters) < batch_size:
        raise RuntimeError("Insufficient unique admissible initial GA candidates")
    score(starters, starter_meta, 0)
    parents = sorted(scores.values(), key=rank_value, reverse=True)[:population]

    def parent():
        count = min(int(s["tournament_size"]), len(parents))
        picks = rng.choice(len(parents), size=count, replace=False)
        return max((parents[int(i)] for i in picks), key=rank_value)

    for generation in range(1, generations+1):
        offspring, metas, local_seen = [], [], set()
        attempts = 0
        while len(offspring) < population and attempts < population*200:
            attempts += 1
            if rng.random() < float(s["immigrant_fraction"]):
                child = fresh_random()
                metadata = dict(operator="random_immigrant", parents=[], approximation_rmse=0.)
            else:
                pa = parent()
                child = copy.deepcopy(pa["protocol"])
                metadata = dict(operator="copy", parents=[pa["physical_program_key"]], approximation_rmse=0.)
                if rng.random() < float(s["crossover_probability"]):
                    pb = parent()
                    child, cross = crossover_protocol(child, pb["protocol"], config, rng)
                    metadata.update(cross)
                    metadata["parents"].append(pb["physical_program_key"])
                if rng.random() < float(s["mutation_probability"]):
                    previous = metadata["operator"]
                    child, change = mutate_protocol(child, config, rng)
                    metadata.update(change)
                    metadata["operator"] = (previous+"+"+change["operator"] if previous == "crossover" else change["operator"])
            child = normalized(child)
            if child is None:
                continue
            if rng.random() < .25:
                child = with_readout(child, config, value=float(rng.choice(config["experiment"]["readout_times_s"])))
                metadata["operator"] += "+readout_mutation"
            key = action_key(child, config)
            if key in scores or key in local_seen:
                continue
            offspring.append(child); metas.append(metadata); local_seen.add(key)
        if not offspring:
            break
        score(offspring, metas, generation)
        parents = sorted([*parents, *(scores[action_key(p, config)] for p in offspring)],
                         key=rank_value, reverse=True)[:population]

    available = [r for r in rows if r["eligible_new_evaluation"]]
    if len(available) < batch_size:
        raise RuntimeError("Insufficient new programs after physical deduplication")
    # Batch >1 uses a declared diversity tie/discount; batch_size=1 is exact
    # maximization over the GA-generated acquisition estimates.
    selected_rows = []
    available.sort(key=rank_value, reverse=True)
    while len(selected_rows) < batch_size:
        if not selected_rows:
            chosen = available[0]
        else:
            selected_z = response_model.latent([r["protocol"] for r in selected_rows])
            candidate_z = response_model.latent([r["protocol"] for r in available])
            distance = np.sqrt(np.square(candidate_z[:, None, :]-selected_z[None, :, :]).sum(-1)).min(1)
            adjusted = np.array([r["acquisition"] for r in available]) * (1-np.exp(-distance/max(float(s["diversity_weight"]), 1e-8)))
            if np.max(adjusted) <= float(s["information_tie_tolerance"]):
                adjusted = distance * np.array([r["predicted_validity"] for r in available])
            chosen = available[int(np.argmax(adjusted))]
        selected_rows.append(chosen)
        available = [r for r in available if r["physical_program_key"] != chosen["physical_program_key"]]
    for rank, row in enumerate(selected_rows, start=1):
        row["selected"] = True
        row["selected_rank"] = rank
        row["selection_reason"] = (
            "coverage_tie_no_hypothesis_information"
            if row["acquisition"] <= float(s["information_tie_tolerance"])
            else ("expected_hypothesis_information" if focus is None else f"expected_information_about_{focus}")
        )
        if rank > 1:
            row["selection_reason"] += "+batch_diversity_heuristic"
        row["rejected_inadmissible_proposals"] = int(rejected)
    return [copy.deepcopy(r["protocol"]) for r in selected_rows], rows


def propose_random(observed_keys, response_model, bank, grammar_name, config, seed, round_index):
    """Independent feasible-command sampling baseline; information is logged only.

No DKL, model probability, outcome or information score affects which program
is drawn. DKL is fitted on the same budget for prospective diagnostics.
"""
    rng = np.random.default_rng(int(seed) + 300007 * int(round_index) + 43)
    blocked = set(observed_keys)
    for _ in range(10000):
        p = normalize_program(sample_protocol(grammar_name, config, rng), config)
        p = with_readout(p, config, rng)
        if admissible_program(p, config) and physical_program_key(p) not in blocked and observation_key(p, config) not in blocked:
            break
    else:
        raise RuntimeError("Could not sample a new admissible random program")
    mean, std = response_model.predict([p])
    validity = float(response_model.valid_probability([p])[0])
    s = search_config(config)
    draws = response_model.sample_features([p], int(s["response_draws"]), np.random.default_rng(int(seed)+round_index+83))
    focus = s.get("focus", "global")
    focus = None if focus == "global" else focus
    information = float(np.mean(bank.information_gain(draws.reshape(-1, 4),
        np.random.default_rng(int(seed)+round_index+89), n_samples=int(s["info_samples"]), focus=focus)))
    row = dict(candidate_id=f"{grammar_name}_seed{seed}_random_r{round_index:03d}",
        grammar=grammar_name, method="random_feasible_command", round=int(round_index),
        ga_generation=0, seed=int(seed), protocol=copy.deepcopy(p),
        physical_program_key=physical_program_key(p), protocol_key=action_key(p, config),
        observation_key=observation_key(p, config),
        action_key=action_key(p, config), observation_time_s=observation_time(p, config),
        acquisition=0., expected_information_nats=information,
        predicted_validity=validity, predicted_features=mean[0].tolist(),
        predicted_feature_std=std[0].tolist(), dkl_active=True,
        exact_current_features=False, acquisition_focus=focus or "global",
        selected=True, selected_rank=1, eligible_new_evaluation=True,
        selection_reason="random_feasible_command_no_information_selection",
        operator="random_sample", parents=[], approximation_rmse=0.)
    return [p], [row]
