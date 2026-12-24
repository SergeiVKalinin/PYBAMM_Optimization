"""Prospective comparison of four electrical deposition functionals.

The primary response is log1p(gross_mAh / 1 mAh), observed once per
predeclared probe. Every hypothesis has the same zero-intercept working model
    y = beta * log1p(F_h / scale_h) + discrepancy, beta > 0.
A normal--inverse-gamma prior is conditioned on the positive coefficient;
evidence, predictive densities and hypothesis information integrate beta and
variance analytically. The structural mean starts at zero and is monotone in a
causal cumulative feature. The Gaussian discrepancy remains an approximation:
it is not measured cell-to-cell variation and may assign mass below zero.

C042/C008 descriptors integrate the manuscript's frozen nonnegative rate laws.
Calibration does NOT validate their printed coefficients. Charge-gated J^2 and
F2=integral x*M_240[x] dh are declared causal dose hypotheses. In particular the
memory hypothesis is NOT the manuscript's signed two-term endpoint regression.
Frozen printed equations and an instantaneous-F1 ablation are reported separately.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import t as student_t


HYPOTHESIS_NAMES = ("c042", "c008", "charge_gated", "memory")


def default_inference_config() -> dict:
    """Return a fresh, explicit specification of common inference assumptions."""
    return {
        "damage_scale_mAh": 1.0,
        "feature_scales": [1.0, 1.0, 0.1, 0.1],
        "feature_transform": "log1p",
        "zero_intercept": True,
        "model_prior": [0.25, 0.25, 0.25, 0.25],
        "prior_mean": [0.0],
        "prior_covariance": [[4.0]],
        "prior_shape": 2.5,
        "prior_scale": 0.25,
        "information_samples": 64,
        "likelihood": "Gaussian working discrepancy on log1p(gross_mAh / damage_scale_mAh)",
        "positive_slope": True,
    }


def _fixed_feature_scales(config: dict, inference: dict) -> np.ndarray:
    """Fixed, declared scales; never estimated from outcome data.

    The first two dimensions are mAh, the last two are numerical-hour doses.
    Equal scales for the first two and the outcome mean beta=1 recovers their
    frozen integrated predictions exactly. Dose scales are calibration choices,
    not empirical physical constants.
    """
    supplied = inference.get("feature_scales")
    scales = np.asarray([1.0, 1.0, 0.1, 0.1] if supplied is None else supplied,
                        dtype=float)
    if scales.shape != (4,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("feature_scales must contain four finite positive constants.")
    return scales


def transform_damage(damage_mAh, config: dict) -> np.ndarray:
    """Transform measured nonnegative damage without inventing observations."""
    inference = default_inference_config()
    inference.update(config.get("inference", config if "damage_scale_mAh" in config else {}))
    scale = float(inference["damage_scale_mAh"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("damage_scale_mAh must be finite and positive.")
    values = np.asarray(damage_mAh, dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < -1e-12):
        raise ValueError("Only finite nonnegative observed gross deposition may enter the likelihood.")
    return np.log1p(np.maximum(values, 0.0) / scale)


def _feature_array(F) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim == 1 and F.size == 4:
        F = F.reshape(1, 4)
    if F.ndim != 2 or F.shape[1] != 4 or np.any(~np.isfinite(F)):
        raise ValueError("Expected a finite feature matrix with shape (N, 4).")
    if np.any(F < -1e-12):
        raise ValueError("Cumulative hypothesis features must be nonnegative.")
    return np.maximum(F, 0.0)


class HypothesisBank:
    """Bayesian comparison of four zero-origin, increasing deposition models.

    ``fit`` uses all UNIQUE eligible observations. Repeated calls recompute the
    posterior from the same fixed prior, so checkpoint reconstruction does not
    double-count evidence. Cache hits and failed/incomplete experiments must be
    filtered by the caller before fitting.

    ``information_gain`` estimates single-observation model-label information in
    nats. It uses stratified predictive Monte Carlo with common random draws
    across candidate waveforms. Small Monte Carlo excursions are clipped to the
    mathematically possible entropy interval; the estimate is not exact.
    """

    names = list(HYPOTHESIS_NAMES)

    def __init__(self, config: dict | None = None):
        self.config = copy.deepcopy(config or {})
        self.inference = default_inference_config()
        supplied = self.config.get("inference", {})
        # Also accept the inference sub-dictionary on its own for small tests.
        if not supplied and any(k in self.config for k in self.inference):
            supplied = self.config
        self.inference.update(copy.deepcopy(supplied))
        if self.inference.get("positive_slope", True) is not True:
            raise ValueError("This bank implements the selected increasing-damage hypotheses.")
        if self.inference.get("zero_intercept", True) is not True:
            raise ValueError("The v2 cumulative models have a fixed zero intercept.")
        if self.inference.get("feature_transform", "log1p") != "log1p":
            raise ValueError("The v2 bank uses the declared log1p feature transform.")
        self.feature_scales = _fixed_feature_scales(self.config, self.inference)
        self.m0 = np.asarray(self.inference["prior_mean"], dtype=float)
        self.V0 = np.asarray(self.inference["prior_covariance"], dtype=float)
        self.a0 = float(self.inference["prior_shape"])
        self.b0 = float(self.inference["prior_scale"])
        if self.m0.shape != (1,) or self.V0.shape != (1, 1):
            raise ValueError("The zero-intercept prior needs one coefficient and a 1x1 covariance.")
        if not np.all(np.isfinite(self.m0)) or not np.all(np.isfinite(self.V0)):
            raise ValueError("Prior parameters must be finite.")
        if not np.allclose(self.V0, self.V0.T):
            raise ValueError("prior_covariance must be symmetric positive definite.")
        np.linalg.cholesky(self.V0)
        if self.a0 <= 1 or self.b0 <= 0:
            raise ValueError("prior_shape must exceed 1 and prior_scale must be positive.")
        self.P0 = np.linalg.inv(self.V0)
        self.prior = np.asarray(self.inference["model_prior"], dtype=float)
        if self.prior.shape != (4,) or not np.all(np.isfinite(self.prior)) or np.any(self.prior <= 0):
            raise ValueError("All four model prior weights must be finite and positive.")
        self.prior /= self.prior.sum()
        self._log_prior_sign = float(student_t.logcdf(
            self.m0[0] / np.sqrt(self.b0 / self.a0 * self.V0[0, 0]), 2 * self.a0))
        self.fit(np.empty((0, 4)), np.empty(0))

    def fit(self, F, y):
        F = _feature_array(F)
        y = np.asarray(y, dtype=float).reshape(-1)
        if y.size != len(F) or np.any(~np.isfinite(y)):
            raise ValueError("One finite transformed damage observation is required per feature row.")
        self.F = F.copy()
        self.y = y.copy()
        self.n_observations = len(y)
        self.models: list[dict[str, Any]] = []
        self.log_evidence = np.empty(4)
        _, logdetV0 = np.linalg.slogdet(self.V0)
        for h in range(4):
            x = np.log1p(F[:, h] / self.feature_scales[h])
            X = x[:, None]
            precision = self.P0 + X.T @ X
            V = np.linalg.inv(precision)
            m = np.linalg.solve(precision, self.P0 @ self.m0 + X.T @ y)
            a = self.a0 + len(y) / 2
            residual = y - X @ m
            prior_delta = m - self.m0
            b = self.b0 + 0.5 * (residual @ residual + prior_delta @ self.P0 @ prior_delta)
            b = max(float(b), np.finfo(float).tiny)
            nu = 2 * a
            slope_scale = np.sqrt(b / a * V[0, 0])
            log_sign = float(student_t.logcdf(m[0] / slope_scale, nu))
            _, logdetV = np.linalg.slogdet(V)
            logz = (-0.5 * len(y) * np.log(2 * np.pi)
                    + 0.5 * (logdetV - logdetV0)
                    + self.a0 * np.log(self.b0) - a * np.log(b)
                    + gammaln(a) - gammaln(self.a0)
                    + log_sign - self._log_prior_sign)
            model = dict(m=m, V=V, a=float(a), b=b, nu=float(nu),
                         slope_scale=float(slope_scale), log_sign=log_sign)
            self.models.append(model)
            self.log_evidence[h] = logz
        logposterior = np.log(self.prior) + self.log_evidence
        self.log_weights = logposterior - logsumexp(logposterior)
        self.weights = np.exp(self.log_weights)
        return self

    def _predictive_parts(self, F: np.ndarray, h: int):
        model = self.models[h]
        X = np.log1p(F[:, h] / self.feature_scales[h])[:, None]
        mu = X @ model["m"]
        scale2 = model["b"] / model["a"] * (
            1 + np.einsum("ij,jk,ik->i", X, model["V"], X))
        covariance = model["b"] / model["a"] * (X @ model["V"][:, 0])
        slope_scale2 = model["slope_scale"] ** 2
        return model, mu, scale2, covariance, slope_scale2

    @staticmethod
    def _truncated_standard_moments(model):
        nu = model["nu"]
        lower = -model["m"][0] / model["slope_scale"]
        ratio = np.exp(student_t.logpdf(lower, nu) - model["log_sign"])
        ez = (nu + lower * lower) / (nu - 1) * ratio
        ez2 = (nu + lower * (nu + lower * lower) * ratio) / (nu - 2)
        # Floating-point cancellation only; no scientific variance floor.
        return float(ez), float(max(ez2, ez * ez))

    def predict(self, F):
        """Exact mean/std of the noise-inclusive positive-slope predictive law."""
        F = _feature_array(F)
        means, variances = np.empty((len(F), 4)), np.empty((len(F), 4))
        for h in range(4):
            model, mu, scale2, covariance, slope_scale2 = self._predictive_parts(F, h)
            ez, ez2 = self._truncated_standard_moments(model)
            rho = covariance / slope_scale2
            residual_scale2 = np.maximum(scale2 - covariance * covariance / slope_scale2, 0.0)
            means[:, h] = mu + rho * model["slope_scale"] * ez
            variances[:, h] = (rho * rho * slope_scale2 * max(ez2 - ez * ez, 0.0)
                              + residual_scale2 * (model["nu"] + ez2) / (model["nu"] - 1))
        return means, np.sqrt(np.maximum(variances, 0.0))

    def _log_predictive_many(self, F: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Return N x 4 x S integrated log densities for N x S outcomes."""
        if values.ndim != 2 or values.shape[0] != len(F):
            raise ValueError("Outcome grid must have shape (N,S).")
        result = np.empty((len(F), 4, values.shape[1]))
        for h in range(4):
            model, mu, scale2, covariance, slope_scale2 = self._predictive_parts(F, h)
            residual = values - mu[:, None]
            normalized2 = residual * residual / scale2[:, None]
            conditional_mean = (model["m"][0]
                                + covariance[:, None] / scale2[:, None] * residual)
            remaining = np.maximum(slope_scale2 - covariance * covariance / scale2,
                                   np.finfo(float).tiny)
            conditional_scale = np.sqrt(
                remaining[:, None] * (model["nu"] + normalized2) / (model["nu"] + 1))
            log_sign_given_y = student_t.logcdf(
                conditional_mean / conditional_scale, model["nu"] + 1)
            base = student_t.logpdf(
                residual / np.sqrt(scale2[:, None]), model["nu"]) - 0.5 * np.log(scale2[:, None])
            result[:, h, :] = base + log_sign_given_y - model["log_sign"]
        return result

    def log_predictive(self, F, y):
        """Integrated log density for every observation under every hypothesis."""
        F = _feature_array(F)
        y = np.asarray(y, dtype=float)
        if y.ndim == 0:
            y = np.full(len(F), float(y))
        y = y.reshape(-1)
        if len(y) != len(F) or np.any(~np.isfinite(y)):
            raise ValueError("Expected one finite outcome per candidate.")
        return self._log_predictive_many(F, y[:, None])[:, :, 0]

    def _sample_one_model(self, F: np.ndarray, h: int, n_samples: int, rng):
        """Exact predictive draws, with common random quantiles across candidates."""
        model, mu, scale2, covariance, slope_scale2 = self._predictive_parts(F, h)
        u = np.maximum(rng.random(n_samples), np.finfo(float).eps)
        # Tail parameterization avoids loss of precision when Pr(beta>0) is tiny.
        survival = np.exp(np.maximum(np.log(u) + model["log_sign"],
                                     np.log(np.finfo(float).tiny)))
        z = student_t.isf(survival, model["nu"])
        slope_delta = model["slope_scale"] * z
        conditional_mean = mu[:, None] + covariance[:, None] / slope_scale2 * slope_delta[None, :]
        remaining = np.maximum(scale2 - covariance * covariance / slope_scale2, 0.0)
        conditional_scale = np.sqrt(
            remaining[:, None] * (model["nu"] + z[None, :] ** 2) / (model["nu"] + 1))
        noise = rng.standard_t(model["nu"] + 1, size=n_samples)
        return conditional_mean + conditional_scale * noise[None, :]

    def predictive_samples(self, F, n_samples=256, rng=None):
        """Return N x 4 x S exact marginal predictive draws (not new evidence)."""
        F = _feature_array(F)
        rng = np.random.default_rng(0) if rng is None else rng
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError("n_samples must be positive.")
        return np.stack([self._sample_one_model(F, h, n_samples, rng)
                         for h in range(4)], axis=1)

    def information_gain(self, F, rng=None, n_samples=None, focus=None):
        """Estimate global or one-versus-rest model information, in nats.

        n_samples is approximately the TOTAL number of stratified mixture draws,
        not a per-model count. Each non-negligible model receives at least four
        draws. Common draws across candidates reduce noise in evolutionary ranks.
        ``focus`` changes acquisition attention only, never scientific weights.
        """
        F = _feature_array(F)
        if not len(F):
            return np.empty(0)
        rng = np.random.default_rng(0) if rng is None else rng
        n_samples = int(n_samples or self.inference["information_samples"])
        if n_samples < 4:
            raise ValueError("Use at least four predictive samples.")
        if focus is None or focus == "global":
            focus_index = None
            upper = -float(np.sum(self.weights * self.log_weights))
        else:
            focus_index = self.names.index(focus) if isinstance(focus, str) else int(focus)
            if focus_index not in range(4):
                raise ValueError("Unknown focused hypothesis.")
            weight = float(self.weights[focus_index])
            if weight <= 1e-15 or 1 - weight <= 1e-15:
                return np.zeros(len(F))
            upper = -weight * math.log(weight) - (1 - weight) * math.log1p(-weight)
        if upper <= 1e-14:
            return np.zeros(len(F))
        result = np.zeros(len(F))
        for source in range(4):
            if self.weights[source] <= 1e-15:
                continue
            count = max(4, int(round(n_samples * self.weights[source])))
            values = self._sample_one_model(F, source, count, rng)
            logp = self._log_predictive_many(F, values)
            logmixture = logsumexp(logp + self.log_weights[None, :, None], axis=1)
            if focus_index is None or source == focus_index:
                logconditional = logp[:, source if focus_index is None else focus_index, :]
            else:
                competitors = np.arange(4) != focus_index
                logconditional = (logsumexp(
                    logp[:, competitors, :] + self.log_weights[None, competitors, None], axis=1)
                    - np.log1p(-self.weights[focus_index]))
            result += self.weights[source] * np.mean(logconditional - logmixture, axis=1)
        result = np.clip(result, 0.0, upper)
        result[np.abs(result) < 1e-12] = 0.0
        if np.any(~np.isfinite(result)):
            raise FloatingPointError("Nonfinite information estimate; inspect inference inputs.")
        return result

    def predictive_check(self, F, y, *, n_samples=512, rng=None, level=0.90):
        """Held-out descriptive checks; never turn these rows into training data."""
        F = _feature_array(F)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(F):
            raise ValueError("Held-out features/outcomes must align.")
        mean, std = self.predict(F)
        draws = self.predictive_samples(F, n_samples=n_samples, rng=rng)
        lower, upper = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=2)
        scores = self.log_predictive(F, y)
        out = {}
        for h, name in enumerate(self.names):
            out[name] = {
                "n": len(y),
                "mean_log_predictive_density": float(np.mean(scores[:, h])) if len(y) else None,
                "rmse_transformed_damage": float(np.sqrt(np.mean((y - mean[:, h]) ** 2))) if len(y) else None,
                "predictive_interval_level": level,
                "predictive_interval_coverage": float(np.mean((y >= lower[:, h]) & (y <= upper[:, h]))) if len(y) else None,
                "mean_predictive_probability_below_zero": float(np.mean(draws[:, h, :] < 0)) if len(y) else None,
                "interpretation": "Descriptive predictive checks, not proof that a model is physically true.",
            }
        return out

    def snapshot(self):
        summaries = []
        for h, model in enumerate(self.models):
            ez, ez2 = self._truncated_standard_moments(model)
            mean_slope = model["m"][0] + model["slope_scale"] * ez
            mean_intercept = 0.0
            tail = np.exp(model["log_sign"]) * np.asarray([0.975, 0.025])
            slope_interval = (model["m"][0]
                              + model["slope_scale"] * student_t.isf(tail, model["nu"]))
            summaries.append({
                "hypothesis": self.names[h],
                "untruncated_location": model["m"].tolist(),
                "untruncated_covariance_factor": model["V"].tolist(),
                "inverse_gamma_shape": model["a"],
                "inverse_gamma_scale": model["b"],
                "log_positive_slope_probability_untruncated": model["log_sign"],
                "mean_intercept": float(mean_intercept),
                "mean_positive_slope": float(max(mean_slope, 0.0)),
                "positive_slope_95pct_interval": np.maximum(slope_interval, 0.0).tolist(),
            })
        no_variation = self.n_observations < 2 or float(np.ptp(self.y)) <= 1e-8
        return {
            "names": list(self.names),
            "n_observations": self.n_observations,
            "weights": self.weights.tolist(),
            "log_evidence": self.log_evidence.tolist(),
            "model_prior": self.prior.tolist(),
            "feature_scales": self.feature_scales.tolist(),
            "entropy_nats": -float(np.sum(self.weights * self.log_weights)),
            "positive_slope": True,
            "zero_intercept": True,
            "feature_transform": "log1p",
            "response": "gross_observation_mAh",
            "calibration": "Recalibrated structural laws; frozen manuscript predictions are separate diagnostics",
            "likelihood": self.inference["likelihood"],
            "inference": "Exact NIG evidence and predictive densities conditioned on positive slope",
            "models": summaries,
            "outcome_variation_resolved": not no_variation,
            "scientific_conclusion": (
                "Unresolved: insufficient observed outcome variation." if no_variation else
                "Relative support within four causal cumulative candidates; assess held-out adequacy and the separate memory ablation."),
        }


def memory_ablation_check(training_records, heldout_records, config=None, *, n_samples=256,
                          instantaneous_feature_key="instantaneous_voltage_dose"):
    """Compare F2 memory dose with instantaneous F1 on fresh held-out programs.

    This is a separate diagnostic, never an additional primary hypothesis and
    never used by acquisition. Supply one campaign's records. Both alternatives
    use the same unique eligible training observations, zero-intercept prior,
    numerical-hour scale, response and discrepancy. Held-out records are used
    only for scoring; neither their outcomes nor features affect calibration.

    Replacing F2 by F1 tests these two scalar dose explanations. It does not
    establish memory beyond all possible instantaneous V--I descriptions, and
    it does not validate the manuscript's signed two-term endpoint regression.
    """
    training_records, heldout_records = list(training_records), list(heldout_records)
    campaigns = {row["campaign"] for row in training_records + heldout_records
                 if row.get("campaign") is not None}
    if len(campaigns) > 1:
        raise ValueError("Run the memory ablation separately for each campaign; do not pool repeated physical programs across policies/seeds.")
    if not isinstance(instantaneous_feature_key, str) or not instantaneous_feature_key:
        raise ValueError("instantaneous_feature_key must name the recorded F1 dose.")

    def usable_unique(rows, *, training):
        result, seen_waveforms, seen_prefixes = [], set(), set()
        excluded = {"ineligible_or_nonfinite": 0, "duplicate": 0, "wrong_stage": 0}
        for i, row in enumerate(rows):
            if training and (row.get("stage") == "heldout"
                             or row.get("used_for_learning") is False):
                excluded["wrong_stage"] += 1
                continue
            if not training and row.get("stage") not in (None, "heldout"):
                excluded["wrong_stage"] += 1
                continue
            try:
                feature = np.asarray(row["features"], dtype=float)
                f1 = float(row[instantaneous_feature_key])
                outcome = float(row["outcome_y"])
                valid = (row.get("eligible_damage", False)
                         and feature.shape == (4,) and np.isfinite(feature).all()
                         and (feature >= 0).all() and np.isfinite(f1) and f1 >= 0
                         and np.isfinite(outcome))
            except (KeyError, TypeError, ValueError):
                valid = False
            if not valid:
                excluded["ineligible_or_nonfinite"] += 1
                continue
            key = row.get("physical_program_key", row.get("candidate_id", f"row_{i}"))
            prefix = row.get("observation_key", key)
            if key in seen_waveforms or prefix in seen_prefixes:
                excluded["duplicate"] += 1
                continue
            seen_waveforms.add(key)
            seen_prefixes.add(prefix)
            result.append((key, row))
        return result, excluded

    train, excluded_train = usable_unique(training_records, training=True)
    heldout, excluded_holdout = usable_unique(heldout_records, training=False)
    train_keys = {key for key, _ in train}
    train_prefixes = {row.get("observation_key", key) for key, row in train}
    overlap = sum(key in train_keys or row.get("observation_key", key) in train_prefixes
                  for key, row in heldout)
    heldout = [(key, row) for key, row in heldout if key not in train_keys
               and row.get("observation_key", key) not in train_prefixes]
    result = {
        "scope": "Separate F2-memory versus F1-instantaneous scalar-dose diagnostic; not part of acquisition or the four-model posterior",
        "calibration": "Identical zero-intercept positive-slope NIG law and feature scale for both alternatives",
        "n_unique_training_programs": len(train),
        "n_unique_eligible_heldout_programs": len(heldout),
        "excluded_training": excluded_train,
        "excluded_heldout": excluded_holdout,
        "excluded_training_overlap": overlap,
        "mean_log_predictive_density_memory_minus_instantaneous": None,
        "model_checks": {},
        "paired_heldout_log_predictive_differences": [],
        "interpretation": "No independent memory-effect claim follows from the primary four-model winner alone.",
    }
    if not train or not heldout:
        result["status"] = "insufficient_training_or_heldout_observations"
        return result

    def arrays(rows, instantaneous):
        F = np.asarray([row["features"] for _, row in rows], dtype=float)
        if instantaneous:
            F[:, 3] = [row[instantaneous_feature_key] for _, row in rows]
        y = np.asarray([row["outcome_y"] for _, row in rows], dtype=float)
        return F, y

    scores = {}
    for label, instantaneous in [("memory_F2", False), ("instantaneous_F1", True)]:
        F_train, y_train = arrays(train, instantaneous)
        F_test, y_test = arrays(heldout, instantaneous)
        bank = HypothesisBank(config).fit(F_train, y_train)
        scores[label] = bank.log_predictive(F_test, y_test)[:, 3]
        check = bank.predictive_check(
            F_test, y_test, n_samples=int(n_samples), rng=np.random.default_rng(85123))
        result["model_checks"][label] = check["memory"]
        result["model_checks"][label]["coefficient"] = bank.snapshot()["models"][3]
    differences = scores["memory_F2"] - scores["instantaneous_F1"]
    result["mean_log_predictive_density_memory_minus_instantaneous"] = float(differences.mean())
    result["paired_heldout_log_predictive_differences"] = [
        {"physical_program_key": key, "memory_minus_instantaneous": float(delta)}
        for (key, _), delta in zip(heldout, differences)]
    both = train + heldout
    f1 = np.asarray([row[instantaneous_feature_key] for _, row in both], float)
    f2 = np.asarray([row["features"][3] for _, row in both], float)
    if np.ptp(f1) > 1e-12 and np.ptp(f2) > 1e-12:
        result["F1_F2_correlation_all_scored_programs"] = float(np.corrcoef(f1, f2)[0, 1])
    else:
        result["F1_F2_correlation_all_scored_programs"] = None
    result["status"] = ("indistinguishable_or_constant_doses" if
                        (np.allclose(f1, f2, atol=1e-12, rtol=1e-9)
                         or max(np.ptp(f1), np.ptp(f2)) <= 1e-12)
                        else "scored_on_heldout_programs")
    return result
