"""Planned readout actions, separate from deterministic physical waveform identity.

A waveform is evaluated at most once per campaign. Different readout times on
the same simulated trajectory never become independent evidence rows.
"""
from __future__ import annotations
import copy
import hashlib
import json
import numpy as np
from ah_grammar import physical_program_key, segment_value, mode_bounds


def observation_time(program, config):
    horizon = float(config["experiment"]["probe_duration_s"])
    value = float(program.get("observation_time_s", horizon))
    if not np.isfinite(value) or value <= 0 or value > horizon + 1e-9:
        raise ValueError("Observation time must be positive and within the scheduled probe")
    return value


def with_readout(program, config, rng=None, value=None):
    result = copy.deepcopy(program)
    if value is None:
        value = result.get("observation_time_s")
    if value is None:
        choices = config["experiment"]["readout_times_s"]
        value = float(rng.choice(choices)) if rng is not None else float(choices[-1])
    result["observation_time_s"] = float(value)
    observation_time(result, config)
    return result


def action_key(program, config):
    payload = {"waveform": physical_program_key(program),
               "observation_time_s": round(observation_time(program, config), 9)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def observation_key(program, config):
    """Analytic identity of the causal command prefix, independent of its suffix."""
    return physical_program_key(program, until_s=observation_time(program, config))


def encode_action(program, config):
    """Causal sampled command input for DKL; no future suffix enters the encoder.

    Sampling is a surrogate representation ONLY. Continuous bounds and command
    equivalence remain analytic, independently of this grid. Separate I/V mode
    channels distinguish typed commands; readout duration is an explicit input.
    """
    stop = observation_time(program, config)
    n = int(config.get("search", {}).get("encoder_samples", 128))
    t = np.linspace(0., stop, n)
    segments = program["segments"]
    end = np.cumsum([float(s["duration_s"]) for s in segments])
    start = np.r_[0., end[:-1]]
    index = np.minimum(np.searchsorted(end, t, side="left"), len(segments)-1)
    encoded = np.zeros((n, 3), dtype=float)
    for j, segment in enumerate(segments):
        mask = index == j
        if not mask.any():
            continue
        lo, hi = mode_bounds(segment["mode"], config)
        tau = np.clip((t[mask]-start[j])/float(segment["duration_s"]), 0., 1.)
        value = segment_value(segment, program["grammar"], tau)
        encoded[mask, 0] = float(segment["mode"] == "I")
        encoded[mask, 1] = float(segment["mode"] == "V")
        encoded[mask, 2] = (value-(lo+hi)/2)/(hi-lo)
    return np.r_[encoded.ravel(), stop/float(config["experiment"]["probe_duration_s"])]
