"""Planned readout actions, separate from deterministic physical waveform identity.

A waveform is evaluated at most once per campaign. Different readout times on
the same simulated trajectory never become independent evidence rows.
"""
from __future__ import annotations
import copy
import hashlib
import json
from functools import lru_cache
import numpy as np
from ah_grammar import (physical_program_key, segment_value, mode_bounds,
                        grammar_config, truncate_protocol, duration,
                        waveform_signature, _program_from_signature)


def observation_time(program, config):
    horizon = float(config["experiment"]["probe_duration_s"])
    value = float(program.get("observation_time_s", horizon))
    total=duration(program)
    tolerance=max(1e-9,32*np.finfo(float).eps*max(1.,abs(horizon),abs(total)))
    if (not np.isfinite(value) or value <= 0 or value > horizon + tolerance
            or not np.isfinite(total) or total<=0 or value>total+tolerance):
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


def action_encoding_spec(config):
    """Fixed dimensions shared by all waveform families within one profile."""
    samples=int(config.get("search",{}).get("encoder_segment_samples",32))
    capacity=int(grammar_config(config)["max_segments"])
    if samples<2 or capacity<1:
        raise ValueError("Require at least two causal samples and one padded segment")
    return dict(segment_samples=samples,max_segments=capacity,
                segment_width=4+samples,input_dimension=capacity*(4+samples)+1,
                fields="presence,I-mode,V-mode,duration/probe_duration,normalized command samples",
                suffix_feature="prescheduled readout/probe_duration",
                scope="exact retained causal segments only; zero padding; no family one-hot")


def encode_action(program, config):
    """Sample each exact retained segment; an unobserved suffix never enters.

    Prefix restriction is not proposal repair: a short final prefix piece keeps
    its actual duration and Fourier phase. Continuous bounds/physical identity
    are separate analytic checks. Equal hold-shaped anchors have bitwise equal
    encodings across grammar families and coefficient orders.
    """
    stop=observation_time(program,config)
    settings=json.dumps({"grammar":grammar_config(config),
        "experiment":{"probe_duration_s":float(config["experiment"]["probe_duration_s"])},
        "search":{"encoder_segment_samples":int(config.get("search",{}).get("encoder_segment_samples",32))}},
        sort_keys=True,separators=(",",":"),allow_nan=False)
    # Callers receive independent writable arrays; they cannot poison the cache.
    return _encode_action_cached(waveform_signature(program),stop,settings).copy()


@lru_cache(maxsize=4096)
def _encode_action_cached(signature, stop, settings):
    program=_program_from_signature(signature)
    config=json.loads(settings)
    horizon=float(config["experiment"]["probe_duration_s"])
    specification=action_encoding_spec(config)
    samples=specification["segment_samples"]; capacity=specification["max_segments"]
    prefix=truncate_protocol(program,stop,config)
    rows=np.zeros((capacity,4+samples),float)
    tau=np.linspace(0.,1.,samples)
    for index,segment in enumerate(prefix["segments"]):
        lo,hi=mode_bounds(segment["mode"],config)
        if not np.isfinite([lo,hi]).all() or hi<=lo:
            raise ValueError("Control domains must have finite positive width")
        values=segment_value(segment,program["grammar"],tau)
        rows[index,:4]=[1.,float(segment["mode"]=="I"),float(segment["mode"]=="V"),
                       float(segment["duration_s"])/horizon]
        rows[index,4:]=(values-(lo+hi)/2)/(hi-lo)
    encoded=np.r_[rows.ravel(),stop/horizon]
    encoded.setflags(write=False)
    return encoded
