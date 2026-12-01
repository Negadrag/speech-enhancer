"""Configurable enhancement chain: DSP pre-clean -> optional AI model -> post."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ai, dsp


@dataclass
class Config:
    highpass_hz: float | None = 80.0
    lowpass_hz: float | None = None          # e.g. 4000 for narrowband radio
    notch: bool = True                       # auto-detect and notch steady tones
    notch_freqs: list[float] | None = None   # or give them explicitly
    suppress: str | None = "logmmse"         # 'logmmse' | 'wiener' | 'spectral' | None
    gain_floor_db: float = -20.0
    noise_start: float | None = None         # seconds; speech-free stretch for the noise profile
    noise_end: float | None = None
    model: str | None = None                 # 'deepfilternet' | None
    model_atten_db: float | None = None
    gate: bool = False
    gate_range_db: float = -12.0
    normalize: bool = True
    log: list[str] = field(default_factory=list)


PRESETS: dict[str, dict] = {
    "dsp-light":   dict(suppress="wiener", gain_floor_db=-12.0),
    "dsp":         dict(suppress="logmmse", gain_floor_db=-20.0),
    "dsp-strong":  dict(suppress="logmmse", gain_floor_db=-30.0, gate=True),
    "spectral":    dict(suppress="spectral"),
    "radio":       dict(lowpass_hz=4000.0, suppress="logmmse", gain_floor_db=-25.0, gate=True),
    "ai":          dict(notch=False, suppress=None, model="deepfilternet"),
    "hybrid":      dict(suppress="wiener", gain_floor_db=-10.0, model="deepfilternet"),
}


def run(x: np.ndarray, sr: int, cfg: Config) -> np.ndarray:
    y = x.astype(np.float32)
    seg = None
    if cfg.noise_start is not None and cfg.noise_end is not None:
        seg_slice = slice(int(cfg.noise_start * sr), int(cfg.noise_end * sr))
    else:
        seg_slice = None

    if cfg.highpass_hz:
        y = dsp.highpass(y, sr, cfg.highpass_hz)
        cfg.log.append(f"high-pass {cfg.highpass_hz:g} Hz")
    if cfg.lowpass_hz:
        y = dsp.lowpass(y, sr, cfg.lowpass_hz)
        cfg.log.append(f"low-pass {cfg.lowpass_hz:g} Hz")
    if cfg.notch:
        y, freqs = dsp.remove_hum(y, sr, cfg.notch_freqs)
        cfg.log.append("notches: " + (", ".join(f"{f:.0f}" for f in freqs) + " Hz" if freqs else "none found"))
    if seg_slice is not None:
        seg = y[seg_slice]
    if cfg.suppress == "spectral":
        y = dsp.spectral_subtract(y, sr, seg)
    elif cfg.suppress in ("wiener", "logmmse"):
        y = dsp.wiener(y, sr, seg, gain_floor_db=cfg.gain_floor_db, mode=cfg.suppress)
    if cfg.suppress:
        cfg.log.append(f"{cfg.suppress} suppression (floor {cfg.gain_floor_db:g} dB, "
                       f"noise from {'segment' if seg is not None else 'auto estimate'})")
    if cfg.model:
        y = ai.BACKENDS[cfg.model](y, sr, cfg.model_atten_db)
        cfg.log.append(f"AI model: {cfg.model}")
    if cfg.gate:
        y = dsp.gate(y, sr, range_db=cfg.gate_range_db)
        cfg.log.append(f"gate {cfg.gate_range_db:g} dB")
    if cfg.normalize:
        y = dsp.normalize(y)
    return y


def config_for(preset: str, **overrides) -> Config:
    params = dict(PRESETS[preset])
    params.update({k: v for k, v in overrides.items() if v is not None})
    return Config(**params)
