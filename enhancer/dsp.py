"""Classical (non-AI) speech enhancement building blocks.

Everything here is numpy/scipy only. Typical chain for radio hiss + AC whir:
    highpass -> remove_hum (notches) -> wiener (decision-directed) -> gate -> normalize
"""
from __future__ import annotations

import numpy as np
from scipy import signal

# ---------------------------------------------------------------- STFT helpers

def _stft_params(sr: int) -> tuple[int, int]:
    n_fft = 1 << int(np.ceil(np.log2(0.032 * sr)))  # ~32 ms window
    return n_fft, n_fft // 4  # 75 % overlap


def stft(x: np.ndarray, sr: int):
    n_fft, hop = _stft_params(sr)
    _, _, Z = signal.stft(x, sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                          boundary="even", padded=True)
    return Z  # (freq, frames)


def istft(Z: np.ndarray, sr: int, length: int) -> np.ndarray:
    n_fft, hop = _stft_params(sr)
    _, y = signal.istft(Z, sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                        boundary=True)
    y = y[:length]
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y.astype(np.float32)


# ---------------------------------------------------------------- filters

def highpass(x: np.ndarray, sr: int, cutoff: float = 80.0, order: int = 4) -> np.ndarray:
    """Remove rumble below the voice range (AC motor thump, mains fundamentals)."""
    sos = signal.butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def lowpass(x: np.ndarray, sr: int, cutoff: float = 7000.0, order: int = 6) -> np.ndarray:
    """Radio voice rarely has content above ~3.5-7 kHz; cutting above removes hiss for free."""
    if cutoff >= sr / 2 * 0.98:
        return x
    sos = signal.butter(order, cutoff, btype="lowpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def find_tones(x: np.ndarray, sr: int, max_tones: int = 12, min_prominence_db: float = 10.0,
               fmin: float = 40.0, fmax: float = 4000.0) -> list[float]:
    """Find steady tonal components (hum, fan blade-pass tones, whine).

    Uses the per-bin *median* power over time: speech moves around, a motor tone does
    not, so tones stand out in the median spectrum while speech harmonics wash out.
    """
    n = 1 << int(np.ceil(np.log2(0.5 * sr)))  # ~0.5 s windows -> ~2 Hz resolution
    if len(x) < n * 2:
        n = 1 << int(np.floor(np.log2(max(len(x) // 2, 256))))
    f, _, S = signal.spectrogram(x, sr, window="hann", nperseg=n, noverlap=n // 2)
    med = 10 * np.log10(np.median(S, axis=1) + 1e-20)
    # Prominence against a smoothed background (median filter across ~60 Hz).
    k = max(3, int(60.0 / (f[1] - f[0])) | 1)
    background = signal.medfilt(med, k)
    excess = med - background
    band = (f >= fmin) & (f <= fmax)
    peaks, props = signal.find_peaks(np.where(band, excess, 0), height=min_prominence_db,
                                     distance=max(1, int(8.0 / (f[1] - f[0]))))
    order = np.argsort(props["peak_heights"])[::-1][:max_tones]
    return sorted(float(f[p]) for p in peaks[order])


def remove_hum(x: np.ndarray, sr: int, freqs: list[float] | None = None, q: float = 30.0,
               **find_kwargs) -> tuple[np.ndarray, list[float]]:
    """Notch out steady tones. Auto-detects them when `freqs` is None."""
    if freqs is None:
        freqs = find_tones(x, sr, **find_kwargs)
    y = x.astype(np.float64)
    for f0 in freqs:
        if 0 < f0 < sr / 2:
            b, a = signal.iirnotch(f0, q, fs=sr)
            y = signal.filtfilt(b, a, y)
    return y.astype(np.float32), freqs


# ---------------------------------------------------------------- noise estimate

def noise_psd(Z: np.ndarray, sr: int, x_segment: np.ndarray | None = None,
              quantile: float = 0.15) -> np.ndarray:
    """Noise power per frequency bin.

    If a speech-free segment is given, average its power (best). Otherwise take a low
    per-bin quantile over time: in each bin, the quietest ~15 % of frames are almost
    always speech pauses, so they describe the noise floor. A correction factor undoes
    the downward bias of taking a low quantile of an exponential distribution.
    """
    if x_segment is not None and len(x_segment) > 0:
        Zn = stft(x_segment, sr)
        return np.mean(np.abs(Zn) ** 2, axis=1)
    P = np.abs(Z) ** 2
    q = np.quantile(P, quantile, axis=1)
    return q / -np.log(1 - quantile)  # exponential-quantile bias correction


# ---------------------------------------------------------------- suppression

def spectral_subtract(x: np.ndarray, sr: int, noise_seg: np.ndarray | None = None,
                      alpha: float = 2.0, floor: float = 0.05) -> np.ndarray:
    """Power spectral subtraction with over-subtraction and a spectral floor.
    Simple and aggressive; tends to leave 'musical noise' at low SNR."""
    Z = stft(x, sr)
    N = noise_psd(Z, sr, noise_seg)[:, None]
    P = np.abs(Z) ** 2
    G = np.sqrt(np.maximum(1 - alpha * N / np.maximum(P, 1e-20), floor ** 2))
    return istft(Z * G, sr, len(x))


def wiener(x: np.ndarray, sr: int, noise_seg: np.ndarray | None = None,
           dd_alpha: float = 0.98, gain_floor_db: float = -20.0,
           smooth_freq: int = 3, mode: str = "logmmse") -> np.ndarray:
    """Decision-directed a-priori SNR (Ephraim & Malah) with Wiener or log-MMSE gain.

    The decision-directed smoothing is what suppresses musical noise compared with
    plain spectral subtraction. `gain_floor_db` sets how far noise is pushed down; a
    floor keeps a little natural background so speech doesn't sound underwater.
    """
    from scipy.special import exp1

    Z = stft(x, sr)
    N = np.maximum(noise_psd(Z, sr, noise_seg), 1e-20)[:, None]
    P = np.abs(Z) ** 2
    gamma = np.minimum(P / N, 1e3)  # a-posteriori SNR
    floor = 10 ** (gain_floor_db / 20)
    G = np.empty_like(gamma)
    prev = np.ones(gamma.shape[0])  # |S_hat|^2 / N of previous frame
    for t in range(gamma.shape[1]):
        xi = dd_alpha * prev + (1 - dd_alpha) * np.maximum(gamma[:, t] - 1, 0)
        xi = np.maximum(xi, 1e-3)
        if mode == "logmmse":
            v = xi / (1 + xi) * gamma[:, t]
            g = xi / (1 + xi) * np.exp(0.5 * exp1(np.maximum(v, 1e-8)))
        else:
            g = xi / (1 + xi)
        g = np.clip(g, floor, 1.0)
        G[:, t] = g
        prev = g ** 2 * gamma[:, t]
    if smooth_freq > 1:  # light smoothing across frequency also reduces warble
        G = signal.convolve(G, np.ones((smooth_freq, 1)) / smooth_freq, mode="same")
        G = np.clip(G, floor, 1.0)
    return istft(Z * G, sr, len(x))


def gate(x: np.ndarray, sr: int, threshold_db: float | None = None, range_db: float = -12.0,
         attack_ms: float = 5.0, release_ms: float = 120.0) -> np.ndarray:
    """Soft downward expander: turns pauses down by `range_db` (not to silence).
    Threshold defaults to 6 dB above the 10th-percentile frame level."""
    hop = max(1, sr // 1000)  # work at 1 kHz control rate, then interpolate
    win = max(1, int(0.010 * sr))
    env = np.sqrt(signal.convolve(x.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    lvl = 20 * np.log10(env[::hop] + 1e-10)
    if threshold_db is None:
        threshold_db = np.percentile(lvl, 10) + 6.0
    target = np.where(lvl > threshold_db, 0.0, range_db)
    a_att = np.exp(-1 / (attack_ms * 1e-3 * 1000))
    a_rel = np.exp(-1 / (release_ms * 1e-3 * 1000))
    g = np.empty_like(target)
    cur = range_db
    for i, t in enumerate(target):  # one-pole smoothing, fast open / slow close
        a = a_att if t > cur else a_rel
        cur = a * cur + (1 - a) * t
        g[i] = cur
    g = np.interp(np.arange(len(x)), np.arange(len(g)) * hop, g)
    return (x * 10 ** (g / 20)).astype(np.float32)


def normalize(x: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    peak = np.max(np.abs(x)) + 1e-12
    return (x * (10 ** (peak_db / 20) / peak)).astype(np.float32)
