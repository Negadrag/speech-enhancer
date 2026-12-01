"""Audio loading/saving. Uses soundfile when available (WAV/FLAC/OGG/MP3),
falls back to scipy's WAV reader so the DSP chain works with no extra installs."""
from __future__ import annotations

import numpy as np

try:
    import soundfile as _sf
except ImportError:  # pragma: no cover
    _sf = None


def load(path: str) -> tuple[np.ndarray, int]:
    """Return (mono float32 signal in [-1, 1], sample rate)."""
    if _sf is not None:
        x, sr = _sf.read(path, dtype="float32", always_2d=True)
    else:
        from scipy.io import wavfile

        sr, x = wavfile.read(path)
        if x.dtype.kind == "i":
            x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
        elif x.dtype.kind == "u":  # 8-bit WAV
            x = (x.astype(np.float32) - 128.0) / 128.0
        else:
            x = x.astype(np.float32)
        if x.ndim == 1:
            x = x[:, None]
    return x.mean(axis=1).astype(np.float32), int(sr)


def save(path: str, x: np.ndarray, sr: int) -> None:
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    if _sf is not None:
        _sf.write(path, x, sr, subtype="PCM_16")
    else:
        from scipy.io import wavfile

        wavfile.write(path, sr, (x * 32767.0).astype(np.int16))


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
