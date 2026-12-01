"""Score enhanced files against the clean reference: SNR and segmental SNR (dB).
Usage: python tools/score.py samples/synthetic_clean.wav out/synthetic_noisy.*.wav samples/synthetic_noisy.wav
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from enhancer.audio_io import load  # noqa: E402


def align_gain(ref, y):
    g = np.dot(ref, y) / (np.dot(y, y) + 1e-12)  # best scale, since outputs are normalized
    return y * g


def snr(ref, y):
    return 10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - y) ** 2) + 1e-12))


def seg_snr(ref, y, sr, frame=0.02):
    n = int(frame * sr)
    vals = []
    for i in range(0, len(ref) - n, n):
        r, e = ref[i:i + n], ref[i:i + n] - y[i:i + n]
        if np.sum(r ** 2) < 1e-6 * n:  # skip silent frames
            continue
        vals.append(np.clip(10 * np.log10(np.sum(r ** 2) / (np.sum(e ** 2) + 1e-12)), -10, 35))
    return float(np.mean(vals))


ref, sr = load(sys.argv[1])
print(f"{'file':<45} {'SNR':>7} {'segSNR':>7}")
for p in sys.argv[2:]:
    y, _ = load(p)
    y = align_gain(ref, y[: len(ref)])
    print(f"{Path(p).name:<45} {snr(ref, y):7.2f} {seg_snr(ref, y, sr):7.2f}")
